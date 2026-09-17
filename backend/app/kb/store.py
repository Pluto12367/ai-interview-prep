"""本地知识库：Chroma 持久化向量库 + embedding 抽象。

embedding 走 GLM embedding-3（中文效果好、按千次几分钱）；fake 模式用
确定性哈希向量，供无 Key 联调。所有向量由本层计算后传给 Chroma，
不依赖 Chroma 自带的默认嵌入模型（避免首次联网下载 ONNX）。
"""

import hashlib
import logging
import math
import re
from functools import lru_cache
from pathlib import Path

import chromadb

from ..config import get_settings

logger = logging.getLogger(__name__)

FAKE_DIM = 384
# GLM embedding 单次批量上限，ingest 大目录时分批调用，避免整批失败
EMBED_BATCH_SIZE = 32


def _fake_embed(text: str) -> list[float]:
    """确定性伪向量：词项哈希落桶，共现词越多越相似，够联调用。
    英文按单词、中文按单字切分（中文无空格，整句会被当成一个词）。"""
    vec = [0.0] * FAKE_DIM
    tokens = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", text.lower())
    for token in tokens:
        h = int(hashlib.md5(token.encode()).hexdigest(), 16)
        vec[h % FAKE_DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class Embedder:
    def __init__(self, settings=None):
        self._settings = settings or get_settings()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._settings.embedding_provider == "fake":
            return [_fake_embed(t) for t in texts]
        if self._settings.embedding_provider == "glm":
            from openai import OpenAI

            from ..llm.client import LLMError, _openai_client

            if not self._settings.glm_api_key:
                raise LLMError("GLM_API_KEY 未配置，embedding 无法调用")
            client = _openai_client(self._settings.glm_api_key, self._settings.glm_base_url)
            vectors: list[list[float]] = []
            for i in range(0, len(texts), EMBED_BATCH_SIZE):
                resp = client.embeddings.create(
                    model=self._settings.glm_embedding_model,
                    input=texts[i:i + EMBED_BATCH_SIZE])
                vectors.extend(item.embedding for item in resp.data)
            if len(vectors) != len(texts):
                raise LLMError(f"embedding 返回数量不匹配：请求 {len(texts)}，返回 {len(vectors)}")
            return vectors
        raise ValueError(f"未知 embedding provider: {self._settings.embedding_provider}")


class KBStore:
    """知识库读写封装。collection 固定为 kb。"""

    def __init__(self, settings=None):
        self._settings = settings or get_settings()
        Path(self._settings.chroma_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self._settings.chroma_dir)
        self._col = self._client.get_or_create_collection(
            "kb_store", metadata={"hnsw:space": "cosine"})
        self._embedder = Embedder(self._settings)

    def add(self, ids: list[str], texts: list[str], metadatas: list[dict]) -> None:
        if not ids:
            return
        embeddings = self._embedder.embed(texts)
        try:
            self._col.upsert(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
        except Exception as e:
            if "dimension" in str(e):
                raise RuntimeError(
                    "embedding 维度与现有知识库不一致（常见于 fake/真实 embedding 切换）。"
                    "删除 data/chroma 目录后重新入库即可："
                    "python -m app.kb.ingest ../knowledge"
                ) from e
            raise
        logger.info("KB 入库 %d 条片段", len(ids))

    def query(self, text: str, k: int | None = None) -> list[dict]:
        k = k or self._settings.rag_top_k
        if self._col.count() == 0:
            return []
        emb = self._embedder.embed([text])[0]
        res = self._col.query(query_embeddings=[emb], n_results=min(k, self._col.count()))
        hits = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append({"text": doc, "metadata": meta, "score": 1.0 - dist})
        return hits

    def count(self) -> int:
        return self._col.count()


@lru_cache
def get_kb() -> KBStore:
    return KBStore()
