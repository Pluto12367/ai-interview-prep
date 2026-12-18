"""本地知识库：Chroma 持久化向量库 + embedding 抽象。

embedding 走 GLM embedding-3（中文效果好、按千次几分钱）；fake 模式用
确定性哈希向量，供无 Key 联调。所有向量由本层计算后传给 Chroma，
不依赖 Chroma 自带的默认嵌入模型（避免首次联网下载 ONNX）。
embedding 失败（配额耗尽/限流/网络/鉴权）会触发熔断并抛出 KBUnavailable，
调用方据此降级为 AI 自由生成并向前端透出 warning，不再静默重试放大。
"""

import hashlib
import logging
import math
import re
import time
from functools import lru_cache
from pathlib import Path

import chromadb

from ..config import get_settings

logger = logging.getLogger(__name__)

FAKE_DIM = 384
# GLM embedding 单次批量上限，ingest 大目录时分批调用，避免整批失败
EMBED_BATCH_SIZE = 32
_EMBED_TIMEOUT_SECONDS = 30
_BREAKER_QUOTA_SECONDS = 300
_BREAKER_OTHER_SECONDS = 60


class KBUnavailable(RuntimeError):
    """embedding 服务不可用（熔断中/配额耗尽/网络失败）。"""


@lru_cache
def _openai_embed_client(api_key: str, base_url: str):
    """embedding 专用客户端：失败不重试（由熔断器统一处理，避免重试放大）。"""
    from openai import OpenAI

    return OpenAI(api_key=api_key, base_url=base_url,
                  timeout=_EMBED_TIMEOUT_SECONDS, max_retries=0)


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
        self._breaker_until = 0.0
        self._breaker_reason = ""

    @staticmethod
    def _is_quota_error(err: Exception) -> bool:
        text = str(err).lower()
        return any(k in text for k in (
            "429", "quota", "rate limit", "insufficient", "余额", "配额", "1113",
        ))

    def _open_breaker(self, err: Exception) -> None:
        seconds = _BREAKER_QUOTA_SECONDS if self._is_quota_error(err) else _BREAKER_OTHER_SECONDS
        self._breaker_until = time.monotonic() + seconds
        self._breaker_reason = str(err)[:200]
        logger.warning("embedding 失败，熔断 %d 秒: %s", seconds, self._breaker_reason)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._settings.embedding_provider == "fake":
            return [_fake_embed(t) for t in texts]
        if self._settings.embedding_provider == "glm":
            from ..llm.client import LLMError

            if not self._settings.glm_api_key:
                raise LLMError("GLM_API_KEY 未配置，embedding 无法调用")
            if time.monotonic() < self._breaker_until:
                raise KBUnavailable(f"embedding 服务熔断中：{self._breaker_reason}")
            client = _openai_embed_client(self._settings.glm_api_key,
                                          self._settings.glm_base_url)
            vectors: list[list[float]] = []
            try:
                for i in range(0, len(texts), EMBED_BATCH_SIZE):
                    resp = client.embeddings.create(
                        model=self._settings.glm_embedding_model,
                        input=texts[i:i + EMBED_BATCH_SIZE])
                    vectors.extend(item.embedding for item in resp.data)
            except Exception as e:  # noqa: BLE001 配额/网络/鉴权失败统一熔断，失败要快
                self._open_breaker(e)
                raise KBUnavailable(f"embedding 服务不可用: {e}") from e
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
        n = self._col.count()
        if n == 0:
            return []
        emb = self._embedder.embed([text])[0]
        res = self._col.query(query_embeddings=[emb], n_results=min(k, n))
        hits = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append({"text": doc, "metadata": meta, "score": 1.0 - dist})
        return hits

    def count(self) -> int:
        return self._col.count()


@lru_cache
def get_kb() -> KBStore:
    return KBStore()
