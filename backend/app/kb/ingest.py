"""知识库入库：Markdown 按二级标题切块，一块一个知识点。

用法：
    python -m app.kb.ingest <目录或文件>...
也提供 sink_qa 给出题 Agent 把生成的题目回沉到知识库。
"""

import logging
from pathlib import Path

from .store import get_kb

logger = logging.getLogger(__name__)


def chunk_markdown(text: str, source: str) -> list[dict]:
    """按 ## 标题切块；无标题的短文档整体成一块。"""
    lines = text.splitlines()
    chunks, cur_title, cur_body = [], "overview", []

    def _flush():
        body = "\n".join(cur_body).strip()
        if len(body) >= 30:
            chunks.append({"title": cur_title, "text": f"{cur_title}\n{body}", "source": source})

    for line in lines:
        if line.startswith("## "):
            _flush()
            cur_title = line[3:].strip()
            cur_body = []
        else:
            cur_body.append(line)
    _flush()
    return chunks


def ingest_paths(paths: list[str]) -> int:
    kb = get_kb()
    total = 0
    for p in paths:
        path = Path(p)
        files = [path] if path.is_file() else sorted(path.glob("**/*.md"))
        for f in files:
            chunks = chunk_markdown(f.read_text(encoding="utf-8"), source=str(f))
            kb.add(
                ids=[f"{f}:{i}" for i in range(len(chunks))],
                texts=[c["text"] for c in chunks],
                metadatas=[{"title": c["title"], "source": c["source"]} for c in chunks],
            )
            total += len(chunks)
            logger.info("已入库 %s：%d 块", f, len(chunks))
    return total


def sink_qa(topic: str, question: str, answer: str) -> None:
    """出题 Agent 生成的题目回沉知识库，越用越准。"""
    kb = get_kb()
    import hashlib

    kid = "qa-" + hashlib.md5(f"{topic}:{question}".encode()).hexdigest()[:12]
    kb.add(
        ids=[kid],
        texts=[f"{topic}\n问：{question}\n参考答案：{answer}"],
        metadatas=[{"title": f"题目：{topic}", "source": "generated"}],
    )


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    n = ingest_paths(sys.argv[1:] or ["knowledge"])
    print(f"共入库 {n} 个知识片段")
