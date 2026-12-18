"""知识库入库：Markdown 按二级标题切块，一块一个知识点。

用法：
    python -m app.kb.ingest <目录或文件>...
也提供 sink_qa / sink_qa_many 给出题 Agent 把生成的题目回沉到知识库。
"""

import hashlib
import logging
from pathlib import Path

from .store import get_kb

logger = logging.getLogger(__name__)


def chunk_markdown(text: str, source: str) -> list[dict]:
    """按 ## 标题切块；代码块（``` / ~~~）内部的 ## 不当作标题。

    只过滤空内容/纯分隔符章节，保留短小但有效的知识点。
    """
    lines = text.splitlines()
    chunks: list[dict] = []
    cur_title, cur_body = "overview", []
    in_fence = False
    fence_marker = ""

    def _flush():
        body = "\n".join(cur_body).strip()
        # 至少包含若干有效字符（字母/数字/中文），避免把 "---" 之类分隔线单独成块
        if sum(1 for ch in body if ch.isalnum()) >= 5:
            chunks.append({"title": cur_title, "text": f"{cur_title}\n{body}", "source": source})

    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if not in_fence:
                in_fence, fence_marker = True, marker
            elif marker == fence_marker:
                in_fence = False
            cur_body.append(line)
            continue
        if not in_fence and line.startswith("## "):
            _flush()
            cur_title = line[3:].strip()
            cur_body = []
        else:
            cur_body.append(line)
    _flush()
    return chunks


def _chunk_id(chunk: dict) -> str:
    """内容寻址的稳定 ID：与调用时的工作目录/传入路径写法无关，重复入库自动去重。"""
    digest = hashlib.md5(f"{chunk['title']}\n{chunk['text']}".encode("utf-8")).hexdigest()[:16]
    return f"md-{digest}"


def ingest_paths(paths: list[str]) -> int:
    """批量入库；单个文件读取/入库失败只记日志并继续处理其余文件。"""
    kb = get_kb()
    total = 0
    failed = 0
    for p in paths:
        path = Path(p)
        if not path.exists():
            logger.warning("路径不存在，跳过：%s", p)
            failed += 1
            continue
        files = [path] if path.is_file() else sorted(path.glob("**/*.md"))
        for f in files:
            try:
                chunks = chunk_markdown(f.read_text(encoding="utf-8"), source=str(f))
            except (OSError, UnicodeDecodeError) as e:
                logger.warning("读取失败，跳过 %s：%s", f, e)
                failed += 1
                continue
            if not chunks:
                continue
            # 同文件内内容完全相同的章节合并，避免同一批次出现重复 ID
            by_id: dict[str, dict] = {}
            for c in chunks:
                by_id.setdefault(_chunk_id(c), c)
            try:
                kb.add(
                    ids=list(by_id.keys()),
                    texts=[c["text"] for c in by_id.values()],
                    metadatas=[{"title": c["title"], "source": c["source"]}
                               for c in by_id.values()],
                )
            except Exception as e:  # noqa: BLE001 单文件失败不中断整批入库
                logger.warning("入库失败，跳过 %s：%s", f, e)
                failed += 1
                continue
            total += len(by_id)
            logger.info("已入库 %s：%d 块", f, len(by_id))
    if failed:
        logger.error("入库完成，但有 %d 个文件/路径处理失败", failed)
    return total


def _qa_item(topic: str, question: str, answer: str) -> tuple[str, str, dict]:
    kid = "qa-" + hashlib.md5(f"{topic}:{question}".encode()).hexdigest()[:12]
    return (kid, f"{topic}\n问：{question}\n参考答案：{answer}",
            {"title": f"题目：{topic}", "source": "generated"})


def sink_qa(topic: str, question: str, answer: str) -> None:
    """单题回沉知识库（兼容接口）。"""
    kid, text, meta = _qa_item(topic, question, answer)
    get_kb().add(ids=[kid], texts=[text], metadatas=[meta])


def sink_qa_many(topic: str, questions: list[dict]) -> int:
    """批量回沉：同一考点的多道题合并为一次 embedding 调用，降低延迟与重试成本。"""
    items = []
    seen: set[str] = set()
    for q in questions or []:
        question = (q.get("question") or "").strip()
        if not question:
            continue
        kid, text, meta = _qa_item(topic, question, q.get("reference_answer") or "")
        if kid in seen:
            continue
        seen.add(kid)
        items.append((kid, text, meta))
    if not items:
        return 0
    get_kb().add(
        ids=[x[0] for x in items],
        texts=[x[1] for x in items],
        metadatas=[x[2] for x in items],
    )
    return len(items)


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    n = ingest_paths(sys.argv[1:] or ["knowledge"])
    print(f"共入库 {n} 个知识片段")
