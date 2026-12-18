"""知识库入库测试：代码块标题保护、短章节保留、稳定 ID 去重、单文件失败不中断整批。"""


def test_chunk_markdown_ignores_headings_in_code_fence():
    from app.kb.ingest import chunk_markdown

    text = (
        "## 第一节\n"
        "RAG 检索增强生成的基本流程与关键环节。\n"
        "```markdown\n"
        "## 这是代码块里的假标题\n"
        "```\n"
        "~~~\n"
        "## 波浪线代码块里的假标题\n"
        "~~~\n"
    )
    chunks = chunk_markdown(text, "x.md")
    assert len(chunks) == 1
    assert "## 这是代码块里的假标题" in chunks[0]["text"]
    assert "## 波浪线代码块里的假标题" in chunks[0]["text"]


def test_chunk_markdown_keeps_short_sections_and_drops_separators():
    from app.kb.ingest import chunk_markdown

    text = "## 短章节\n一句话要点\n\n## 分隔线\n---\n"
    chunks = chunk_markdown(text, "x.md")
    assert len(chunks) == 1
    assert "一句话要点" in chunks[0]["text"]
    assert all("---" not in c["text"] for c in chunks)


def test_ingest_paths_continues_on_bad_file_and_dedups(fake_env, tmp_path):
    from app.kb import ingest
    from app.kb.store import get_kb

    d = tmp_path / "notes"
    d.mkdir()
    (d / "a.md").write_text("## 知识点\nRAG 的检索与重排是核心环节。\n", encoding="utf-8")
    (d / "bad.md").write_bytes(b"\xff\xfe\x00bad")

    n1 = ingest.ingest_paths([str(d)])
    assert n1 == 1, "坏文件应被跳过，其余文件正常入库"
    count = get_kb().count()
    assert count == 1

    # 同一内容换一种路径写法重复入库：内容寻址 ID 稳定，不产生重复片段
    n2 = ingest.ingest_paths([str(d / "a.md")])
    assert n2 == 1
    assert get_kb().count() == count


def test_ingest_paths_continues_when_add_fails(fake_env, tmp_path, monkeypatch):
    from app.kb import ingest

    d = tmp_path / "notes2"
    d.mkdir()
    (d / "a.md").write_text("## 第一节\n第一份知识点的有效内容。\n", encoding="utf-8")
    (d / "b.md").write_text("## 第二节\n第二份知识点的有效内容。\n", encoding="utf-8")

    class FlakyKB:
        def __init__(self):
            self.calls = 0

        def add(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("embedding down")

    kb = FlakyKB()
    monkeypatch.setattr(ingest, "get_kb", lambda: kb)
    total = ingest.ingest_paths([str(d)])
    assert kb.calls == 2, "第一个文件失败后应继续处理第二个文件"
    assert total == 1
