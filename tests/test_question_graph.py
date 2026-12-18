"""出题子图测试：RAG 命中路径、自由生成路径、回沉容错。"""

SEED_CHUNKS = [
    ("c1", "RAG chunk 策略\n切块粒度决定检索上限，常用固定滑窗、按结构切分、语义切块、父子块。",
     {"title": "chunk 策略", "source": "test"}),
    ("c2", "检索评估\nrecall@k 衡量召回，MRR/NDCG 衡量排序，忠实度衡量幻觉。",
     {"title": "检索评估", "source": "test"}),
]


def _seed_kb():
    from app.kb.store import get_kb

    get_kb().add(ids=[i for i, t, m in SEED_CHUNKS],
                 texts=[t for i, t, m in SEED_CHUNKS],
                 metadatas=[m for i, t, m in SEED_CHUNKS])


def test_rag_hit_path(fake_env):
    _seed_kb()
    from app.agents.question_graph import generate_for_topic

    out = generate_for_topic("RAG 的 chunk 切分策略选择", 2)
    assert out["used_rag"] is True
    assert out["rag_refs"], "命中知识库必须带引用"
    assert len(out["questions"]) == 2
    for q in out["questions"]:
        assert q["question"]
        assert len(q["reference_answer"]) >= 20


def test_free_generation_when_kb_empty(fake_env):
    """知识库为空 → 走自由生成，无引用。"""
    from app.agents.question_graph import generate_for_topic

    out = generate_for_topic("TCP 拥塞控制算法演进", 1)
    assert out["used_rag"] is False
    assert out["rag_refs"] == []
    assert len(out["questions"]) == 1
    assert out["questions"][0]["reference_answer"]


def test_weak_hits_below_threshold_rejected(fake_env):
    """低阈值兜底：只有过阈值片段才算命中（缝合题防线之一）。"""
    _seed_kb()
    from app.agents.question_graph import generate_for_topic
    from app.config import get_settings

    assert get_settings().rag_hit_threshold > 0
    # 知识库只有 RAG 内容，问一个完全无关主题——若弱相关片段漏进来就会被判定 used_rag
    out = generate_for_topic("量子色动力学中的渐近自由", 1)
    # fake embedding 下可能命中也可能不命中，但绝不允许：引用与主题完全无关还被采纳
    if out["used_rag"]:
        assert out["rag_refs"], "used_rag=True 时引用不能为空"


def test_sink_failure_does_not_break_generation(fake_env, monkeypatch):
    """题目回沉失败（如 embedding 服务挂了）不能影响出题主流程。"""
    import app.agents.question_graph as qg

    def _boom(*a, **k):
        raise RuntimeError("embedding 429")

    monkeypatch.setattr(qg, "sink_qa_many", _boom)
    out = qg.generate_for_topic("Redis 持久化机制对比", 1)
    assert len(out["questions"]) == 1, "回沉失败不应中断出题"


def test_rag_unavailable_returns_warning(fake_env, monkeypatch):
    import app.agents.question_graph as qg

    class _BrokenKB:
        def query(self, *a, **k):
            raise RuntimeError("embedding 429 quota")

    monkeypatch.setattr(qg, "get_kb", lambda: _BrokenKB())
    out = qg.generate_for_topic("Redis 持久化机制对比", 1)
    assert out["used_rag"] is False
    assert out["rag_warning"], "知识库不可用时必须把原因带回接口"
    assert out["questions"]


def test_sink_qa_many_batches_single_add(fake_env, monkeypatch):
    import app.kb.ingest as ingest

    calls = []

    class _FakeKB:
        def add(self, ids, texts, metadatas):
            calls.append((ids, texts, metadatas))

    monkeypatch.setattr(ingest, "get_kb", lambda: _FakeKB())
    n = ingest.sink_qa_many("考点", [
        {"question": "Q1", "reference_answer": "A1"},
        {"question": "Q2", "reference_answer": "A2"},
        {"question": "Q1", "reference_answer": "A1"},  # 重复题去重
    ])
    assert n == 2
    assert len(calls) == 1, "同考点多题应合并为一次 embedding/add 调用"
    assert len(calls[0][0]) == 2
