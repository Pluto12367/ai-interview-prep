"""备考子图测试（fake 模式，确定性输出）。"""


def test_run_prep_full_structure(fake_env, sample_jd_text):
    from app.agents.prep_graph import run_prep

    result, events = run_prep(sample_jd_text, "张三，会 Python 和 RAG，做过 LangGraph 项目。")
    assert result["position"]
    assert 5 <= len(result["topics"]) <= 12
    assert result["topics"], "考点不能为空"
    # 排序：high 概率在前
    order = {"high": 0, "mid": 1, "low": 2}
    probs = [order.get(t["probability"], 3) for t in result["topics"]]
    assert probs == sorted(probs), "考点应按考察概率降序排列"
    # 对齐：逐考点三色标记 + 概率回填
    assert len(result["alignments"]) == len(result["topics"])
    assert all(a["status"] in ("covered", "partial", "gap") for a in result["alignments"])
    assert all(a.get("probability") in ("high", "mid", "low") for a in result["alignments"])
    # 三个节点各发「开始 + 完成」两条进度事件
    nodes = [e["node"] for e in events]
    assert nodes == ["parse_jd", "parse_jd",
                     "decompose_topics", "decompose_topics",
                     "align_resume", "align_resume"]


def test_run_prep_streams_events_via_callback(fake_env, sample_jd_text):
    """on_events 回调：每个节点完成即推送，而不是结束时一次性回放（前端实时进度依赖此）。"""
    from app.agents.prep_graph import run_prep

    batches: list[list] = []
    result, events = run_prep(sample_jd_text, "张三，会 Python 和 RAG。", on_events=batches.append)
    assert len(batches) == 3, f"三个节点应各回调一次，实际 {len(batches)}"
    flat = [e for b in batches for e in b]
    assert flat == events, "回调事件拼起来应与最终事件流完全一致"
