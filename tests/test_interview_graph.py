"""面试状态机测试：这里固化的是真实踩过的三个坑——
循环不收敛（judge continue 与轮次上限冲突）、子图输出不合并父图、
FORCE_END 哨兵误触/不可序列化。任何一个回归都应在这里炸出来。
"""

CTX = {
    "topic": "RAG 检索评估",
    "position": "Agent 实习生",
    "resume_context": "做过 RAG 项目",
    "suggestion": "准备 recall@k",
    "question_bank": [],
    "max_rounds": 2,
}


def _roles(state):
    return [m["role"] for m in state["transcript"]]


def test_start_interrupts_with_first_question(fake_env, iv_id):
    from app.agents import interview_graph as ig

    s = ig.start_interview(iv_id, CTX)
    assert s["phase"] == "awaiting"
    assert _roles(s) == ["interviewer"], "启动后只能有一个面试官问题"


def test_loop_converges_at_max_rounds(fake_env, iv_id):
    """judge 一直说 continue 也必须在问满 max_rounds 后收尾评分。"""
    from app.agents import interview_graph as ig

    iv = iv_id
    s = ig.start_interview(iv, dict(CTX, max_rounds=2))
    for i in range(1, 5):  # 最多答 4 次，第 2 次后必须结束
        s = ig.answer_interview(iv, f"第 {i} 次回答")
        if s["phase"] == "done":
            break
    assert s["phase"] == "done", f"问满 2 轮后未收敛，transcript={_roles(s)}"
    assert s["report"], "收尾后必须有评分报告"
    assert isinstance(s["report"].get("overall_score"), int)
    assert _roles(s) == ["interviewer", "user", "interviewer", "user"], "transcript 必须严格交替且不重复累积"


def test_transcript_never_duplicates_on_resume(fake_env, iv_id):
    """回归：resume 时 transcript 曾被重复累积（问 4/答 2）。"""
    from app.agents import interview_graph as ig

    iv = iv_id
    ig.start_interview(iv, dict(CTX, max_rounds=3))
    s1 = ig.answer_interview(iv, "第一次回答")
    s2 = ig.answer_interview(iv, "第二次回答")
    assert len(s2["transcript"]) == len(s1["transcript"]) + 2, "每次作答只应新增一问一答"


def test_force_end_produces_report_without_grading(fake_env, iv_id):
    """显式 force_end：立即收尾出报告，哨兵不进 transcript。"""
    from app.agents import interview_graph as ig

    iv = iv_id
    ig.start_interview(iv, dict(CTX, max_rounds=5))
    s = ig.answer_interview(iv, "先答一个", force_end=True)
    assert s["phase"] == "done"
    assert s["report"]
    assert all(m["content"] != ig.FORCE_END for m in s["transcript"])
    assert "user" not in _roles(s) or "先答一个" in s["transcript"][1]["content"], \
        "未提交的哨兵不应被记录为回答"


def test_literal_sentinel_string_is_normal_answer(fake_env, iv_id):
    """回归：用户手输入 __FORCE_END__ 字面量曾误触终止。"""
    from app.agents import interview_graph as ig

    iv = iv_id
    ig.start_interview(iv, dict(CTX, max_rounds=3))
    s = ig.answer_interview(iv, "__FORCE_END__")
    assert s["phase"] == "awaiting", "字面量哨兵必须被当作普通回答"
    user_msgs = [m["content"] for m in s["transcript"] if m["role"] == "user"]
    assert "__FORCE_END__" in user_msgs, "字面量应作为用户回答被记录"


def test_snapshot_after_finish(fake_env, iv_id):
    from app.agents import interview_graph as ig

    iv = iv_id
    ig.start_interview(iv, dict(CTX, max_rounds=5))
    ig.answer_interview(iv, "先正常回答一轮")
    ig.answer_interview(iv, "不想继续了", force_end=True)
    snap = ig.interview_snapshot(iv)
    assert snap["phase"] == "done"
    assert snap["report"]
    assert len(snap["transcript"]) >= 2, "force_end 不能清空已有对话（回归：空列表覆盖 channel）"
