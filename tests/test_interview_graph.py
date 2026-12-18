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


def test_answer_recovers_after_mid_loop_failure(fake_env, iv_id, monkeypatch):
    """回归：作答推进到 judge 时 LLM 全通道失败 → interrupt 已消费、图停在断点。
    再次作答必须从断点续跑（invoke(None) 语义），已提交回答不丢、会话可继续，
    而不是永久卡死在「无 pending interrupt」。"""
    import pytest
    from app.agents import interview_graph as ig

    iv = iv_id
    ig.start_interview(iv, dict(CTX, max_rounds=3))

    gate = {"fail_once": True}
    orig = ig._chat_json

    def flaky(system, user, task):
        if task == "interviewer_judge" and gate["fail_once"]:
            gate["fail_once"] = False
            raise RuntimeError("所有 LLM 通道均失败")
        return orig(system, user, task)

    monkeypatch.setattr(ig, "_chat_json", flaky)
    with pytest.raises(RuntimeError):
        ig.answer_interview(iv, "第一次回答")  # pause 已完成、judge 失败

    gate["fail_once"] = False  # 后续恢复正常
    s = ig.answer_interview(iv, "（重试触发恢复）")
    assert s["phase"] in ("awaiting", "done"), f"恢复失败，phase={s.get('phase')}"
    answered = [m["content"] for m in s["transcript"] if m["role"] == "user"]
    assert "第一次回答" in answered, "断点前已提交的回答不能丢"


def test_answer_after_graph_already_finished_returns_state(fake_env, iv_id):
    """图已跑到 END 后再来一次 answer：返回现有状态而不是抛错（响应丢失/重复提交场景）。"""
    from app.agents import interview_graph as ig

    iv = iv_id
    ig.start_interview(iv, dict(CTX, max_rounds=2))
    for _ in range(5):
        s = ig.answer_interview(iv, "回答")
        if s["phase"] == "done":
            break
    assert s["phase"] == "done"
    again = ig.answer_interview(iv, "多余的回答")
    assert again["phase"] == "done" and again["report"], "重复作答应幂等返回最终状态"


def test_delete_interview_thread(fake_env, iv_id):
    from app.agents import interview_graph as ig

    iv = iv_id
    ig.start_interview(iv, dict(CTX, max_rounds=3))
    ig.delete_interview_thread(iv)
    import pytest

    with pytest.raises(KeyError):
        ig.interview_snapshot(iv)


def test_concurrent_interviews_are_not_serialized(fake_env, iv_id, monkeypatch):
    """回归：全局锁曾让一场面试的慢 LLM 调用阻塞所有其他面试。"""
    import threading
    import time

    from app.agents import interview_graph as ig

    iv1, iv2 = iv_id, iv_id + 1  # 两个不同的面试会话
    ig.start_interview(iv1, dict(CTX, max_rounds=2))
    ig.start_interview(iv2, dict(CTX, max_rounds=2))
    orig = ig._chat_json

    def slow(system, user, task):
        if task == "interviewer_judge":
            time.sleep(1.0)
        return orig(system, user, task)

    monkeypatch.setattr(ig, "_chat_json", slow)
    errors: list[Exception] = []

    def _answer():
        try:
            ig.answer_interview(iv1, "第一次回答")
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    t = threading.Thread(target=_answer, daemon=True)
    t.start()
    time.sleep(0.2)
    t0 = time.monotonic()
    snap = ig.interview_snapshot(iv2)
    elapsed = time.monotonic() - t0
    assert snap["phase"] == "awaiting"
    assert elapsed < 0.5, f"其他面试的快照被阻塞了 {elapsed:.2f}s"
    t.join(timeout=5)
    assert not errors


def test_force_end_after_failed_judge_finishes_with_report(fake_env, iv_id, monkeypatch):
    """回归：断点恢复场景下 force_end 曾被忽略，继续跑旧回答而不是收尾评分。"""
    import pytest
    from app.agents import interview_graph as ig

    iv = iv_id
    ig.start_interview(iv, dict(CTX, max_rounds=3))
    gate = {"fail_once": True}
    orig = ig._chat_json

    def flaky(system, user, task):
        if task == "interviewer_judge" and gate["fail_once"]:
            gate["fail_once"] = False
            raise RuntimeError("所有 LLM 通道均失败")
        return orig(system, user, task)

    monkeypatch.setattr(ig, "_chat_json", flaky)
    with pytest.raises(RuntimeError):
        ig.answer_interview(iv, "第一次回答")

    s = ig.answer_interview(iv, "", force_end=True)
    assert s["phase"] == "done", f"force_end 未收尾，phase={s.get('phase')}"
    assert s["report"], "force_end 收尾后必须有评分报告"


def test_score_node_corrects_inconsistent_total(fake_env, monkeypatch):
    from app.agents import interview_graph as ig

    def fake_chat(system, user, task):
        return {"overall_score": 16, "summary": "x"}

    monkeypatch.setattr(ig, "_chat_json", fake_chat)
    out = ig.score_node({"topic": "t", "transcript": [], "gradings": [{"grade": 8}]})
    assert out["report"]["overall_score"] == 80
