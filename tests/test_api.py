"""API 集成测试：pydantic 校验、错误语义、经 HTTP 的完整业务链路。

注意：app.main 在 import 时会建表并清理遗留任务，必须等 fake_env 生效后再
导入，因此这里用延迟导入而不是模块顶层 import。
"""

import time


def _client(fake_env):
    import app.main as m
    from fastapi.testclient import TestClient

    return TestClient(m.app)


def test_request_validation_returns_422(fake_env):
    """回归：裸 int() 转换曾让非法参数直接 500。"""
    client = _client(fake_env)
    r = client.post("/api/jds", json={"content": "太短"})
    assert r.status_code == 422
    r = client.post("/api/jds", json={"content": "x" * 100})
    assert r.status_code == 200
    jid = r.json()["id"]
    r = client.post(f"/api/analyses/{jid}/questions", json={"topic": "t", "count": "abc"})
    assert r.status_code == 422
    r = client.post(f"/api/analyses/{jid}/questions", json={"topic": "t", "count": 99})
    assert r.status_code == 422


def test_unknown_resources_return_404(fake_env):
    client = _client(fake_env)
    assert client.get("/api/analyses/999999").status_code == 404
    assert client.get("/api/interviews/999999").status_code == 404
    assert client.post("/api/tasks/999999/toggle").status_code == 404
    r = client.post("/api/analyses/999999/interviews", json={"topic": "t"})
    assert r.status_code == 404


def test_upload_rejects_non_pdf(fake_env):
    client = _client(fake_env)
    r = client.post("/api/resumes", files={"file": ("a.txt", b"hello world", "text/plain")})
    assert r.status_code == 400


def test_full_prep_and_interview_flow(fake_env, sample_resume_pdf, sample_jd_text):
    """HTTP 层全链路：上传→分析→出题→计划→打卡→导出→面试→force_end。"""
    client = _client(fake_env)

    with open(sample_resume_pdf, "rb") as f:
        r = client.post("/api/resumes", files={"file": ("resume.pdf", f, "application/pdf")})
    assert r.status_code == 200, r.text
    rid = r.json()["id"]
    assert r.json()["chars"] > 50

    r = client.post("/api/jds", json={"title": "Agent 实习生", "content": sample_jd_text})
    jid = r.json()["id"]

    r = client.post("/api/analyses", json={"jd_id": jid, "resume_id": rid})
    assert r.status_code == 200
    aid = r.json()["id"]

    for _ in range(120):
        d = client.get(f"/api/analyses/{aid}").json()
        if d["status"] != "running":
            break
        time.sleep(0.2)
    assert d["status"] == "done", d.get("error")
    topic = d["result"]["alignments"][0]["topic"]

    r = client.post(f"/api/analyses/{aid}/questions", json={"topic": topic, "count": 2})
    assert r.status_code == 200, r.text
    assert len(r.json()["questions"]) == 2

    r = client.post("/api/plan", json={"analysis_id": aid, "days": 2})
    assert r.status_code == 200 and r.json()["created"] >= 2
    plan = client.get(f"/api/analyses/{aid}/plan").json()
    assert plan and plan[0]["tasks"]
    tid = plan[0]["tasks"][0]["task_id"]
    assert client.post(f"/api/tasks/{tid}/toggle").json()["done"] is True

    export = client.get(f"/api/analyses/{aid}/export")
    assert export.status_code == 200 and "# 复习册" in export.text

    # 面试链路（显式 force_end 字段 + 提前结束后拒绝继续作答）
    r = client.post(f"/api/analyses/{aid}/interviews",
                    json={"topic": topic, "max_rounds": 2})
    assert r.status_code == 200, r.text
    iv = r.json()["interview_id"]
    assert r.json()["transcript"][-1]["role"] == "interviewer"

    r = client.post(f"/api/interviews/{iv}/answer", json={"answer": "我的回答"})
    assert r.status_code == 200

    r = client.post(f"/api/interviews/{iv}/answer",
                    json={"answer": "（提前结束）", "force_end": True})
    assert r.status_code == 200 and r.json()["finished"] is True
    assert r.json()["report"], "结束后必须有评分报告"

    assert client.post(f"/api/interviews/{iv}/answer",
                       json={"answer": "再答一次"}).status_code == 400

    snap = client.get(f"/api/interviews/{iv}").json()
    assert snap["finished"] is True and snap["report"]

    history = client.get(f"/api/analyses/{aid}/interviews").json()
    assert any(item["id"] == iv for item in history)


def test_analyses_history_list(fake_env, sample_resume_pdf, sample_jd_text):
    """GET /api/analyses：倒序历史列表，带岗位/考点统计。"""
    client = _client(fake_env)
    assert client.get("/api/analyses").json() == []  # 空库返回空列表

    with open(sample_resume_pdf, "rb") as f:
        rid = client.post("/api/resumes", files={"file": ("r.pdf", f, "application/pdf")}).json()["id"]
    jid = client.post("/api/jds", json={"title": "Agent 实习生", "company": "示例", "content": sample_jd_text}).json()["id"]
    aid = client.post("/api/analyses", json={"jd_id": jid, "resume_id": rid}).json()["id"]
    for _ in range(120):
        d = client.get(f"/api/analyses/{aid}").json()
        if d["status"] != "running":
            break
        time.sleep(0.2)

    items = client.get("/api/analyses").json()
    assert len(items) == 1
    item = items[0]
    assert item["id"] == aid
    assert item["status"] == "done"
    assert item["position"], "完成的 analyses 应带岗位名"
    assert item["jd_title"] == "Agent 实习生"
    assert item["company"] == "示例"
    assert item["topic_total"] > 0


def test_interview_topic_must_belong_to_analysis(fake_env, sample_resume_pdf, sample_jd_text):
    client = _client(fake_env)
    with open(sample_resume_pdf, "rb") as f:
        rid = client.post("/api/resumes", files={"file": ("r.pdf", f, "application/pdf")}).json()["id"]
    jid = client.post("/api/jds", json={"content": sample_jd_text}).json()["id"]
    aid = client.post("/api/analyses", json={"jd_id": jid, "resume_id": rid}).json()["id"]
    for _ in range(120):
        d = client.get(f"/api/analyses/{aid}").json()
        if d["status"] != "running":
            break
        time.sleep(0.2)
    r = client.post(f"/api/analyses/{aid}/interviews", json={"topic": "不存在的考点"})
    assert r.status_code == 400


def _prep_done_client(fake_env, sample_resume_pdf, sample_jd_text):
    client = _client(fake_env)
    with open(sample_resume_pdf, "rb") as f:
        rid = client.post("/api/resumes", files={"file": ("r.pdf", f, "application/pdf")}).json()["id"]
    jid = client.post("/api/jds", json={"content": sample_jd_text}).json()["id"]
    aid = client.post("/api/analyses", json={"jd_id": jid, "resume_id": rid}).json()["id"]
    for _ in range(120):
        d = client.get(f"/api/analyses/{aid}").json()
        if d["status"] != "running":
            break
        time.sleep(0.2)
    assert d["status"] == "done", d.get("error")
    return client, aid, d["result"]["alignments"][0]["topic"]


def test_force_end_allows_empty_answer(fake_env, sample_resume_pdf, sample_jd_text):
    """force_end=True 时 answer 可以为空（API 设计修正：不再要求占位文本）。"""
    client, aid, topic = _prep_done_client(fake_env, sample_resume_pdf, sample_jd_text)
    iv = client.post(f"/api/analyses/{aid}/interviews",
                     json={"topic": topic, "max_rounds": 2}).json()["interview_id"]

    r = client.post(f"/api/interviews/{iv}/answer", json={"answer": ""})
    assert r.status_code == 400, "非 force_end 的空回答仍应被拒绝"

    r = client.post(f"/api/interviews/{iv}/answer", json={"answer": "", "force_end": True})
    assert r.status_code == 200, r.text
    assert r.json()["finished"] is True and r.json()["report"]


def test_plan_rebuild_preserves_done(fake_env, sample_resume_pdf, sample_jd_text):
    """重排计划（换天数）不能清零已打卡状态。"""
    client, aid, topic = _prep_done_client(fake_env, sample_resume_pdf, sample_jd_text)
    client.post(f"/api/analyses/{aid}/questions", json={"topic": topic, "count": 2})

    r = client.post("/api/plan", json={"analysis_id": aid, "days": 1})
    assert r.status_code == 200 and r.json()["created"] == 2
    plan = client.get(f"/api/analyses/{aid}/plan").json()
    tid = plan[0]["tasks"][0]["task_id"]
    assert client.post(f"/api/tasks/{tid}/toggle").json()["done"] is True

    r = client.post("/api/plan", json={"analysis_id": aid, "days": 2})
    assert r.status_code == 200
    assert r.json()["done_preserved"] == 1, "重排后已打卡的题应保持 done"
    plan2 = client.get(f"/api/analyses/{aid}/plan").json()
    assert sum(1 for day in plan2 for t in day["tasks"] if t["done"]) == 1


def test_delete_interview_cleans_db_and_thread(fake_env, sample_resume_pdf, sample_jd_text):
    """DELETE 面试：DB 行与 checkpointer thread 一并删除。"""
    import pytest

    client, aid, topic = _prep_done_client(fake_env, sample_resume_pdf, sample_jd_text)
    iv = client.post(f"/api/analyses/{aid}/interviews",
                     json={"topic": topic, "max_rounds": 2}).json()["interview_id"]

    assert client.delete(f"/api/interviews/{iv}").status_code == 200
    assert client.get(f"/api/interviews/{iv}").status_code == 404
    assert all(x["id"] != iv for x in client.get(f"/api/analyses/{aid}/interviews").json())
    assert client.delete(f"/api/interviews/{iv}").status_code == 404

    from app.agents import interview_graph as ig
    with pytest.raises(KeyError):
        ig.interview_snapshot(iv)


def test_mastery_schedules_spaced_reviews(fake_env, sample_resume_pdf, sample_jd_text):
    """自评「不会」→ 1/3/7 天间隔复习；复习任务上再评只 +3；重复自评幂等。"""
    from datetime import date, timedelta

    client, aid, topic = _prep_done_client(fake_env, sample_resume_pdf, sample_jd_text)
    client.post(f"/api/analyses/{aid}/questions", json={"topic": topic, "count": 2})
    client.post("/api/plan", json={"analysis_id": aid, "days": 1})
    plan = client.get(f"/api/analyses/{aid}/plan").json()
    t0 = plan[0]["tasks"][0]
    assert t0["is_repeat"] is False and t0["mastery"] is None

    base = date.fromisoformat(t0["date"])
    r = client.post(f"/api/tasks/{t0['task_id']}/mastery", json={"mastery": "unknown"})
    assert r.status_code == 200
    assert r.json()["scheduled_reviews"] == [
        (base + timedelta(days=1)).isoformat(),
        (base + timedelta(days=3)).isoformat(),
        (base + timedelta(days=7)).isoformat()]

    plan = client.get(f"/api/analyses/{aid}/plan").json()
    all_tasks = [t for day in plan for t in day["tasks"]]
    repeats = [t for t in all_tasks if t["is_repeat"]]
    assert len(repeats) == 3 and all(t["mastery"] is None for t in repeats)

    # 在 +1 天的复习任务上再评「不会」：只排下一个间隔 +3，不重铺梯度
    d1 = [t for t in repeats if t["date"] == (base + timedelta(days=1)).isoformat()][0]
    r = client.post(f"/api/tasks/{d1['task_id']}/mastery", json={"mastery": "unknown"})
    assert r.json()["scheduled_reviews"] == [(base + timedelta(days=4)).isoformat()]

    # 同一任务重复自评：同日期复习已存在，幂等不新增
    r = client.post(f"/api/tasks/{d1['task_id']}/mastery", json={"mastery": "unknown"})
    assert r.json()["scheduled_reviews"] == []

    # 自评「会」：不安排任何复习
    t_other = plan[0]["tasks"][1]
    r = client.post(f"/api/tasks/{t_other['task_id']}/mastery", json={"mastery": "known"})
    assert r.json()["scheduled_reviews"] == []
    assert r.json()["done"] is True


def test_interview_date_compresses_plan(fake_env, sample_resume_pdf, sample_jd_text):
    """设置面试日期后计划自动倒排压缩到面试日前；日期随分析持久化；非法格式 422。"""
    from datetime import date, timedelta

    client, aid, topic = _prep_done_client(fake_env, sample_resume_pdf, sample_jd_text)
    client.post(f"/api/analyses/{aid}/questions", json={"topic": topic, "count": 2})

    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    r = client.post("/api/plan", json={"analysis_id": aid, "days": 14,
                                       "interview_date": tomorrow})
    assert r.status_code == 200
    assert r.json()["compressed"] is True and r.json()["days"] == 2
    assert r.json()["interview_date"] == tomorrow

    # 不带日期重排：interview_date 已持久化，依旧压缩
    r = client.post("/api/plan", json={"analysis_id": aid, "days": 14})
    assert r.json()["compressed"] is True
    # 已持久化的日期对更短的天数同样生效
    r = client.post("/api/plan", json={"analysis_id": aid, "days": 5})
    assert r.json()["compressed"] is True and r.json()["days"] == 2

    r = client.post("/api/plan", json={"analysis_id": aid, "days": 5,
                                       "interview_date": "明天"})
    assert r.status_code == 422


def test_plan_rebuild_preserves_mastery_and_reviews(fake_env, sample_resume_pdf, sample_jd_text):
    """重排计划：保留每题最近一次自评，并从新排期日重铺错题复习。"""
    client, aid, topic = _prep_done_client(fake_env, sample_resume_pdf, sample_jd_text)
    client.post(f"/api/analyses/{aid}/questions", json={"topic": topic, "count": 2})
    client.post("/api/plan", json={"analysis_id": aid, "days": 1})
    plan = client.get(f"/api/analyses/{aid}/plan").json()
    t0 = plan[0]["tasks"][0]
    client.post(f"/api/tasks/{t0['task_id']}/mastery", json={"mastery": "fuzzy"})

    r = client.post("/api/plan", json={"analysis_id": aid, "days": 2})
    assert r.json()["review_tasks"] == 1, "模糊题应重排 1 个复习任务"
    assert r.json()["done_preserved"] == 1

    plan = client.get(f"/api/analyses/{aid}/plan").json()
    all_tasks = [t for day in plan for t in day["tasks"]]
    base_tasks = [t for t in all_tasks if not t["is_repeat"]]
    assert any(t["mastery"] == "fuzzy" for t in base_tasks), "自评结果应随重排保留"
    assert sum(1 for t in all_tasks if t["is_repeat"]) == 1
