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
