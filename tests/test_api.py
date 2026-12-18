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


def _make_repo_dir(root):
    (root / "backend").mkdir(parents=True)
    (root / "README.md").write_text("# 示例项目\n\n用于 API 测试的仓库。", encoding="utf-8")
    (root / "backend" / "main.py").write_text("def main():\n    return 1\n", encoding="utf-8")
    (root / "backend" / "util.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (root / ".env").write_text("SECRET_VALUE_SHOULD_NOT_LEAK=1\n", encoding="utf-8")
    return root


def test_repo_api_invalid_path_and_404(fake_env):
    client = _client(fake_env)
    assert client.post("/api/repos", json={"path": str(fake_env / "not_exists")}).status_code == 400
    f = fake_env / "a.txt"
    f.write_text("x", encoding="utf-8")
    assert client.post("/api/repos", json={"path": str(f)}).status_code == 400
    assert client.post("/api/repos", json={"path": ""}).status_code == 400
    assert client.get("/api/repos").json() == []
    assert client.get("/api/repos/999999").status_code == 404
    assert client.get("/api/repos/999999/export").status_code == 404
    assert client.delete("/api/repos/999999").status_code == 404


def test_repo_create_poll_export_delete_flow(fake_env):
    client = _client(fake_env)
    repo = _make_repo_dir(fake_env / "demo_repo")

    r = client.post("/api/repos", json={"path": str(repo), "goal": "Agent 岗位项目讲解"})
    assert r.status_code == 200, r.text
    rid = r.json()["id"]

    d = {}
    for _ in range(120):
        d = client.get(f"/api/repos/{rid}").json()
        if d["status"] != "running":
            break
        time.sleep(0.2)
    assert d["status"] == "done", d.get("error")
    assert d["events"], "轮询应能拿到进度事件"
    assert any(e["node"] == "scan" for e in d["events"])
    assert any(e["node"] == "interview_cards" for e in d["events"])

    result = d["result"]
    assert set(result.keys()) == {"meta", "project_map", "key_flow", "decisions", "cards"}
    assert result["meta"]["files"] >= 3
    assert result["meta"]["languages"].get("Python", 0) >= 2
    assert result["project_map"]["modules"]
    assert result["key_flow"]["steps"]
    assert result["decisions"]
    assert result["cards"]

    items = client.get("/api/repos").json()
    assert len(items) == 1 and items[0]["id"] == rid
    assert items[0]["status"] == "done"
    assert items[0]["goal"] == "Agent 岗位项目讲解"
    assert items[0]["files"] == result["meta"]["files"]

    export = client.get(f"/api/repos/{rid}/export")
    assert export.status_code == 200
    text = export.text
    for heading in ["# 项目面试包", "## 一、项目地图", "## 二、黄金链路",
                    "## 三、设计决策", "## 四、面经卡片"]:
        assert heading in text
    assert "证据" in text
    assert "SECRET_VALUE_SHOULD_NOT_LEAK" not in text

    r = client.delete(f"/api/repos/{rid}")
    assert r.status_code == 200
    assert client.get(f"/api/repos/{rid}").status_code == 404
    assert client.get("/api/repos").json() == []


def test_repo_cleanup_stale_running(fake_env):
    from app.db import RepoProject, make_session
    from app.routers import repo as repo_router

    s = make_session()
    p = RepoProject(path=str(fake_env), name="stale", status="running")
    s.add(p)
    s.commit()
    pid = p.id
    s.close()

    assert repo_router.cleanup_stale_running() == 1
    s = make_session()
    row = s.get(RepoProject, pid)
    assert row.status == "failed" and "服务重启" in row.error
    s.close()


def test_repo_rejects_outside_allowed_root_and_hides_path(fake_env, tmp_path_factory):
    client = _client(fake_env)
    outside = tmp_path_factory.mktemp("outside_repo")
    (outside / "a.py").write_text("x = 1\n", encoding="utf-8")
    r = client.post("/api/repos", json={"path": str(outside)})
    assert r.status_code == 400
    assert "允许扫描" in r.json()["detail"]

    repo = _make_repo_dir(fake_env / "demo_repo2")
    rid = client.post("/api/repos", json={"path": str(repo)}).json()["id"]
    for _ in range(120):
        d = client.get(f"/api/repos/{rid}").json()
        if d["status"] != "running":
            break
        time.sleep(0.2)
    assert d["status"] == "done"
    items = client.get("/api/repos").json()
    assert "path" not in items[0], "列表不应暴露本机绝对路径"
    assert "path" not in client.get(f"/api/repos/{rid}").json()
    export = client.get(f"/api/repos/{rid}/export")
    assert str(repo) not in export.text


def test_api_token_guard(fake_env, monkeypatch):
    import app.main as m
    from app.config import get_settings
    from fastapi.testclient import TestClient

    monkeypatch.setenv("API_TOKEN", "secret-token")
    get_settings.cache_clear()
    try:
        client = TestClient(m.app)
        assert client.get("/api/analyses").status_code == 401
        assert client.get("/api/analyses", headers={"X-API-Token": "wrong"}).status_code == 401
        assert client.get("/api/analyses", headers={"X-API-Token": "secret-token"}).status_code == 200
        assert client.get("/api/analyses",
                          headers={"Authorization": "Bearer secret-token"}).status_code == 200
        assert client.get("/api/analyses?token=secret-token").status_code == 200
    finally:
        get_settings.cache_clear()


def test_upload_stream_limit_and_sanitized_error(fake_env, monkeypatch):
    import app.routers.prep as prep_router

    client = _client(fake_env)
    monkeypatch.setattr(prep_router, "MAX_UPLOAD_BYTES", 1024)
    r = client.post("/api/resumes",
                    files={"file": ("a.pdf", b"x" * 2048, "application/pdf")})
    assert r.status_code == 400 and "10MB" in r.json()["detail"]

    monkeypatch.setattr(prep_router, "MAX_UPLOAD_BYTES", 10 * 1024 * 1024)
    r = client.post("/api/resumes",
                    files={"file": ("bad.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert detail == "PDF 解析失败，请确认文件为可提取文本的 PDF"
    assert "Traceback" not in detail and "pdfplumber" not in detail


def test_whitespace_topic_and_answer_length_validation(fake_env):
    import pytest
    from app.routers.interview import AnswerBody, StartInterviewBody
    from app.routers.study import GenQuestionsBody
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        GenQuestionsBody(topic="   ")
    with pytest.raises(ValidationError):
        StartInterviewBody(topic=" \t ")
    with pytest.raises(ValidationError):
        AnswerBody(answer="x" * 4001)


def test_date_validation_and_list_semantics(fake_env, sample_resume_pdf, sample_jd_text):
    """日期校验统一为严格 YYYY-MM-DD；列表/计划接口对不存在分析返回 404。"""
    from datetime import date, timedelta

    client = _client(fake_env)
    assert client.get("/api/analyses/999999/questions").status_code == 404
    assert client.get("/api/analyses/999999/plan").status_code == 404
    assert client.get("/api/analyses/999999/interviews").status_code == 404

    with open(sample_resume_pdf, "rb") as f:
        rid = client.post("/api/resumes",
                          files={"file": ("r.pdf", f, "application/pdf")}).json()["id"]
    jid = client.post("/api/jds", json={"content": sample_jd_text}).json()["id"]
    for bad in ("20260105", "2026-02-30", "2026-W02-1"):
        r = client.post("/api/analyses",
                        json={"jd_id": jid, "resume_id": rid, "interview_date": bad})
        assert r.status_code == 422, f"{bad} 应被拒绝"

    future = (date.today() + timedelta(days=30)).isoformat()
    aid = client.post("/api/analyses",
                      json={"jd_id": jid, "resume_id": rid,
                            "interview_date": future}).json()["id"]
    for _ in range(120):
        d = client.get(f"/api/analyses/{aid}").json()
        if d["status"] != "running":
            break
        time.sleep(0.2)
    assert d["status"] == "done", d.get("error")
    topic = d["result"]["alignments"][0]["topic"]
    client.post(f"/api/analyses/{aid}/questions", json={"topic": topic, "count": 2})
    for bad in ("20260105", "2026-02-30"):
        r = client.post("/api/plan",
                        json={"analysis_id": aid, "days": 2, "interview_date": bad})
        assert r.status_code == 422, f"{bad} 应被拒绝"


def test_known_cancels_pending_reviews_and_rebuild_keeps_progress(
        fake_env, sample_resume_pdf, sample_jd_text):
    """自评「会」撤销未来未完成复习；重排时已复习过的题只排下一间隔。"""
    from datetime import date, timedelta

    client, aid, topic = _prep_done_client(fake_env, sample_resume_pdf, sample_jd_text)
    client.post(f"/api/analyses/{aid}/questions", json={"topic": topic, "count": 2})
    client.post("/api/plan", json={"analysis_id": aid, "days": 1})
    plan = client.get(f"/api/analyses/{aid}/plan").json()
    t0, t1 = plan[0]["tasks"][0], plan[0]["tasks"][1]
    base = date.fromisoformat(t0["date"])

    # 不会 → 1/3/7；再自评「会」→ 撤销全部未来未完成复习
    r = client.post(f"/api/tasks/{t0['task_id']}/mastery", json={"mastery": "unknown"})
    assert len(r.json()["scheduled_reviews"]) == 3
    r = client.post(f"/api/tasks/{t0['task_id']}/mastery", json={"mastery": "known"})
    assert sorted(r.json()["cancelled_reviews"]) == [
        (base + timedelta(days=d)).isoformat() for d in (1, 3, 7)]
    plan = client.get(f"/api/analyses/{aid}/plan").json()
    assert not any(t["is_repeat"] for day in plan for t in day["tasks"])

    # 第二题：不会 → 在 +1 复习上再评不会（只排 +3）→ 重排仍按下一间隔，不重铺 1/3/7
    client.post(f"/api/tasks/{t1['task_id']}/mastery", json={"mastery": "unknown"})
    plan = client.get(f"/api/analyses/{aid}/plan").json()
    d1 = next(t for day in plan for t in day["tasks"]
              if t["is_repeat"] and t["date"] == (base + timedelta(days=1)).isoformat())
    r = client.post(f"/api/tasks/{d1['task_id']}/mastery", json={"mastery": "unknown"})
    assert r.json()["scheduled_reviews"] == [(base + timedelta(days=4)).isoformat()]

    r = client.post("/api/plan", json={"analysis_id": aid, "days": 2})
    assert r.status_code == 200
    assert r.json()["review_tasks"] == 1, "已复习过的题重排只排下一个间隔"
    plan = client.get(f"/api/analyses/{aid}/plan").json()
    all_tasks = [t for day in plan for t in day["tasks"]]
    assert sum(1 for t in all_tasks if t["is_repeat"]) == 1
    base_tasks = [t for t in all_tasks if not t["is_repeat"]]
    assert all(t["done"] for t in base_tasks), "重排后已自评完成的题保持 done"
    assert any(t["mastery"] == "unknown" for t in base_tasks)
