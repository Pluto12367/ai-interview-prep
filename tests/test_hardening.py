"""P0/P1 修复的回归测试：熔断、任务并发、迁移、时区、评测退出码等。"""

import sqlite3
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_embedder_circuit_breaker(fake_env, monkeypatch):
    import app.kb.store as store

    calls = {"n": 0}

    class _Emb:
        def create(self, **kwargs):
            calls["n"] += 1
            raise RuntimeError("Error code: 429 quota exceeded")

    client = SimpleNamespace(embeddings=_Emb())
    monkeypatch.setattr(store, "_openai_embed_client", lambda *a, **k: client)
    settings = SimpleNamespace(embedding_provider="glm", glm_api_key="k",
                               glm_base_url="u", glm_embedding_model="m")
    emb = store.Embedder(settings)
    for _ in range(2):
        with pytest.raises(store.KBUnavailable):
            emb.embed(["hello"])
    assert calls["n"] == 1, "熔断后不应再次调用 embedding 服务"


def test_task_registry_limits_concurrency_and_returns_copies():
    from app.services.job_runner import TaskRegistry

    reg = TaskRegistry("test", ttl_seconds=60, max_concurrent=1)
    gate = threading.Event()
    started = threading.Event()

    def _job():
        started.set()
        gate.wait(2)

    assert reg.start(1, _job) is True
    assert started.wait(1)
    assert reg.start(2, _job) is False, "并发已满时应拒绝新任务"
    reg.push_events(1, [{"message": "a"}])
    snap = reg.get(1)
    snap["events"].append({"message": "mutated"})
    assert len(reg.get(1)["events"]) == 1, "get 应返回副本，避免外部修改内部状态"

    gate.set()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if reg.start(2, lambda: reg.finish(2, status="done")):
            break
        time.sleep(0.02)
    else:
        pytest.fail("任务结束后并发槽位未释放")
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and reg.get(2)["status"] != "done":
        time.sleep(0.02)
    assert reg.get(2)["status"] == "done"


def test_migrate_adds_missing_columns_and_enables_wal(fake_env, tmp_path, monkeypatch):
    from app.config import get_settings
    from app.db import _reset_engines, get_engine
    from sqlalchemy import text

    db_path = tmp_path / "legacy.db"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE analyses (id INTEGER PRIMARY KEY, jd_id INTEGER, resume_id INTEGER, "
                "status VARCHAR(32), result JSON, error TEXT, created_at DATETIME)")
    con.execute("CREATE TABLE study_tasks (id INTEGER PRIMARY KEY, analysis_id INTEGER, "
                "question_id INTEGER, day_index INTEGER, scheduled_date VARCHAR(10), "
                "topic VARCHAR(255), done BOOLEAN, created_at DATETIME)")
    con.commit()
    con.close()

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()
    _reset_engines()
    engine = get_engine()
    try:
        with engine.connect() as conn:
            cols = {r[1] for r in conn.execute(text("PRAGMA table_info(analyses)"))}
            assert {"position", "topic_total", "gap_count", "interview_date"} <= cols
            tcols = {r[1] for r in conn.execute(text("PRAGMA table_info(study_tasks)"))}
            assert "mastery" in tcols
            assert conn.execute(text("PRAGMA journal_mode")).scalar().lower() == "wal"
    finally:
        _reset_engines()
        get_settings.cache_clear()


def test_local_time_str_converts_utc_to_local():
    from app.db import local_time_str

    tz = timezone(timedelta(hours=8))
    assert local_time_str(datetime(2026, 1, 1, 0, 0), tz=tz) == "01-01 08:00"
    aware = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    assert local_time_str(aware, "%Y-%m-%d %H:%M", tz=tz) == "2026-01-01 08:00"


def test_pdf_max_pages_limit(sample_resume_pdf):
    from app.services.pdf_parser import extract_pdf_text

    with pytest.raises(ValueError):
        extract_pdf_text(str(sample_resume_pdf), max_pages=0)


def test_run_eval_exits_nonzero_on_rule_failure(fake_env, monkeypatch, tmp_path):
    import importlib.util

    from app.eval.schemas import CaseResult

    script = Path(__file__).resolve().parent.parent / "scripts" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("run_eval_test", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    bad = CaseResult(case_id="x", case_name="x", suite="question",
                     rule_pass=False, rule_failures=["fail"])
    monkeypatch.setattr(mod.runner, "run_suite", lambda name, limit=None: [(bad, {})])
    monkeypatch.setattr(mod.report, "write_report", lambda suites: tmp_path / "r.md")
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--suite", "question"])
    with pytest.raises(SystemExit) as ei:
        mod.main()
    assert ei.value.code == 1


def test_repo_pack_under_ignored_parent_dir(fake_env):
    from app.agents.repo_graph import run_repo_pack

    root = fake_env / "data" / "demo_repo"
    (root / "app").mkdir(parents=True)
    (root / "app" / "main.py").write_text("def main():\n    return 1\n", encoding="utf-8")
    result, _ = run_repo_pack(str(root))
    assert result["project_map"]["modules"]
    ev = result["key_flow"]["steps"][0]["evidence"][0]
    assert not ev.get("unverified"), "仓库位于 data 父目录下时证据路径不应被误判"


def test_parse_iso_date_strict():
    from datetime import date

    from app.services.validation import parse_iso_date

    assert parse_iso_date("2026-01-05") == date(2026, 1, 5)
    assert parse_iso_date(" 2026-01-05 ") == date(2026, 1, 5)
    assert parse_iso_date("20260105") is None
    assert parse_iso_date("2026-02-30") is None
    assert parse_iso_date("2026-W02-1") is None
    assert parse_iso_date("") is None
    assert parse_iso_date(None) is None


def test_schedule_repeats_idempotent_within_same_session(fake_env):
    """autoflush=False 下同会话重复调用 _schedule_repeats 也不重复插入。"""
    from app.db import JD, Analysis, Question, Resume, StudyTask, make_session
    from app.routers.study import _schedule_repeats

    s = make_session()
    try:
        jd = JD(content="x" * 50)
        resume = Resume(filename="r.pdf", raw_text="y" * 100)
        s.add_all([jd, resume])
        s.commit()
        a = Analysis(jd_id=jd.id, resume_id=resume.id, status="done", result={})
        s.add(a)
        s.commit()
        q = Question(analysis_id=a.id, topic="t", question="q", reference_answer="a")
        s.add(q)
        s.commit()
        base = StudyTask(analysis_id=a.id, question_id=q.id, topic="t",
                         day_index=0, scheduled_date="2026-12-18", done=False)
        s.add(base)
        s.commit()
        first = _schedule_repeats(s, base, (1, 3, 7))
        second = _schedule_repeats(s, base, (1, 3, 7))
        assert first == ["2026-12-19", "2026-12-21", "2026-12-25"]
        assert second == []
        count = (s.query(StudyTask)
                 .filter_by(analysis_id=a.id, question_id=q.id).count())
        assert count == 4  # 1 个主任务 + 3 个复习任务
    finally:
        s.close()
