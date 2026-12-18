"""pytest 公共夹具：全部测试跑在 fake LLM/embedding + 隔离的临时目录上，
不消耗任何真实 API 额度。

关键点：config/llm/kb 用 lru_cache 缓存，db 与 interview 图持有模块级全局，
每个测试必须重置，否则会串到上一个测试的临时目录或真实 .env 配置。
"""

import random
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"

_iv_counter = random.randint(10_000, 1_000_000)


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    """隔离的 fake 环境：LLM/embedding 全 fake，存储指向 tmp_path。"""
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "fake")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("CHROMA_DIR", (tmp_path / "chroma").as_posix())
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.setenv("REPO_ALLOWED_ROOTS", tmp_path.as_posix())
    monkeypatch.setenv("RAG_HIT_THRESHOLD", "0.08")
    monkeypatch.setenv("FAKE_LLM", "0")
    monkeypatch.setenv("API_TOKEN", "")
    # 隔离真实密钥：避免测试意外打到真实 API（需要真实通道的用例自行 monkeypatch）
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("GLM_API_KEY", "")
    monkeypatch.delenv("EVAL_JUDGE_PROVIDER", raising=False)

    _reset_state()
    yield tmp_path
    _reset_state()


def _reset_state():
    from app.agents import interview_graph as ig
    from app.config import get_settings
    from app.db import _reset_engines
    from app.kb.store import get_kb
    from app.llm.client import get_llm
    from app.routers import prep as prep_router
    from app.routers import repo as repo_router

    get_settings.cache_clear()
    get_llm.cache_clear()
    get_kb.cache_clear()
    _reset_engines()
    if ig._saver is not None:
        try:
            ig._saver.conn.close()
        except Exception:
            pass
    ig._graph = None
    ig._saver = None
    ig._thread_locks.clear()
    prep_router._tasks.clear()
    repo_router._tasks.clear()


@pytest.fixture
def iv_id():
    """每个测试用例唯一的面试 thread id，避免 checkpointer 串状态。"""
    global _iv_counter
    _iv_counter += 1
    return _iv_counter


@pytest.fixture
def sample_resume_pdf():
    return Path(__file__).resolve().parent.parent / "samples" / "sample_resume.pdf"


@pytest.fixture
def sample_jd_text():
    text = (Path(__file__).resolve().parent.parent / "samples" / "sample_jd.md").read_text(encoding="utf-8")
    return "\n".join(line for line in text.splitlines()
                     if not line.startswith("#") and not line.startswith(">") and line.strip())
