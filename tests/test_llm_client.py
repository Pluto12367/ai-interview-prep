"""LLM 接入层单测：fake 分发、主备降级、异常语义。"""


def test_fake_dispatch_by_task(fake_env):
    from app.llm.client import FakeClient

    out = FakeClient().chat_json("sys", "user", task="jd_parse")
    assert out["position"]
    assert isinstance(out["hard_skills"], list)


def test_fake_unknown_task_raises(fake_env):
    """task 缺失或未知必须报错，而不是静默返回 {}（防 prompt 标记漂移后联调静默失效）。"""
    import pytest
    from app.llm.client import FakeClient, LLMError

    with pytest.raises(LLMError):
        FakeClient().chat_json("sys", "user", task="no_such_task")
    with pytest.raises(LLMError):
        FakeClient().chat_json("sys", "user")  # 不传 task


def test_fake_fallback_is_refused_for_real_primary(fake_env, monkeypatch):
    """回归：主通道真实模型未配 Key 时，禁止静默降级到 fake 返回假数据。"""
    import pytest

    monkeypatch.setenv("LLM_PROVIDER", "deepseek")  # 无 Key
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "fake")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    from app.config import get_settings
    from app.llm.client import LLMError, get_llm

    get_settings.cache_clear()
    get_llm.cache_clear()
    try:
        with pytest.raises(LLMError):
            get_llm().chat_json("sys", "user", task="jd_parse")
    finally:
        get_settings.cache_clear()
        get_llm.cache_clear()


def test_router_falls_back_to_real_backup(fake_env, monkeypatch):
    """主模型未配 Key 时可降级到另一个真实通道（用 fake 模拟真实备用通道的返回）。"""
    from app.config import get_settings
    from app.llm.client import FakeClient, get_llm

    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "glm")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("GLM_API_KEY", "sk-test")
    monkeypatch.setattr(FakeClient, "_fake_jd_parse", lambda self, user: {"position": "备用通道"})
    # 让备用 glm 客户端走 FakeClient 逻辑（不发起真实网络请求）
    import app.llm.client as client_mod

    orig_build = client_mod._build_client

    def _build(provider, settings):
        if provider == "glm":
            return FakeClient()
        return orig_build(provider, settings)

    monkeypatch.setattr(client_mod, "_build_client", _build)
    get_settings.cache_clear()
    get_llm.cache_clear()
    try:
        out = get_llm().chat_json("sys", "user", task="jd_parse")
        assert out["position"] == "备用通道"
    finally:
        get_settings.cache_clear()
        get_llm.cache_clear()


def test_router_all_channels_down(fake_env, monkeypatch):
    """主备都失败 → 抛 LLMError 而非原始 SDK 异常。清空 Key 防止打到真实 API。"""
    import pytest

    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "glm")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("GLM_API_KEY", "")
    from app.config import get_settings
    from app.llm.client import LLMError, get_llm

    get_settings.cache_clear()
    get_llm.cache_clear()
    try:
        with pytest.raises(LLMError):
            get_llm().chat_json("sys", "user", task="jd_parse")
    finally:
        get_settings.cache_clear()
        get_llm.cache_clear()


def test_null_content_raises_llm_error(fake_env):
    """模型返回 content=None 时应抛 LLMError（触发降级），而非 json.loads(None) 的 TypeError。"""
    from types import SimpleNamespace

    from app.llm.client import LLMError, OpenAICompatClient
    from openai import OpenAI

    null_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))])

    class _FakeCompletions:
        def create(self, **kwargs):
            return null_resp

    client = OpenAICompatClient("sk-test", "https://example.com", "m", "test")
    client._client = OpenAI(api_key="sk-test", base_url="https://example.com")
    client._client.chat.completions = _FakeCompletions()

    raised = False
    try:
        client.chat_json("sys", "user", task="jd_parse")
    except LLMError:
        raised = True
    assert raised, "content=None 必须抛 LLMError"


def _patch_router_with(outputs: list[dict], monkeypatch):
    """把 LLMRouter.chat_json 换成按序返回 outputs 的假实现，模拟真实模型的坏输出。
    patch 类方法而非 get_llm 本身，避免 conftest teardown 调 cache_clear 时炸掉。"""
    from app.llm.client import LLMRouter

    state = {"calls": 0}

    def seq_chat_json(self, system, user, temperature=0.2, task=None):
        out = outputs[min(state["calls"], len(outputs) - 1)]
        state["calls"] += 1
        return out

    monkeypatch.setattr(LLMRouter, "chat_json", seq_chat_json)
    return state


def test_ask_json_validates_and_retries_then_succeeds(fake_env, monkeypatch):
    """坏输出（缺字段）→ 带校验错误重试 → 第二次合法则成功返回规范化 dict。"""
    from app.llm.client import ask_json

    _patch_router_with([
        {"topics": []},  # 缺必填且为空，校验失败
        {"topics": [{"topic": "RAG 检索评估", "from_skill": "RAG", "probability": "high"}]},
    ], monkeypatch)

    out = ask_json("sys", "user", task="topic_decompose")
    assert out["topics"][0]["topic"] == "RAG 检索评估"


def test_ask_json_raises_after_persistent_bad_output(fake_env, monkeypatch):
    """连续两次坏输出必须抛 LLMError，而不是让坏 dict 流进业务层。"""
    import pytest
    from app.llm.client import LLMError, ask_json

    _patch_router_with([{"no_questions": 1}, {"no_questions": 2}], monkeypatch)
    with pytest.raises(LLMError, match="schema"):
        ask_json("sys", "user", task="question_gen")


def test_ask_json_coerces_scores(fake_env):
    """grade/overall_score 给成 78.0、"78" 这类形态时收拢为 int。"""
    from app.llm.schemas import InterviewScore

    out = InterviewScore.model_validate({"overall_score": "78"}).model_dump()
    assert out["overall_score"] == 78 and isinstance(out["overall_score"], int)


def test_interview_score_requires_range(fake_env):
    import pytest
    from app.llm.schemas import InterviewScore
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        InterviewScore.model_validate({})
    with pytest.raises(ValidationError):
        InterviewScore.model_validate({"overall_score": 999})
    with pytest.raises(ValidationError):
        InterviewScore.model_validate({"overall_score": -1})
