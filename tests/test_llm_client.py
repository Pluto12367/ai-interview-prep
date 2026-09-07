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


def test_router_falls_back_when_primary_unconfigured(fake_env, monkeypatch):
    """主模型未配 Key → 自动降级备用通道，返回有效结果。"""
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")  # 无 Key
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "fake")
    from app.config import get_settings
    from app.llm.client import get_llm

    get_settings.cache_clear()
    get_llm.cache_clear()
    try:
        out = get_llm().chat_json("sys", "user", task="jd_parse")
        assert out["position"]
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
