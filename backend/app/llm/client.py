"""LLM 接入层：统一 chat_json 接口，主模型失败自动降级到备用模型。

所有模型走 OpenAI 兼容协议（DeepSeek / GLM 均支持），fake 模式返回固定
JSON 用于无 Key 联调。
"""

import json
import logging

from openai import OpenAI

from ..config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    pass


class OpenAICompatClient:
    def __init__(self, api_key: str, base_url: str, model: str, name: str):
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self.name = name

    def chat_json(self, system: str, user: str, temperature: float = 0.2) -> dict:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            raise LLMError(f"{self.name} 返回的不是合法 JSON: {content[:200]}") from e


class FakeClient:
    """无 Key 联调用：根据 system 提示里的任务标记返回固定结构。"""

    name = "fake"

    @staticmethod
    def _last_msg(transcript: list[dict], role: str) -> str:
        for m in reversed(transcript):
            if m.get("role") == role:
                return m.get("content", "")
        return ""

    def chat_json(self, system: str, user: str, temperature: float = 0.2) -> dict:
        if "jd_parse" in system:
            return {
                "position": "Agent 开发工程师",
                "hard_skills": [
                    {"name": "Python", "requirement": "扎实的 Python 工程能力", "weight": 0.9},
                    {"name": "RAG", "requirement": "熟悉检索增强生成的完整链路", "weight": 0.9},
                    {"name": "Agent 框架", "requirement": "用过 LangChain/LangGraph 之一", "weight": 0.9},
                    {"name": "Prompt 工程", "requirement": "能设计稳定的结构化输出 Prompt", "weight": 0.7},
                ],
                "soft_skills": [{"name": "沟通表达", "requirement": "能把技术方案讲清楚", "weight": 0.5}],
                "hidden_signals": ["JD 提到『评测』说明团队重视效果迭代"],
            }
        if "topic_decompose" in system:
            return {
                "topics": [
                    {"topic": "RAG 链路与优化（chunk 策略/检索评估/重排）", "from_skill": "RAG", "probability": "high"},
                    {"topic": "LangGraph 状态机与多 Agent 编排", "from_skill": "Agent 框架", "probability": "high"},
                    {"topic": "Function Calling 与结构化输出", "from_skill": "Prompt 工程", "probability": "high"},
                    {"topic": "Python 异步与工程化", "from_skill": "Python", "probability": "mid"},
                    {"topic": "LLM 应用评测方法", "from_skill": "RAG", "probability": "mid"},
                ]
            }
        if "resume_align" in system:
            return {
                "alignments": [
                    {"topic": "RAG 链路与优化（chunk 策略/检索评估/重排）", "status": "partial",
                     "evidence": "简历有 RAG 项目但未提评估环节", "suggestion": "准备检索评估指标 recall@k 的讲法"},
                    {"topic": "LangGraph 状态机与多 Agent 编排", "status": "covered", "evidence": "实习做过 Agent 工作流", "suggestion": ""},
                    {"topic": "Function Calling 与结构化输出", "status": "gap", "evidence": "简历无相关描述", "suggestion": "从零准备"},
                    {"topic": "Python 异步与工程化", "status": "covered", "evidence": "FastAPI 项目经验", "suggestion": ""},
                    {"topic": "LLM 应用评测方法", "status": "gap", "evidence": "简历无相关描述", "suggestion": "从零准备"},
                ]
            }
        if "question_gen" in system:
            topic = "LLM 考点"
            for line in user.splitlines():
                if line.startswith("考点："):
                    topic = line.replace("考点：", "").strip()
            return {
                "questions": [
                    {"question": f"请讲讲 {topic} 的核心原理，并结合你实习中的实际场景说明？",
                     "reference_answer": f"【{topic} 参考答案】要点一：定义与背景；要点二：核心流程与关键设计；"
                                         "要点三：常见坑与优化手段；要点四：结合实习项目的具体例子展开。"},
                    {"question": f"如果让你优化现有系统的 {topic} 部分，你会从哪几方面入手？",
                     "reference_answer": f"【{topic} 优化思路】先量化现状（建立评估指标），再定位瓶颈，"
                                         "然后按收益/成本排序逐项优化，最后回归验证。"},
                ]
            }
        if "interviewer_ask" in system:
            # 解析对话记录（机器标记行），决定开场还是追问
            transcript = []
            marker = "对话记录(JSON)："
            if marker in user:
                seg = user.split(marker, 1)[1].strip()
                try:
                    transcript = json.loads(seg)
                except json.JSONDecodeError:
                    transcript = []
            topic = "该考点"
            for line in user.splitlines():
                if line.startswith("聚焦考点："):
                    topic = line.replace("聚焦考点：", "").strip()
                    break
            n_iv = sum(1 for m in transcript if m.get("role") == "interviewer")
            if n_iv == 0:
                return {"question": f"请结合你简历里的相关经历，先谈谈你对「{topic}」的理解和实践。"}
            last_user = FakeClient._last_msg(transcript, "user")
            return {"question": f"你刚才提到「{last_user[:40]}」，能再展开讲讲当时的方案取舍和理由吗？"}
        if "interviewer_judge" in system:
            return {"grade": 7, "feedback": "方向正确，建议补充具体场景与权衡细节。", "decision": "continue"}
        if "interview_score" in system:
            return {
                "overall_score": 78,
                "summary": "整体表现中上。对核心概念有基本理解，能结合经历展开，但回答深度与结构化程度有待提升，部分论述缺少数据与权衡细节。",
                "strengths": ["能结合自己的实习经历作答", "概念方向基本正确"],
                "weaknesses": ["追问后深入不够", "缺少量化与对比"],
                "suggestions": ["用 STAR 法则组织项目回答", "多练 trade-off 类问题"],
                "highlights": ["对检索链路的整体理解到位"],
            }
        return {}


def _build_client(provider: str, settings: Settings):
    if provider == "deepseek":
        if not settings.deepseek_api_key:
            raise LLMError("DEEPSEEK_API_KEY 未配置")
        return OpenAICompatClient(
            settings.deepseek_api_key, settings.deepseek_base_url, settings.deepseek_model, "deepseek"
        )
    if provider == "glm":
        if not settings.glm_api_key:
            raise LLMError("GLM_API_KEY 未配置")
        return OpenAICompatClient(settings.glm_api_key, settings.glm_base_url, settings.glm_model, "glm")
    if provider == "fake":
        return FakeClient()
    raise LLMError(f"未知 LLM provider: {provider}")


class LLMRouter:
    """主备双通道：主模型任何异常都降级到备用模型。"""

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()

    def chat_json(self, system: str, user: str, temperature: float = 0.2) -> dict:
        settings = self._settings
        providers = [settings.llm_provider]
        if settings.llm_fallback_provider and settings.llm_fallback_provider != settings.llm_provider:
            providers.append(settings.llm_fallback_provider)
        if settings.fake_llm:
            providers = ["fake"]

        last_error: Exception | None = None
        for provider in providers:
            try:
                client = _build_client(provider, settings)
                logger.info("LLM 调用 provider=%s", provider)
                return client.chat_json(system, user, temperature)
            except Exception as e:  # 网络/限流/Key 无效等一律降级
                last_error = e
                logger.warning("provider=%s 调用失败，尝试降级: %s", provider, e)
        raise LLMError(f"所有 LLM 通道均失败: {last_error}")


def get_llm() -> LLMRouter:
    return LLMRouter()
