"""LLM 接入层：统一 chat_json 接口，主模型失败自动降级到备用模型。

所有模型走 OpenAI 兼容协议（DeepSeek / GLM 均支持），fake 模式返回固定
JSON 用于无 Key 联调。

fake 分发用显式 task 参数而不是解析 prompt 子串——prompt 措辞变更不会
静默破坏联调模式。
"""

import json
import logging
from functools import lru_cache

from openai import OpenAI

from ..config import Settings, get_settings

logger = logging.getLogger(__name__)

# OpenAI SDK 层超时与重试：网络挂起最多 60s，限流/瞬时错误 SDK 自动退避重试 2 次
LLM_TIMEOUT_SECONDS = 60
LLM_SDK_RETRIES = 2


class LLMError(Exception):
    pass


@lru_cache
def _openai_client(api_key: str, base_url: str) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=base_url,
                  timeout=LLM_TIMEOUT_SECONDS, max_retries=LLM_SDK_RETRIES)


class OpenAICompatClient:
    def __init__(self, api_key: str, base_url: str, model: str, name: str):
        self._client = _openai_client(api_key, base_url)
        self._model = model
        self.name = name

    def chat_json(self, system: str, user: str, temperature: float = 0.2,
                  task: str | None = None) -> dict:
        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                response_format={"type": "json_object"},
            )
        except Exception as e:  # noqa: BLE001 SDK 网络/超时/限流/鉴权错误统一包装，交由上层降级
            raise LLMError(f"{self.name} 调用失败: {e}") from e
        content = resp.choices[0].message.content
        if not content:
            raise LLMError(f"{self.name} 返回内容为空")
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            raise LLMError(f"{self.name} 返回的不是合法 JSON: {content[:200]}") from e


class FakeClient:
    """无 Key 联调用：按显式 task 参数返回固定结构。"""

    name = "fake"

    @staticmethod
    def _last_msg(transcript: list[dict], role: str) -> str:
        for m in reversed(transcript):
            if m.get("role") == role:
                return m.get("content", "")
        return ""

    def chat_json(self, system: str, user: str, temperature: float = 0.2,
                  task: str | None = None) -> dict:
        handler = getattr(self, f"_fake_{task}", None) if task else None
        if handler is None:
            raise LLMError(
                f"fake 模式缺少 task='{task}' 的处理分支；"
                "调用方必须通过 chat_json(..., task=...) 显式声明任务类型")
        return handler(user)

    # ---- 各任务固定返回 ----

    def _fake_jd_parse(self, user: str) -> dict:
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

    def _fake_topic_decompose(self, user: str) -> dict:
        return {
            "topics": [
                {"topic": "RAG 链路与优化（chunk 策略/检索评估/重排）", "from_skill": "RAG", "probability": "high"},
                {"topic": "LangGraph 状态机与多 Agent 编排", "from_skill": "Agent 框架", "probability": "high"},
                {"topic": "Function Calling 与结构化输出", "from_skill": "Prompt 工程", "probability": "high"},
                {"topic": "Python 异步与工程化", "from_skill": "Python", "probability": "mid"},
                {"topic": "LLM 应用评测方法", "from_skill": "RAG", "probability": "mid"},
            ]
        }

    def _fake_resume_align(self, user: str) -> dict:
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

    def _fake_question_gen(self, user: str) -> dict:
        topic = "LLM 考点"
        for line in user.splitlines():
            if line.startswith("考点："):
                topic = line.replace("考点：", "").strip()
                break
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

    def _fake_interviewer_ask(self, user: str) -> dict:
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
        last_user = self._last_msg(transcript, "user")
        return {"question": f"你刚才提到「{last_user[:40]}」，能再展开讲讲当时的方案取舍和理由吗？"}

    def _fake_interviewer_judge(self, user: str) -> dict:
        return {"grade": 7, "feedback": "方向正确，建议补充具体场景与权衡细节。", "decision": "continue"}

    def _fake_interview_score(self, user: str) -> dict:
        return {
            "overall_score": 78,
            "summary": "整体表现中上。对核心概念有基本理解，能结合经历展开，但回答深度与结构化程度有待提升，部分论述缺少数据与权衡细节。",
            "strengths": ["能结合自己的实习经历作答", "概念方向基本正确"],
            "weaknesses": ["追问后深入不够", "缺少量化与对比"],
            "suggestions": ["用 STAR 法则组织项目回答", "多练 trade-off 类问题"],
            "highlights": ["对检索链路的整体理解到位"],
        }

    def _fake_eval_prep_judge(self, user: str) -> dict:
        return {"scores": {"relevance": 6, "granularity": 6, "evidence": 6},
                "issues": ["fake judge：固定分数，仅用于链路冒烟"]}

    def _fake_eval_question_judge(self, user: str) -> dict:
        return {"scores": {"on_topic": 6, "answer_quality": 6},
                "issues": ["fake judge：固定分数，仅用于链路冒烟"]}

    # ---- 项目深挖 ----

    @staticmethod
    def _fake_repo_paths(user: str, limit: int = 2) -> list[str]:
        """从 prompt 的「仓库文件列表（相对路径）」段落里挑真实存在的相对路径。"""
        paths: list[str] = []
        marker = "仓库文件列表"
        if marker in user:
            seg = user.split(marker, 1)[1]
            for line in seg.splitlines():
                s = line.strip()
                if s.startswith("- "):
                    p = s[2:].strip().strip("`").split("（")[0].strip()
                    if p and not p.startswith("...") and p not in paths:
                        paths.append(p)
                elif paths:
                    break
                if len(paths) >= 100:
                    break
        visible = [p for p in paths if not p.startswith(".")]
        code_exts = (".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".java", ".rs")
        visible.sort(key=lambda p: (0 if p.endswith(code_exts) else 1 if p.endswith(".md") else 2))
        chosen = (visible or paths)[:limit]
        return chosen or ["README.md"]

    def _fake_repo_plan_modules(self, user: str) -> dict:
        paths = self._fake_repo_paths(user, 4)
        p1 = paths[0]
        p2 = paths[1] if len(paths) > 1 else p1
        return {
            "summary": "一个结构清晰、可扩展的工程项目，核心链路围绕入口编排与业务处理展开。",
            "modules": [
                {"name": "核心入口与编排",
                 "responsibility": "负责应用入口、请求路由与核心流程编排。",
                 "key_paths": [p1]},
                {"name": "业务与数据层",
                 "responsibility": "承担核心业务处理、数据模型与外部依赖集成。",
                 "key_paths": [p2]},
            ],
        }

    def _fake_repo_module_analyze(self, user: str) -> dict:
        return {
            "summary": "该模块职责边界清晰，核心流程集中且有明确的扩展点。",
            "key_points": ["入口与主流程职责分离，便于定位问题", "关键路径有结构化数据传递，便于测试与扩展"],
        }

    def _fake_repo_key_flow(self, user: str) -> dict:
        paths = self._fake_repo_paths(user, 3)
        p1 = paths[0]
        p2 = paths[1] if len(paths) > 1 else p1
        return {
            "name": "核心请求主链路",
            "steps": [
                {"order": 1, "title": "入口接收请求",
                 "description": "由入口模块接收输入并完成参数校验。",
                 "evidence": [{"path": p1, "line": 1}]},
                {"order": 2, "title": "核心业务处理",
                 "description": "调用核心业务模块完成主要处理流程并组装结构化结果。",
                 "evidence": [{"path": p2, "line": 1}]},
                {"order": 3, "title": "返回与持久化",
                 "description": "统一输出结果或写入存储，并记录可观测信息。",
                 "evidence": [{"path": p1, "line": 1}]},
            ],
        }

    def _fake_repo_design_decisions(self, user: str) -> dict:
        p = self._fake_repo_paths(user, 1)[0]
        return {
            "decisions": [
                {"decision": "采用模块化分层组织代码",
                 "rationale": "职责分离，便于独立测试与后续扩展。",
                 "alternatives": "单体脚本式实现 / 全部逻辑堆在入口文件",
                 "tradeoff": "增加少量目录与接口设计成本，换来可维护性。",
                 "evidence": [{"path": p}]},
                {"decision": "关键链路显式编排而非隐式调用",
                 "rationale": "流程可见、易调试，也便于替换单个环节。",
                 "alternatives": "隐式回调或硬编码流程",
                 "tradeoff": "需要维护编排层，但显著降低模块耦合。",
                 "evidence": [{"path": p}]},
            ],
        }

    def _fake_repo_interview_cards(self, user: str) -> dict:
        paths = self._fake_repo_paths(user, 3)
        p1 = paths[0]
        p2 = paths[1] if len(paths) > 1 else p1
        p3 = paths[2] if len(paths) > 2 else p1
        return {
            "cards": [
                {"id": "c1", "category": "项目背景",
                 "question": "请用一分钟介绍这个项目解决了什么问题？",
                 "followups": ["你负责哪一部分？", "项目最大的工程价值是什么？"],
                 "answer_30s": "这是一个围绕核心业务链路设计的工程项目，用模块化结构解决流程编排与扩展问题。",
                 "answer_2m": "项目从真实需求出发，把入口、业务处理与数据层拆开：入口负责校验与编排，业务层承担核心逻辑，数据层负责持久化与外部集成。这样拆分后每个环节可独立测试，也方便替换实现，代价是需要维护少量接口约定。",
                 "evidence": [{"path": p1, "line": 1}]},
                {"id": "c2", "category": "架构设计",
                 "question": "项目的模块是怎么划分的？为什么这样划分？",
                 "followups": ["模块之间如何通信？", "如果某个模块故障会怎样？"],
                 "answer_30s": "按职责边界拆成入口编排、业务处理和基础设施层，降低耦合。",
                 "answer_2m": "我按变更频率和职责边界做拆分：入口层只做参数校验与流程编排，业务层集中核心规则，基础设施层封装存储与外部调用。这样业务变化时不需要动入口与存储细节，代价是跨层调用需要更清晰的数据结构约定。",
                 "evidence": [{"path": p2, "line": 1}]},
                {"id": "c3", "category": "难点与优化",
                 "question": "项目里遇到的最难的问题是什么？你是怎么解决的？",
                 "followups": ["如何验证优化有效？", "还有哪些可以继续改进的点？"],
                 "answer_30s": "难点在于关键链路的状态与异常处理，我通过显式编排和结构化输出来收敛复杂度。",
                 "answer_2m": "最难的是让核心链路在异常场景下仍然可定位、可恢复。我先用显式流程把每一步输入输出结构化，再补充兜底与日志，最后用自动化测试覆盖异常分支。优化后问题定位更快，代价是多维护了一层编排与校验代码。",
                 "evidence": [{"path": p3, "line": 1}]},
            ],
        }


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
        return OpenAICompatClient(
            settings.glm_api_key, settings.glm_base_url, settings.glm_model, "glm"
        )
    if provider == "fake":
        return FakeClient()
    raise LLMError(f"未知 LLM provider: {provider}")


class LLMRouter:
    """主备双通道：主模型任何异常都降级到备用模型。"""

    def chat_json(self, system: str, user: str, temperature: float = 0.2,
                  task: str | None = None) -> dict:
        settings = get_settings()
        providers = [settings.llm_provider]
        fallback = settings.llm_fallback_provider
        if fallback and fallback != settings.llm_provider:
            if fallback == "fake" and settings.llm_provider != "fake":
                # 禁止生产链路把真实故障静默降级成固定假数据
                logger.warning("LLM_FALLBACK_PROVIDER=fake 已忽略：fake 只能作为主通道联调模式")
            else:
                providers.append(fallback)
        if settings.fake_llm:
            providers = ["fake"]

        last_error: Exception | None = None
        for idx, provider in enumerate(providers):
            try:
                client = _build_client(provider, settings)
                logger.info("LLM 调用 provider=%s task=%s", provider, task)
                result = client.chat_json(system, user, temperature, task)
                if idx > 0:
                    logger.warning("LLM 主通道失败，已降级到 provider=%s task=%s", provider, task)
                return result
            except LLMError as e:  # 仅捕获模型调用层错误，编程错误不应被吞掉
                last_error = e
                logger.warning("provider=%s 调用失败，尝试降级: %s", provider, e)
        raise LLMError(f"所有 LLM 通道均失败: {last_error}")


@lru_cache
def get_llm() -> LLMRouter:
    return LLMRouter()


def ask_json(system: str, user: str, task: str, temperature: float = 0.2) -> dict:
    """chat_json + schema 校验：输出不符合 TASK_SCHEMAS[task] 时，把校验错误
    反馈给模型重试一次；仍失败抛 LLMError，而不是让坏 dict 流进业务层。"""
    from pydantic import ValidationError

    from .schemas import TASK_SCHEMAS

    schema = TASK_SCHEMAS.get(task)
    last_err: Exception | None = None
    for attempt in (1, 2):
        data = get_llm().chat_json(system, user, temperature=temperature, task=task)
        if schema is None:
            return data
        try:
            return schema.model_validate(data).model_dump()
        except ValidationError as e:
            last_err = e
            logger.warning("task=%s 第 %d 次输出不符合 schema: %s", task, attempt, e)
            user = (f"{user}\n\n[上次输出未通过结构校验：{str(e)[:400]}。"
                    "请严格按 system 约定的 JSON 结构重新输出，不要缺字段]")
    raise LLMError(f"task={task} 输出连续不符合 schema: {last_err}")
