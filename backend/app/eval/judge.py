"""LLM-as-judge：只评规则覆盖不了的主观维度，按 rubric 输出 1-10 分。

judge 与被评链路共用 LLMRouter；建议 .env 里被评模型与 judge 模型错开
（如被评用 DeepSeek、judge 用 GLM），降低自我偏好。
"""

import json
import logging

from ..agents import prompts
from ..llm import LLMError, get_llm

logger = logging.getLogger(__name__)

EVAL_PREP_JUDGE_SYSTEM = """你是严格的 LLM 应用评测员。任务标记: eval_prep_judge
被评对象是一个「JD 解析→考点拆解→简历对齐」Agent 的输出。请按以下维度各打 1-10 分：

- relevance（相关性）：考点是否全部真实来源于 JD 的要求？出现与 JD 无关的考点扣分
- granularity（粒度可练习性）：考点是否具体到可以直接刷题练习？「RAG」太粗，
  「RAG 的 chunk 策略选择」合格；空泛套话扣分
- evidence（对齐依据）：简历对齐的 evidence 是否引用了简历中真实存在（或明确不存在）的依据？
  凭空捏造简历内容扣分

输出 JSON：{"scores": {"relevance": 1-10, "granularity": 1-10, "evidence": 1-10},
            "issues": ["具体问题，每条一句话"]}
只输出 JSON。"""

EVAL_QUESTION_JUDGE_SYSTEM = """你是严格的 LLM 应用评测员。任务标记: eval_question_judge
被评对象是一个「按考点出面试题」Agent 的输出。请按以下维度各打 1-10 分：

- on_topic（紧扣度）：题目是否紧扣给定考点本身？出现借知识库片段缝合出的偏题扣分
  （例：考点是「技术文档写作」，题目却在问 Prompt 设计——直接 1-3 分）
- answer_quality（答案质量）：参考答案是否分点、覆盖面试官想听的关键词、可直接背诵练习

输出 JSON：{"scores": {"on_topic": 1-10, "answer_quality": 1-10},
            "issues": ["具体问题，每条一句话"]}
只输出 JSON。"""


def _judge_llm():
    """judge 专用通道：配置了 eval_judge_provider 时用独立模型，防自我偏好。"""
    from ..config import get_settings
    from ..llm.client import _build_client

    provider = get_settings().eval_judge_provider
    if provider:
        return _build_client(provider, get_settings())
    return get_llm()


def _judge(system: str, payload: dict, task: str) -> dict:
    user = json.dumps(payload, ensure_ascii=False)
    try:
        result = _judge_llm().chat_json(system, user, task=task)
    except Exception as e:  # noqa: BLE001 judge 失败只丢评分，规则断言仍有效
        logger.warning("judge 调用失败，本条仅保留规则断言: %s", e)
        return {}
    scores = result.get("scores", {})
    clean = {k: v for k, v in scores.items() if isinstance(v, (int, float))}
    return {"scores": clean, "issues": [str(i) for i in result.get("issues", [])][:5]}


def judge_prep(jd: str, resume: str, result: dict) -> dict:
    """评备考分析输出。返回 {"scores": {...}, "issues": [...]}，失败返回空。"""
    topics = [t.get("topic", "") for t in result.get("topics", [])]
    alignments = [{"topic": a.get("topic"), "status": a.get("status"),
                   "evidence": a.get("evidence")} for a in result.get("alignments", [])]
    return _judge(
        EVAL_PREP_JUDGE_SYSTEM,
        {"jd": jd[:2000], "resume": resume[:2000],
         "topics": topics, "alignments": alignments},
        task="eval_prep_judge",
    )


def judge_question(topic: str, used_rag: bool, rag_refs: list, questions: list[dict]) -> dict:
    """评出题输出。"""
    return _judge(
        EVAL_QUESTION_JUDGE_SYSTEM,
        {"topic": topic, "used_rag": used_rag,
         "rag_refs": rag_refs,
         "questions": [{"question": q.get("question"),
                        "reference_answer": (q.get("reference_answer") or "")[:600]}
                       for q in questions]},
        task="eval_question_judge",
    )
