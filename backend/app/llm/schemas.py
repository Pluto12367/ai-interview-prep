"""LLM 任务输出的 schema 校验层。

每个 task 对应一个 pydantic 模型：chat_json 返回的 dict 先经 model_validate
再交给业务代码，杜绝「LLM 少返回一个字段 -> KeyError -> 500」这类坏输出
直接打到路由层。校验失败自动带错误信息重试一次，仍失败抛 LLMError。

fake 模式的固定返回同样过这套 schema，保证联调与真实链路结构一致。
"""

import logging
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)


def _to_int(v: Any) -> int:
    """LLM 常把整数给成 78.0 / "78"，统一收拢为 int（四舍五入）。"""
    if isinstance(v, bool):
        raise ValueError("score 不能是布尔值")
    return int(round(float(v)))


class HardSkill(BaseModel):
    name: str = ""
    requirement: str = ""
    weight: float = 0.5


class JDParsed(BaseModel):
    position: str = ""
    hard_skills: list[HardSkill] = Field(default_factory=list)
    soft_skills: list[HardSkill] = Field(default_factory=list)
    hidden_signals: list[str] = Field(default_factory=list)


class Topic(BaseModel):
    topic: str = Field(min_length=1)
    from_skill: str = ""
    probability: str = "mid"


class TopicDecompose(BaseModel):
    topics: list[Topic] = Field(min_length=1)


class Alignment(BaseModel):
    topic: str = Field(min_length=1)
    status: Literal["covered", "partial", "gap"]
    evidence: str = ""
    suggestion: str = ""


class ResumeAlign(BaseModel):
    alignments: list[Alignment] = Field(min_length=1)


class GenQuestion(BaseModel):
    question: str = Field(min_length=1)
    reference_answer: str = ""


class QuestionGen(BaseModel):
    questions: list[GenQuestion] = Field(min_length=1)


class InterviewerAsk(BaseModel):
    question: str = ""


class InterviewerJudge(BaseModel):
    grade: int = 6
    feedback: str = ""
    decision: str = "continue"

    _grade_int = field_validator("grade", mode="before")(_to_int)


class InterviewScore(BaseModel):
    # 必填且限定 0-100：缺字段/越界由 ask_json 触发重试，绝不把兜底 0 当真实分数展示
    overall_score: int = Field(ge=0, le=100)
    summary: str = ""
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)

    _score_int = field_validator("overall_score", mode="before")(_to_int)


class EvalJudge(BaseModel):
    scores: dict[str, float] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)


# ---- 项目深挖（本地仓库 -> 面试包） ----

def _line_to_int(v: Any) -> int:
    if v is None or v == "":
        return 1
    return _to_int(v)


def _as_str(v: Any) -> str:
    if v is None:
        return ""
    return v if isinstance(v, str) else str(v)


def _as_str_list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v]
    return [str(v)]


class RepoModule(BaseModel):
    name: str = Field(min_length=1)
    responsibility: str = ""
    key_paths: list[str] = Field(default_factory=list)


class RepoPlanModules(BaseModel):
    summary: str = ""
    modules: list[RepoModule] = Field(min_length=1)


class RepoModuleAnalysis(BaseModel):
    summary: str = ""
    key_points: list[str] = Field(default_factory=list)


class RepoPathEvidence(BaseModel):
    path: str = ""


class RepoLineEvidence(BaseModel):
    path: str = ""
    line: int = 1
    _line_int = field_validator("line", mode="before")(_line_to_int)


class RepoFlowStep(BaseModel):
    order: int = 1
    title: str = ""
    description: str = ""
    evidence: list[RepoLineEvidence] = Field(default_factory=list)
    _order_int = field_validator("order", mode="before")(_line_to_int)


class RepoKeyFlow(BaseModel):
    name: str = ""
    steps: list[RepoFlowStep] = Field(default_factory=list)


class RepoDecision(BaseModel):
    decision: str = ""
    rationale: str = ""
    alternatives: str = ""
    tradeoff: str = ""
    evidence: list[RepoPathEvidence] = Field(default_factory=list)
    _alts_str = field_validator("alternatives", mode="before")(_as_str)


class RepoDecisions(BaseModel):
    decisions: list[RepoDecision] = Field(default_factory=list)


class RepoInterviewCard(BaseModel):
    id: str = ""
    category: str = ""
    question: str = ""
    followups: list[str] = Field(default_factory=list)
    answer_30s: str = ""
    answer_2m: str = ""
    evidence: list[RepoLineEvidence] = Field(default_factory=list)
    _id_str = field_validator("id", mode="before")(_as_str)
    _followups_list = field_validator("followups", mode="before")(_as_str_list)


class RepoInterviewCards(BaseModel):
    cards: list[RepoInterviewCard] = Field(default_factory=list)


# task 名 -> 输出模型；与 chat_json(..., task=...) 的显式任务标记一一对应
TASK_SCHEMAS: dict[str, type[BaseModel]] = {
    "jd_parse": JDParsed,
    "topic_decompose": TopicDecompose,
    "resume_align": ResumeAlign,
    "question_gen": QuestionGen,
    "interviewer_ask": InterviewerAsk,
    "interviewer_judge": InterviewerJudge,
    "interview_score": InterviewScore,
    "eval_prep_judge": EvalJudge,
    "eval_question_judge": EvalJudge,
    "repo_plan_modules": RepoPlanModules,
    "repo_module_analyze": RepoModuleAnalysis,
    "repo_key_flow": RepoKeyFlow,
    "repo_design_decisions": RepoDecisions,
    "repo_interview_cards": RepoInterviewCards,
}
