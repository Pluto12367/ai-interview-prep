"""评测数据结构：用例与结果。评测集见 tests/eval_cases/*.jsonl。"""

from typing import Any

from pydantic import BaseModel, Field


class PrepExpect(BaseModel):
    """JD→考点拆解用例的期望约束（规则断言部分）。"""

    min_topics: int = 5
    max_topics: int = 12
    must_cover: list[str] = Field(default_factory=list)  # 关键词，任一考点命中即可
    min_high_probability: int = 0  # high 概率考点的最少数量
    valid_statuses: bool = True  # 对齐 status 必须是 covered/partial/gap


class PrepCase(BaseModel):
    id: str
    name: str
    jd: str
    resume: str
    expect: PrepExpect = Field(default_factory=PrepExpect)


class QuestionExpect(BaseModel):
    has_answer: bool = True  # 必须有非空参考答案
    min_question_length: int = 10
    expect_rag: bool | None = None  # True=必须命中知识库 / False=必须不命中 / None=不限定


class QuestionCase(BaseModel):
    id: str
    name: str
    topic: str
    count: int = 2
    expect: QuestionExpect = Field(default_factory=QuestionExpect)


class CaseResult(BaseModel):
    case_id: str
    case_name: str
    suite: str  # prep / question
    rule_pass: bool = True
    rule_failures: list[str] = Field(default_factory=list)
    judge: dict[str, Any] = Field(default_factory=dict)  # {维度: 分数1-10}
    judge_issues: list[str] = Field(default_factory=list)
    error: str | None = None

    @property
    def judge_avg(self) -> float | None:
        scores = [v for v in self.judge.values() if isinstance(v, (int, float))]
        return round(sum(scores) / len(scores), 2) if scores else None

    @property
    def passed(self) -> bool:
        return self.rule_pass and self.error is None
