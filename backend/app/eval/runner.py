"""评测执行器：规则断言（确定性、零成本）+ LLM-as-judge（主观维度）。"""

import json
import logging
from pathlib import Path

from ..agents.prep_graph import run_prep
from ..agents.question_graph import generate_for_topic
from ..constants import ALIGNMENT_STATUSES
from . import judge
from .schemas import CaseResult, PrepCase, QuestionCase

logger = logging.getLogger(__name__)

CASES_DIR = Path(__file__).resolve().parent.parent.parent.parent / "tests" / "eval_cases"


def load_cases(filename: str) -> list[dict]:
    path = CASES_DIR / filename
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("//"):
            cases.append(json.loads(line))
    return cases


# ---------- prep 套件 ----------

def _prep_rules(case: PrepCase, result: dict) -> list[str]:
    failures = []
    topics = result.get("topics", [])
    alignments = result.get("alignments", [])
    n = len(topics)
    if not (case.expect.min_topics <= n <= case.expect.max_topics):
        failures.append(f"考点数量 {n} 不在 [{case.expect.min_topics}, {case.expect.max_topics}]")
    topic_text = " ".join(t.get("topic", "") for t in topics)
    for kw in case.expect.must_cover:
        if kw.lower() not in topic_text.lower():
            failures.append(f"未覆盖必备关键词: {kw}")
    n_high = sum(1 for t in topics if t.get("probability") == "high")
    if n_high < case.expect.min_high_probability:
        failures.append(f"high 概率考点 {n_high} < 要求 {case.expect.min_high_probability}")
    if case.expect.valid_statuses:
        bad = [a.get("status") for a in alignments
               if a.get("status") not in ALIGNMENT_STATUSES]
        if bad:
            failures.append(f"对齐出现非法 status: {bad}")
    return failures


def run_prep_case(case: PrepCase) -> tuple[CaseResult, dict]:
    """返回 (评测结果, 原始输出)，原始输出供报告展开展示。"""
    res = CaseResult(case_id=case.id, case_name=case.name, suite="prep")
    try:
        raw, _events = run_prep(case.jd, case.resume)
    except Exception as e:  # noqa: BLE001
        res.error = str(e)
        return res, {}
    res.rule_failures = _prep_rules(case, raw)
    res.rule_pass = not res.rule_failures
    judged = judge.judge_prep(case.jd, case.resume, raw)
    res.judge = judged.get("scores", {})
    res.judge_issues = judged.get("issues", [])
    return res, raw


# ---------- question 套件 ----------

def _question_rules(case: QuestionCase, out: dict) -> list[str]:
    failures = []
    questions = out.get("questions", [])
    if not questions:
        return ["未产出任何题目"]
    for i, q in enumerate(questions, 1):
        if len(q.get("question", "")) < case.expect.min_question_length:
            failures.append(f"Q{i} 题干过短")
        if case.expect.has_answer and len(q.get("reference_answer", "")) < 50:
            failures.append(f"Q{i} 参考答案缺失或过短")
    if case.expect.expect_rag is True and not out.get("used_rag"):
        failures.append("期望命中知识库但走了自由生成")
    if case.expect.expect_rag is False and out.get("used_rag"):
        failures.append("期望自由生成但命中了知识库")
    return failures


def run_question_case(case: QuestionCase) -> tuple[CaseResult, dict]:
    res = CaseResult(case_id=case.id, case_name=case.name, suite="question")
    try:
        raw = generate_for_topic(case.topic, case.count)
    except Exception as e:  # noqa: BLE001
        res.error = str(e)
        return res, {}
    res.rule_failures = _question_rules(case, raw)
    res.rule_pass = not res.rule_failures
    judged = judge.judge_question(case.topic, raw.get("used_rag", False),
                                  raw.get("rag_refs", []), raw.get("questions", []))
    res.judge = judged.get("scores", {})
    res.judge_issues = judged.get("issues", [])
    return res, raw


SUITES = {
    "prep": ("prep_cases.jsonl", PrepCase, run_prep_case),
    "question": ("question_cases.jsonl", QuestionCase, run_question_case),
}


def run_suite(name: str, limit: int | None = None) -> list[tuple[CaseResult, dict]]:
    filename, case_cls, runner = SUITES[name]
    cases = [case_cls(**c) for c in load_cases(filename)]
    if limit:
        cases = cases[:limit]
    results = []
    for case in cases:
        logger.info("评测 %s [%s]", case.id, case.name)
        results.append(runner(case))
    return results
