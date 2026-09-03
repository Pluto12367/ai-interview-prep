"""备考子图：JD 解析 -> 考点拆解 -> 简历对齐。

用 LangGraph 编排三个 LLM 节点，节点间通过共享 State 传递结构化数据；
每个节点完成后把进度写入 state["events"]，由路由层流式推给前端。
"""

import logging
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from ..llm import LLMError, get_llm
from . import prompts

logger = logging.getLogger(__name__)

STATUSES: dict[str, str] = {"covered": "✅ 已覆盖", "partial": "⚠️ 需补强", "gap": "❌ 盲区"}
PROBABILITY_ORDER: dict[str, int] = {"high": 0, "mid": 1, "low": 2}


class PrepState(TypedDict):
    jd_text: str
    resume_text: str
    jd_parsed: dict[str, Any]
    topics: list[dict[str, Any]]
    alignments: list[dict[str, Any]]
    events: list[dict[str, Any]]
    error: str | None


def _emit(state: PrepState, node: str, message: str) -> None:
    state["events"].append({"node": node, "message": message})


def _ask_json(system: str, user: str) -> dict:
    try:
        return get_llm().chat_json(system, user)
    except LLMError as e:
        raise RuntimeError(str(e)) from e


def parse_jd_node(state: PrepState) -> dict:
    _emit(state, "parse_jd", "正在解析 JD，提取技能要求与隐含信号…")
    parsed = _ask_json(prompts.JD_PARSE_SYSTEM, state["jd_text"])
    _emit(state, "parse_jd", f"JD 解析完成：{parsed.get('position', '未知岗位')}，"
          f"硬技能 {len(parsed.get('hard_skills', []))} 项")
    return {"jd_parsed": parsed}


def decompose_topics_node(state: PrepState) -> dict:
    _emit(state, "decompose_topics", "正在把技能要求拆解为可练习的考点清单…")
    user = f"JD 解析结果：\n{state['jd_parsed']}"
    result = _ask_json(prompts.TOPIC_DECOMPOSE_SYSTEM, user)
    topics = result.get("topics", [])
    topics.sort(key=lambda t: PROBABILITY_ORDER.get(t.get("probability", "low"), 2))
    _emit(state, "decompose_topics", f"拆解出 {len(topics)} 个考点")
    return {"topics": topics}


def align_resume_node(state: PrepState) -> dict:
    _emit(state, "align_resume", "正在对照简历，标记每个考点的掌握状态…")
    topic_list = "\n".join(f"- {t['topic']}" for t in state["topics"])
    user = f"考点清单：\n{topic_list}\n\n候选人简历：\n{state['resume_text'][:6000]}"
    result = _ask_json(prompts.RESUME_ALIGN_SYSTEM, user)
    alignments = result.get("alignments", [])

    prob_by_topic = {t["topic"]: t.get("probability", "low") for t in state["topics"]}
    for a in alignments:
        a["probability"] = prob_by_topic.get(a["topic"], "low")
    alignments.sort(key=lambda a: (PROBABILITY_ORDER.get(a.get("probability"), 2),
                                   {"gap": 0, "partial": 1, "covered": 2}.get(a.get("status"), 3)))

    counts = {"covered": 0, "partial": 0, "gap": 0}
    for a in alignments:
        counts[a["status"]] = counts.get(a["status"], 0) + 1
    _emit(state, "align_resume",
          f"对齐完成：✅已覆盖 {counts['covered']} / ⚠️需补强 {counts['partial']} / ❌盲区 {counts['gap']}")
    return {"alignments": alignments}


def build_prep_graph():
    graph = StateGraph(PrepState)
    graph.add_node("parse_jd", parse_jd_node)
    graph.add_node("decompose_topics", decompose_topics_node)
    graph.add_node("align_resume", align_resume_node)
    graph.add_edge(START, "parse_jd")
    graph.add_edge("parse_jd", "decompose_topics")
    graph.add_edge("decompose_topics", "align_resume")
    graph.add_edge("align_resume", END)
    return graph.compile()


prep_graph = build_prep_graph()


def run_prep(jd_text: str, resume_text: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """同步执行整张图，返回 (最终结果, 事件流)。"""
    state: PrepState = {
        "jd_text": jd_text,
        "resume_text": resume_text,
        "jd_parsed": {},
        "topics": [],
        "alignments": [],
        "events": [],
        "error": None,
    }
    final = prep_graph.invoke(state)
    result = {
        "position": final["jd_parsed"].get("position", ""),
        "jd_parsed": final["jd_parsed"],
        "topics": final["topics"],
        "alignments": final["alignments"],
    }
    return result, final["events"]
