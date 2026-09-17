"""备考子图：JD 解析 -> 考点拆解 -> 简历对齐。

用 LangGraph 编排三个 LLM 节点，节点间通过共享 State 传递结构化数据。
events 用 operator.add reducer 累积：每个节点把本轮进度事件作为增量返回
（不 mutate 共享 state），run_prep 用 stream(updates) 逐节点取出并通过
on_events 回调实时推给路由层——前端轮询看到的是真进度而非完成后的回放。
"""

import logging
import operator
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from ..llm import LLMError, ask_json
from . import prompts

logger = logging.getLogger(__name__)

PROBABILITY_ORDER: dict[str, int] = {"high": 0, "mid": 1, "low": 2}


class PrepState(TypedDict):
    jd_text: str
    resume_text: str
    jd_parsed: dict[str, Any]
    topics: list[dict[str, Any]]
    alignments: list[dict[str, Any]]
    events: Annotated[list[dict[str, Any]], operator.add]
    error: str | None


def _ask_json(system: str, user: str, task: str) -> dict:
    try:
        return ask_json(system, user, task=task)
    except LLMError as e:
        raise RuntimeError(str(e)) from e


def parse_jd_node(state: PrepState) -> dict:
    parsed = _ask_json(prompts.JD_PARSE_SYSTEM, state["jd_text"], task="jd_parse")
    return {
        "jd_parsed": parsed,
        "events": [
            {"node": "parse_jd", "message": "正在解析 JD，提取技能要求与隐含信号…"},
            {"node": "parse_jd",
             "message": f"JD 解析完成：{parsed.get('position', '未知岗位')}，"
                        f"硬技能 {len(parsed.get('hard_skills', []))} 项"},
        ],
    }


def decompose_topics_node(state: PrepState) -> dict:
    user = f"JD 解析结果：\n{state['jd_parsed']}"
    result = _ask_json(prompts.TOPIC_DECOMPOSE_SYSTEM, user, task="topic_decompose")
    topics = result.get("topics", [])
    topics.sort(key=lambda t: PROBABILITY_ORDER.get(t.get("probability", "low"), 2))
    return {
        "topics": topics,
        "events": [
            {"node": "decompose_topics", "message": "正在把技能要求拆解为可练习的考点清单…"},
            {"node": "decompose_topics", "message": f"拆解出 {len(topics)} 个考点"},
        ],
    }


def align_resume_node(state: PrepState) -> dict:
    topic_list = "\n".join(f"- {t['topic']}" for t in state["topics"])
    user = f"考点清单：\n{topic_list}\n\n候选人简历：\n{state['resume_text'][:6000]}"
    result = _ask_json(prompts.RESUME_ALIGN_SYSTEM, user, task="resume_align")
    alignments = result.get("alignments", [])

    prob_by_topic = {t["topic"]: t.get("probability", "low") for t in state["topics"]}
    for a in alignments:
        a["probability"] = prob_by_topic.get(a["topic"], "low")
    alignments.sort(key=lambda a: (PROBABILITY_ORDER.get(a.get("probability"), 2),
                                   {"gap": 0, "partial": 1, "covered": 2}.get(a.get("status"), 3)))

    counts = {"covered": 0, "partial": 0, "gap": 0}
    for a in alignments:
        counts[a["status"]] = counts.get(a["status"], 0) + 1
    return {
        "alignments": alignments,
        "events": [
            {"node": "align_resume", "message": "正在对照简历，标记每个考点的掌握状态…"},
            {"node": "align_resume",
             "message": f"对齐完成：✅已覆盖 {counts['covered']} / "
                        f"⚠️需补强 {counts['partial']} / ❌盲区 {counts['gap']}"},
        ],
    }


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


def run_prep(jd_text: str, resume_text: str,
             on_events: Callable[[list[dict[str, Any]]], None] | None = None) \
        -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """执行整张图，返回 (最终结果, 完整事件流)。

    on_events：每完成一个节点就把该节点新增的进度事件回调出去（用于前端实时轮询）；
    不传时行为与一次性执行完全一致。
    """
    state: PrepState = {
        "jd_text": jd_text,
        "resume_text": resume_text,
        "jd_parsed": {},
        "topics": [],
        "alignments": [],
        "events": [],
        "error": None,
    }
    final: dict[str, Any] = dict(state)
    # stream(updates)：每个节点完成即产出 {node: {变更键}}，不需要 checkpointer
    for chunk in prep_graph.stream(state, stream_mode="updates"):
        for _node, updates in chunk.items():
            if not isinstance(updates, dict):
                continue
            for k, v in updates.items():
                if k == "events":
                    final["events"] = final.get("events", []) + v
                else:
                    final[k] = v
            if on_events and updates.get("events"):
                on_events(updates["events"])
    result = {
        "position": final["jd_parsed"].get("position", ""),
        "jd_parsed": final["jd_parsed"],
        "topics": final["topics"],
        "alignments": final["alignments"],
    }
    return result, final["events"]
