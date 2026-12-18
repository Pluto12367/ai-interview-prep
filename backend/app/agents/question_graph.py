"""出题子图：检索知识库 -> 命中则基于片段出题，未命中则自由生成 -> 生成题回沉知识库。

按考点逐个执行（前端逐考点调用，天然有进度感），不用一次性大任务。
"""

import logging
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from ..config import get_settings
from ..kb.ingest import sink_qa_many
from ..kb.store import get_kb
from ..llm import ask_json
from . import prompts

logger = logging.getLogger(__name__)


class QuestionState(TypedDict):
    topic: str
    count: int
    hits: list[dict[str, Any]]
    used_rag: bool
    rag_refs: list[dict[str, Any]]
    rag_error: str
    questions: list[dict[str, Any]]


def retrieve_node(state: QuestionState) -> dict:
    rag_error = ""
    try:
        hits = get_kb().query(state["topic"], k=get_settings().rag_top_k)
    except Exception as e:  # noqa: BLE001 embedding 不可用时降级为自由生成，但要把原因带回接口
        logger.warning("知识库检索失败，降级为自由生成: %s", e)
        hits = []
        rag_error = "知识库暂不可用，本题为 AI 自由生成"
    threshold = get_settings().rag_hit_threshold
    good = [h for h in hits if h["score"] >= threshold]
    used_rag = len(good) > 0
    return {
        "hits": good,
        "used_rag": used_rag,
        "rag_refs": [{"title": h["metadata"].get("title", ""), "score": round(h["score"], 3),
                      "source": h["metadata"].get("source", "")} for h in good] if used_rag else [],
        "rag_error": rag_error,
    }


def generate_node(state: QuestionState) -> dict:
    if state["used_rag"]:
        ctx = "\n\n".join(f"【片段{i + 1}】{h['text']}" for i, h in enumerate(state["hits"]))
        user = f"考点：{state['topic']}\n需要出题数量：{state['count']}\n\n知识库片段：\n{ctx}"
    else:
        user = f"考点：{state['topic']}\n需要出题数量：{state['count']}\n\n（无知识库片段，基于专业知识出题）"
    result = ask_json(prompts.QUESTION_GEN_SYSTEM, user, task="question_gen")
    questions = result.get("questions", [])[: state["count"]]
    return {"questions": questions}


def sink_node(state: QuestionState) -> dict:
    # 未命中知识库而自由生成的题目批量回沉，知识库越用越全；回沉失败不影响出题
    if not state["used_rag"] and state["questions"]:
        try:
            sink_qa_many(state["topic"], state["questions"])
        except Exception as e:  # noqa: BLE001
            logger.warning("题目回沉知识库失败（忽略）: %s", e)
    return {}


def build_question_graph():
    g = StateGraph(QuestionState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_node("sink", sink_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "sink")
    g.add_edge("sink", END)
    return g.compile()


question_graph = build_question_graph()


def generate_for_topic(topic: str, count: int = 2) -> dict:
    """对单个考点出题，返回 {"used_rag", "rag_refs", "questions", "rag_warning"}"""
    final = question_graph.invoke({"topic": topic, "count": count,
                                   "hits": [], "used_rag": False,
                                   "rag_refs": [], "rag_error": "", "questions": []})
    return {"used_rag": final["used_rag"], "rag_refs": final["rag_refs"],
            "questions": final["questions"],
            "rag_warning": final.get("rag_error") or None}
