"""模拟面试官：LangGraph 带循环的交互式状态机。

核心模式（Agent 岗经典面试点）：
- StateGraph + 条件边实现「提问 → 候选人作答 → 即时评估 → 追问或收尾」的循环；
- 用 interrupt() 实现 human-in-the-loop：每次向候选人抛出问题后暂停执行、
  把状态存进 checkpointer（SqliteSaver，按 thread_id=interview_id 持久化），
  下一次候选人作答通过 Command(resume=...) 从断点继续；
- 评分拆成独立子图（score），嵌入父图作为节点，体现职责拆分。

对外只暴露 start_interview / answer_interview / interview_snapshot 三个纯函数，
路由层不关心图内部结构。
"""

import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from ..config import get_settings
from ..kb.store import get_kb
from ..llm import LLMError, ask_json
from . import prompts

logger = logging.getLogger(__name__)


def _append_transcript(left: list[dict], right: list[dict]) -> list[dict]:
    return (left or []) + (right or [])

# 提前结束哨兵：dict 类型（用户答案永远是字符串，不可能与之相等），
# 且可被 checkpointer 的 msgpack 序列化（不能用普通 object）
FORCE_END = {"__iv_force_end__": True}


def is_force_end(v) -> bool:
    return isinstance(v, dict) and v.get("__iv_force_end__") is True
CONTEXT_WINDOW = 6  # 喂给 LLM 的最近对话条数


class InterviewState(TypedDict):
    topic: str
    position: str
    resume_context: str
    suggestion: str
    question_bank: list[dict]  # [{question, reference_answer}]
    max_rounds: int
    transcript: list[dict]  # [{role: interviewer|user, content}]
    gradings: list[dict]  # [{question, answer, grade, feedback}]
    last_answer: str
    decision: str  # continue / finish
    phase: str  # awaiting / judging / done
    report: dict | None


class ScoreState(TypedDict):
    topic: str
    transcript: list[dict]
    gradings: list[dict]
    report: dict | None


def _chat_json(system: str, user: str, task: str) -> dict:
    try:
        return ask_json(system, user, task=task)
    except LLMError as e:
        raise RuntimeError(str(e)) from e


def _safe_kb_query(text: str) -> list[dict]:
    """查询知识库；维度不匹配（fake/真实 embedding 混用等）时静默返回空。"""
    try:
        return get_kb().query(text)
    except Exception as e:  # noqa: BLE001 知识检索失败不应让面试中断
        logger.warning("面试知识检索失败，忽略: %s", e)
        return []


def _recent(transcript: list[dict], n: int = CONTEXT_WINDOW) -> list[dict]:
    return transcript[-n:]


def _n_asked(state: InterviewState) -> int:
    return sum(1 for m in state.get("transcript", []) if m["role"] == "interviewer")


def _rounds_left(state: InterviewState) -> int:
    """还能再问几轮（问过的 interviewer 问题数 = 已进行轮数）。"""
    return int(state.get("max_rounds", 3)) - _n_asked(state)


def _route_after_judge(state: InterviewState) -> str:
    """judge 之后：judge 判 finish（含显式结束哨兵）、或已无追问轮次 => 收尾评分；
    否则继续追问（回 ask）。resume 后 pause→judge→这里，每轮只经过一次。"""
    if state.get("decision") == "finish" or _rounds_left(state) <= 0:
        return "score"
    return "ask"


def _last_user(transcript: list[dict]) -> str:
    for m in reversed(transcript):
        if m["role"] == "user":
            return m["content"]
    return ""


# ---------- 节点 ----------

def ask_node(state: InterviewState) -> dict:
    """生成下一个面试问题（开场或追问），追加进 transcript 后交由 pause 中断等待候选人。"""
    topic = state["topic"]
    context = [
        f"岗位：{state.get('position', '')}",
        f"聚焦考点：{topic}",
    ]
    if state.get("suggestion"):
        context.append(f"备考提示（可作追问方向）：{state['suggestion']}")
    bank = state.get("question_bank") or []
    if bank:
        context.append("题目池（开场可从中选一，不要照读原文）：\n" +
                       "\n".join(f"- {b['question']}" for b in bank))
    hits = _safe_kb_query(topic)
    if hits:
        context.append("考察要点背景（内部资料）：\n" +
                       "\n".join(f"- {h['text'][:300]}" for h in hits[:2]))
    if state.get("resume_context"):
        context.append(f"候选人简历（节选）：\n{state['resume_context'][:1800]}")
    transcript = state.get("transcript") or []
    if transcript:
        context.append("对话记录(JSON)：\n" +
                       json.dumps(_recent(transcript), ensure_ascii=False))
    result = _chat_json(prompts.INTERVIEW_ASK_SYSTEM.format(topic=topic),
                        "\n\n".join(context), task="interviewer_ask")
    question = (result.get("question") or "").strip() or f"请谈谈你对 {topic} 的理解。"
    new_transcript = list(transcript) + [{"role": "interviewer", "content": question}]
    # question 不作为独立 state 键返回：InterviewState 没有该 channel，返回了也会被
    # LangGraph 静默丢弃；最新问题始终取 transcript 最后一条 interviewer 消息
    return {"transcript": new_transcript, "phase": "awaiting"}


def pause_node(state: InterviewState) -> dict:
    """人工介入点：抛出问题后在此挂起，直到候选人作答（Command(resume=...))。
    resume 返回候选人的回答（或 FORCE_END 哨兵），追加到 transcript 后交给 judge。
    哨兵路径不返回 transcript 键，避免空列表覆盖掉已有对话。"""
    answer = interrupt(value=None)
    if is_force_end(answer):
        return {"last_answer": answer, "phase": "judging"}
    answer = (answer or "").strip()
    transcript = list(state.get("transcript") or [])
    if answer:
        transcript.append({"role": "user", "content": answer[:2000]})
    return {"last_answer": answer, "transcript": transcript, "phase": "judging"}


def judge_node(state: InterviewState) -> dict:
    """即时评估上一条回答：打分 + 点评 + 决定继续追问还是收尾。"""
    answer = state.get("last_answer", "")
    if not answer or is_force_end(answer):
        return {"decision": "finish"}
    topic = state["topic"]
    transcript = state.get("transcript") or []
    interviewer_msgs = [m["content"] for m in transcript if m["role"] == "interviewer"]
    question = interviewer_msgs[-1] if interviewer_msgs else topic
    bank = state.get("question_bank") or []
    reference = "\n".join(b.get("reference_answer", "") for b in bank) or "（无）"
    user = (
        f"考点：{topic}\n问题：{question}\n候选人回答：{answer}\n\n"
        f"可参考要点：\n{reference}"
    )
    result = _chat_json(prompts.INTERVIEW_JUDGE_SYSTEM, user, task="interviewer_judge")
    try:
        grade = max(1, min(10, int(result.get("grade", 6))))
    except (TypeError, ValueError):
        grade = 6
    gradings = list(state.get("gradings") or []) + [{
        "question": question, "answer": answer[:400],
        "grade": grade, "feedback": result.get("feedback", ""),
    }]
    decision = "finish" if result.get("decision") == "finish" else "continue"
    return {"gradings": gradings, "decision": decision, "phase": "judging"}


def score_node(state: ScoreState) -> dict:
    """收尾：基于全量对话与逐轮评分生成最终报告（独立子图，可单独替换/复用）。"""
    user = json.dumps({
        "topic": state["topic"],
        "transcript": state.get("transcript") or [],
        "gradings": state.get("gradings") or [],
    }, ensure_ascii=False)
    report = _chat_json(prompts.INTERVIEW_SCORE_SYSTEM, user, task="interview_score")
    return {"report": report or {}, "phase": "done"}


# ---------- 图 ----------

def build_interview_graph(checkpointer=None):
    # 评分逻辑独立成 score_node 函数：父图直接调用它执行，输出显式写回 report/phase。
    # （不做「编译子图再嵌节点」——嵌套子图的输出合并到父图 channel 会出问题）
    builder = StateGraph(InterviewState)
    builder.add_node("ask", ask_node)
    builder.add_node("pause", pause_node)
    builder.add_node("judge", judge_node)
    builder.add_node("score", score_node)
    builder.add_edge(START, "ask")
    builder.add_edge("ask", "pause")
    builder.add_edge("pause", "judge")
    builder.add_conditional_edges("judge", _route_after_judge,
                                  {"ask": "ask", "score": "score"})
    builder.add_edge("score", END)
    return builder.compile(checkpointer=checkpointer)


_saver = None
_graph = None
# SqliteSaver 底层是单条 sqlite 连接，官方要求调用方自行同步；
# 用一把全局锁串行化所有图操作，同时天然消解「同一面试并发作答」的竞争。
_graph_lock = threading.RLock()


def get_graph():
    global _saver, _graph
    if _graph is None:
        db_path = Path(get_settings().chroma_dir).parent / "graph.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        # 限制 WAL 高水位，防止长连接下 -wal 文件无限膨胀（实测曾涨到主库 400 倍）
        conn.execute("PRAGMA journal_size_limit=8388608")  # 8MB
        _saver = SqliteSaver(conn)
        _graph = build_interview_graph(checkpointer=_saver)
    return _graph


def _wal_checkpoint():
    """主动截断 WAL（面试收尾后调用；此时锁内无并发读写，TRUNCATE 可安全完成）。"""
    if _saver is not None:
        try:
            _saver.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error as e:  # checkpoint 失败不影响业务
            logger.warning("WAL checkpoint 失败（忽略）: %s", e)


def _thread_config(iv_id: int) -> dict:
    return {"configurable": {"thread_id": f"iv{iv_id}"}}


def _values(result: Any) -> dict:
    # langgraph 的 result 同时具备 values 属性与 __getitem__，兼容两者
    if isinstance(result, dict):
        return result
    if hasattr(result, "values"):
        v = result.values
        if callable(v):
            return v()
        return v
    return dict(result)


def start_interview(iv_id: int, ctx: dict) -> dict:
    """创建会话并问出第一个问题。返回 ({phase, transcript, question}, 是否已结束)。"""
    state: InterviewState = {
        "topic": ctx["topic"],
        "position": ctx.get("position", ""),
        "resume_context": ctx.get("resume_context", ""),
        "suggestion": ctx.get("suggestion", ""),
        "question_bank": ctx.get("question_bank") or [],
        "max_rounds": int(ctx.get("max_rounds", 3)),
        "transcript": [],
        "gradings": [],
        "last_answer": "",
        "decision": "continue",
        "phase": "awaiting",
        "report": None,
    }
    with _graph_lock:
        result = _values(get_graph().invoke(state, _thread_config(iv_id)))
    return result


def answer_interview(iv_id: int, content: str, force_end: bool = False) -> dict:
    """提交候选人作答，推进状态机到下一个问题或结束评分。force_end=True 提前收尾。

    恢复语义：上一次调用若在 judge/ask/score 节点中途失败（如 LLM 全通道挂掉），
    interrupt 已被消费、作答已进 transcript，但图停在未完成节点。此时再次作答
    不再重发 Command(resume=...)（无 pending interrupt 会报错），而是 invoke(None)
    从断点续跑失败节点——已提交的回答不丢，会话可继续。
    """
    cfg = _thread_config(iv_id)
    with _graph_lock:
        graph = get_graph()
        snap = graph.get_state(cfg)
        if not snap or not getattr(snap, "values", None):
            raise KeyError(f"会话不存在: {iv_id}")
        waiting_interrupt = bool(snap.tasks) and any(
            getattr(t, "interrupts", ()) for t in snap.tasks)
        if waiting_interrupt:
            resume_val = FORCE_END if force_end else content
            result = _values(graph.invoke(Command(resume=resume_val), cfg))
        elif snap.next:
            # 断点续跑：上次失败遗留的未完成节点，直接从 checkpoint 继续
            result = _values(graph.invoke(None, cfg))
        else:
            # 图已跑到 END（如上一次调用实际完成但响应丢失），返回现有状态
            result = snap.values
        if result.get("phase") == "done":
            _wal_checkpoint()
    return result


def interview_snapshot(iv_id: int) -> dict:
    """从 checkpointer 读当前会话快照（对话全文/逐轮评分/报告）。"""
    with _graph_lock:
        snap = get_graph().get_state(_thread_config(iv_id))
    if not snap or not getattr(snap, "values", None):
        raise KeyError(f"会话不存在: {iv_id}")
    return snap.values


def delete_interview_thread(iv_id: int) -> None:
    """删除会话在 checkpointer 里的全部状态（面试删除时同步清理，防 graph.db 无限增长）。"""
    with _graph_lock:
        get_graph()  # 确保 saver 已初始化
        _saver.delete_thread(_thread_config(iv_id)["configurable"]["thread_id"])
        _wal_checkpoint()
