import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy.orm import Session

from ..agents import interview_graph
from ..db import Analysis, Interview, Question, get_session, local_time_str

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["interview"])

MAX_ANSWER_CHARS = 4000
TopicStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class StartInterviewBody(BaseModel):
    topic: TopicStr
    max_rounds: int = Field(default=3, ge=1, le=10)


class AnswerBody(BaseModel):
    answer: str = Field(default="", max_length=MAX_ANSWER_CHARS)  # force_end=True 时允许为空
    force_end: bool = False  # 显式结束标志，替代容易被用户输入误触的字符串哨兵


def _get_analysis(session: Session, analysis_id: int) -> Analysis:
    a = session.get(Analysis, analysis_id)
    if not a or not a.result:
        raise HTTPException(404, "分析不存在或未完成")
    return a


@router.post("/analyses/{analysis_id}/interviews")
def start_interview(analysis_id: int, body: StartInterviewBody, session: Session = Depends(get_session)):
    """针对某个考点发起一场模拟面试，返回第一个问题。"""
    a = _get_analysis(session, analysis_id)
    topic = body.topic
    align = {x["topic"]: x for x in a.result.get("alignments", [])}
    if topic not in align:
        raise HTTPException(400, f"考点不在该分析中: {topic}")

    questions = session.query(Question).filter_by(analysis_id=analysis_id, topic=topic).all()
    question_bank = [{"question": q.question, "reference_answer": q.reference_answer}
                     for q in questions]

    iv = Interview(analysis_id=analysis_id, topic=topic, max_rounds=body.max_rounds)
    session.add(iv)
    session.commit()

    ctx = {
        "topic": topic,
        "position": a.result.get("position", ""),
        "resume_context": a.resume.raw_text if a.resume else "",
        "suggestion": align[topic].get("suggestion", ""),
        "question_bank": question_bank,
        "max_rounds": body.max_rounds,
    }
    try:
        final = interview_graph.start_interview(iv.id, ctx)
    except Exception:  # noqa: BLE001 细节只写日志，对外返回通用错误
        iv.status, iv.error = "failed", "面试启动失败"
        session.commit()
        logger.exception("启动面试失败 iv=%s", iv.id)
        raise HTTPException(500, "面试启动失败，请稍后重试") from None

    return _snapshot_payload(session, iv, final)


@router.post("/interviews/{iv_id}/answer")
def answer(iv_id: int, body: AnswerBody, session: Session = Depends(get_session)):
    """提交候选人作答；force_end=True 表示提前结束并评分。"""
    iv = session.get(Interview, iv_id)
    if not iv:
        raise HTTPException(404, "面试不存在")
    if iv.status == "finished":
        raise HTTPException(400, "面试已结束")
    if iv.status == "failed":
        raise HTTPException(400, "面试已失败，请重新发起")
    content = body.answer.strip()
    if not content and not body.force_end:
        raise HTTPException(400, "answer 不能为空")

    # 成功推进到评分后才置 finished；失败保持 active，会话可继续作答
    try:
        snap = interview_graph.answer_interview(iv.id, content, force_end=body.force_end)
    except Exception:  # noqa: BLE001 细节只写日志，对外返回通用错误
        logger.exception("作答失败 iv=%s", iv.id)
        raise HTTPException(502, "作答失败，请稍后重试") from None
    return _snapshot_payload(session, iv, snap)


def _snapshot_payload(session: Session, iv: Interview, state: dict) -> dict:
    """从最新 state 生成返回结构，并把结束后的报告回写 Interview 表。"""
    report = state.get("report")
    finished = state.get("phase") == "done"
    if finished:
        iv.status = "finished"
        if report:
            iv.report = report
        session.commit()
    return {
        "interview_id": iv.id,
        "finished": finished or iv.status == "finished",
        "phase": state.get("phase"),
        "transcript": state.get("transcript") or [],
        "gradings": state.get("gradings") or [],
        "report": report or iv.report,
    }


@router.get("/interviews/{iv_id}")
def get_interview(iv_id: int, session: Session = Depends(get_session)):
    iv = session.get(Interview, iv_id)
    if not iv:
        raise HTTPException(404, "面试不存在")
    try:
        state = interview_graph.interview_snapshot(iv.id)
    except Exception:  # noqa: BLE001 图状态缺失时退化为仅元信息
        state = {"transcript": [], "gradings": [], "report": iv.report, "phase": "unknown"}
    return _snapshot_payload(session, iv, state)


@router.delete("/interviews/{iv_id}")
def delete_interview(iv_id: int, session: Session = Depends(get_session)):
    """删除面试：DB 元信息与 checkpointer 里的会话状态一并清理，防 graph.db 无限增长。"""
    iv = session.get(Interview, iv_id)
    if not iv:
        raise HTTPException(404, "面试不存在")
    session.delete(iv)
    session.commit()
    try:
        interview_graph.delete_interview_thread(iv_id)
    except Exception:  # noqa: BLE001 图状态缺失/清理失败不阻塞删除
        logger.warning("清理面试 %s 的图状态失败（忽略）", iv_id)
    return {"deleted": iv_id}


@router.get("/analyses/{analysis_id}/interviews")
def list_interviews(analysis_id: int, session: Session = Depends(get_session)):
    _get_analysis(session, analysis_id)
    items = (session.query(Interview).filter_by(analysis_id=analysis_id)
             .order_by(Interview.id.desc()).limit(50).all())
    return [{"id": iv.id, "topic": iv.topic, "status": iv.status,
             "max_rounds": iv.max_rounds,
             "overall": iv.report.get("overall_score") if isinstance(iv.report, dict) else None,
             "created_at": local_time_str(iv.created_at)} for iv in items]
