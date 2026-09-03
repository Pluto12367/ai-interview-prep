import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..agents import interview_graph
from ..db import Analysis, Interview, Question, get_session

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["interview"])


def _get_analysis(session: Session, analysis_id: int) -> Analysis:
    a = session.get(Analysis, analysis_id)
    if not a or not a.result:
        raise HTTPException(404, "分析不存在或未完成")
    return a


@router.post("/analyses/{analysis_id}/interviews")
def start_interview(analysis_id: int, body: dict, session: Session = Depends(get_session)):
    """针对某个考点发起一场模拟面试，返回第一个问题。"""
    a = _get_analysis(session, analysis_id)
    topic = (body.get("topic") or "").strip()
    if not topic:
        raise HTTPException(400, "缺少 topic")
    align = {x["topic"]: x for x in a.result.get("alignments", [])}
    if topic not in align:
        raise HTTPException(400, f"考点不在该分析中: {topic}")
    max_rounds = max(1, min(int(body.get("max_rounds", 3)), 10))

    questions = session.query(Question).filter_by(analysis_id=analysis_id, topic=topic).all()
    question_bank = [{"question": q.question, "reference_answer": q.reference_answer}
                     for q in questions]

    iv = Interview(analysis_id=analysis_id, topic=topic, max_rounds=max_rounds)
    session.add(iv)
    session.commit()

    ctx = {
        "topic": topic,
        "position": a.result.get("position", ""),
        "resume_context": a.resume.raw_text if a.resume else "",
        "suggestion": align[topic].get("suggestion", ""),
        "question_bank": question_bank,
        "max_rounds": max_rounds,
    }
    try:
        final = interview_graph.start_interview(iv.id, ctx)
    except Exception as e:  # noqa: BLE001
        iv.status, iv.error = "failed", str(e)
        session.commit()
        logger.exception("启动面试失败 iv=%s", iv.id)
        raise HTTPException(500, f"面试启动失败: {e}") from e

    return _snapshot_payload(session, iv, final, start=True)


@router.post("/interviews/{iv_id}/answer")
def answer(iv_id: int, body: dict, session: Session = Depends(get_session)):
    """提交候选人作答。answer 传 __FORCE_END__ 表示提前结束面试。"""
    iv = session.get(Interview, iv_id)
    if not iv:
        raise HTTPException(404, "面试不存在")
    if iv.status == "finished":
        raise HTTPException(400, "面试已结束")
    content = (body.get("answer") or "").strip()
    if not content:
        raise HTTPException(400, "answer 不能为空")
    if content == interview_graph.FORCE_END:
        content = interview_graph.FORCE_END
        iv.status = "finished"
        session.commit()
        try:
            snap = interview_graph.answer_interview(iv.id, content)
        except Exception as e:  # noqa: BLE001
            logger.exception("结束面试失败 iv=%s", iv.id)
            raise HTTPException(500, f"结束面试失败: {e}") from e
    else:
        try:
            snap = interview_graph.answer_interview(iv.id, content)
        except Exception as e:  # noqa: BLE001
            iv.status, iv.error = "failed", str(e)
            session.commit()
            logger.exception("作答失败 iv=%s", iv.id)
            raise HTTPException(500, f"作答失败: {e}") from e
    return _snapshot_payload(session, iv, snap)


def _snapshot_payload(session: Session, iv: Interview, state: dict, start: bool = False) -> dict:
    """从最新 state 生成返回结构，并把结束后的报告回写 Interview 表。"""
    finished = state.get("phase") == "done" or iv.status == "finished"
    # 强制结束且 LLM 尚未跑完评分时，报告为空
    report = state.get("report") or (iv.report if not finished else None)
    if finished and report:
        iv.status, iv.report = "finished", report
        session.commit()
    return {
        "interview_id": iv.id,
        "finished": finished,
        "phase": state.get("phase"),
        "question": None,
        "transcript": state.get("transcript") or [],
        "gradings": state.get("gradings") or [],
        "report": report,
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


@router.get("/analyses/{analysis_id}/interviews")
def list_interviews(analysis_id: int, session: Session = Depends(get_session)):
    items = (session.query(Interview).filter_by(analysis_id=analysis_id)
             .order_by(Interview.id.desc()).limit(50).all())
    return [{"id": iv.id, "topic": iv.topic, "status": iv.status,
             "max_rounds": iv.max_rounds,
             "overall": (iv.report or {}).get("overall_score") if iv.report else None,
             "created_at": iv.created_at.strftime("%m-%d %H:%M")} for iv in items]
