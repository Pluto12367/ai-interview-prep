import logging
from datetime import date, timedelta

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..agents.question_graph import generate_for_topic
from ..db import Analysis, Question, StudyTask, get_session

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["study"])

STATUS_TEXT = {"covered": "✅ 已覆盖", "partial": "⚠️ 需补强", "gap": "❌ 盲区"}


class GenQuestionsBody(BaseModel):
    topic: str = Field(min_length=1)
    count: int = Field(default=2, ge=1, le=5)


class CreatePlanBody(BaseModel):
    analysis_id: int
    days: int = Field(default=14, ge=1, le=60)


@router.post("/analyses/{analysis_id}/questions")
def gen_questions(analysis_id: int, body: GenQuestionsBody, session: Session = Depends(get_session)):
    """对单个考点出题（前端逐考点调用，串行出进度）。默认针对盲区/需补强考点。"""
    analysis = session.get(Analysis, analysis_id)
    if not analysis or not analysis.result:
        raise HTTPException(404, "分析不存在或未完成")
    topic = body.topic.strip()
    alignments = analysis.result.get("alignments", [])
    if topic and topic not in {a["topic"] for a in alignments}:
        raise HTTPException(400, f"考点不在分析结果中: {topic}")

    try:
        out = generate_for_topic(topic, body.count)
    except Exception as e:
        logger.exception("考点出题失败 analysis=%s topic=%s", analysis_id, topic)
        raise HTTPException(502, f"出题失败，请稍后重试：{e}") from e

    created = []
    for q in out["questions"]:
        obj = Question(analysis_id=analysis_id, topic=topic, question=q["question"],
                       reference_answer=q["reference_answer"],
                       source="rag" if out["used_rag"] else "llm",
                       rag_refs=out["rag_refs"] or None)
        session.add(obj)
        created.append(obj)
    session.commit()
    return {"topic": topic, "used_rag": out["used_rag"], "rag_refs": out["rag_refs"],
            "questions": [{"id": q.id, "question": q.question,
                           "source": q.source, "rag_refs": q.rag_refs} for q in created]}


@router.get("/analyses/{analysis_id}/questions")
def list_questions(analysis_id: int, session: Session = Depends(get_session)):
    questions = (session.query(Question).filter_by(analysis_id=analysis_id)
                 .order_by(Question.id).all())
    return [{"id": q.id, "topic": q.topic, "question": q.question,
             "reference_answer": q.reference_answer, "source": q.source,
             "rag_refs": q.rag_refs} for q in questions]


@router.post("/plan")
def create_plan(body: CreatePlanBody, session: Session = Depends(get_session)):
    """按盲区优先、高频优先排序题目，均分到 days 天，生成每日打卡任务。"""
    analysis = session.get(Analysis, body.analysis_id)
    if not analysis or not analysis.result:
        raise HTTPException(404, "分析不存在或未完成")

    session.query(StudyTask).filter_by(analysis_id=body.analysis_id).delete()

    alignments = {a["topic"]: a for a in analysis.result.get("alignments", [])}
    questions = (session.query(Question).filter_by(analysis_id=body.analysis_id)
                 .order_by(Question.id).all())

    def _priority(q: Question):
        a = alignments.get(q.topic, {})
        status_rank = {"gap": 0, "partial": 1, "covered": 2}.get(a.get("status"), 3)
        prob_rank = {"high": 0, "mid": 1, "low": 2}.get(a.get("probability"), 2)
        return (status_rank, prob_rank, q.id)

    ordered = sorted(questions, key=_priority)
    if not ordered:
        raise HTTPException(400, "该分析还没有题目，请先生成题目")
    per_day = -(-len(ordered) // body.days)  # ceil
    today = date.today()
    tasks = []
    for i, q in enumerate(ordered):
        day_index = i // per_day
        t = StudyTask(analysis_id=body.analysis_id, question_id=q.id, topic=q.topic,
                      day_index=day_index,
                      scheduled_date=(today + timedelta(days=day_index)).isoformat())
        session.add(t)
        tasks.append(t)
    session.commit()
    return {"created": len(tasks), "days": day_index + 1 if tasks else 0}


@router.get("/analyses/{analysis_id}/plan")
def get_plan(analysis_id: int, session: Session = Depends(get_session)):
    tasks = (session.query(StudyTask).filter_by(analysis_id=analysis_id)
             .order_by(StudyTask.day_index, StudyTask.id).all())
    qids = {t.question_id for t in tasks}
    questions = {q.id: q for q in session.query(Question).filter(Question.id.in_(qids))}
    grouped: dict[int, list] = {}
    for t in tasks:
        q = questions.get(t.question_id)
        grouped.setdefault(t.day_index, []).append(
            {"task_id": t.id, "done": t.done, "date": t.scheduled_date,
             "topic": t.topic, "question": q.question if q else "",
             "reference_answer": q.reference_answer if q else ""})
    return [{"day": d, "date": grouped[d][0]["date"], "tasks": grouped[d]}
            for d in sorted(grouped)]


@router.post("/tasks/{task_id}/toggle")
def toggle_task(task_id: int, session: Session = Depends(get_session)):
    task = session.get(StudyTask, task_id)
    if not task:
        raise HTTPException(404, "任务不存在")
    task.done = not task.done
    session.commit()
    return {"id": task.id, "done": task.done}


@router.get("/analyses/{analysis_id}/export")
def export_markdown(analysis_id: int, session: Session = Depends(get_session)):
    """导出 Markdown 复习册：考点清单 + 全部题目与参考答案。"""
    analysis = session.get(Analysis, analysis_id)
    if not analysis or not analysis.result:
        raise HTTPException(404, "分析不存在或未完成")
    questions = session.query(Question).filter_by(analysis_id=analysis_id).all()
    by_topic: dict[str, list[Question]] = {}
    for q in questions:
        by_topic.setdefault(q.topic, []).append(q)

    lines = [f"# 复习册 · {analysis.result.get('position', '')}",
             f"> 生成时间：{date.today().isoformat()} · AI 面试小助手", ""]
    lines.append("## 考点清单\n")
    for a in analysis.result.get("alignments", []):
        prob = {"high": "高频", "mid": "中频", "low": "低频"}.get(a.get("probability"), "")
        lines.append(f"- **{a['topic']}** {STATUS_TEXT.get(a['status'], a['status'])} [{prob}]"
                     f" —— {a.get('evidence', '')}")
    lines.append("\n## 练习题\n")
    for a in analysis.result.get("alignments", []):
        topic = a["topic"]
        if topic not in by_topic:
            continue
        lines.append(f"### {topic}\n")
        for i, q in enumerate(by_topic[topic], 1):
            tag = "RAG" if q.source == "rag" else "AI生成"
            lines.append(f"**Q{i}（{tag}）** {q.question}\n")
            lines.append(f"> 参考答案：{q.reference_answer}\n")
    md = "\n".join(lines)
    return Response(content=md, media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition":
                             f"attachment; filename=review_{analysis_id}.md"})


@router.get("/kb/status")
def kb_status():
    from ..kb.store import get_kb

    return {"chunks": get_kb().count()}
