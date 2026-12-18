import logging
from datetime import date, timedelta
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy.orm import Session

from ..agents.question_graph import generate_for_topic
from ..constants import PROBABILITY_TEXT, STATUS_TEXT
from ..db import Analysis, Question, StudyTask, get_session
from ..services.validation import parse_iso_date

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["study"])

# 错题间隔复习：首次自评「不会」排 1/3/7 天梯度，「模糊」排 2 天；
# 复习任务上再次自评只排下一个间隔，防止无限级联
REPEAT_OFFSETS_FIRST = {"fuzzy": (2,), "unknown": (1, 3, 7)}
REPEAT_OFFSETS_NEXT = {"fuzzy": (2,), "unknown": (3,)}


TopicStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _require_analysis(session: Session, analysis_id: int) -> Analysis:
    """列表/计划类接口统一语义：分析不存在或未完成一律 404，而非返回空列表。"""
    analysis = session.get(Analysis, analysis_id)
    if not analysis or not analysis.result:
        raise HTTPException(404, "分析不存在或未完成")
    return analysis


class GenQuestionsBody(BaseModel):
    topic: TopicStr
    count: int = Field(default=2, ge=1, le=5)


class CreatePlanBody(BaseModel):
    analysis_id: int
    days: int = Field(default=14, ge=1, le=60)
    interview_date: str = Field(default="", max_length=10)  # 可选 YYYY-MM-DD；传入则更新到分析并驱动计划倒排


class MasteryBody(BaseModel):
    mastery: Literal["known", "fuzzy", "unknown"]


@router.post("/analyses/{analysis_id}/questions")
def gen_questions(analysis_id: int, body: GenQuestionsBody, session: Session = Depends(get_session)):
    """对单个考点出题（前端逐考点调用，串行出进度）。默认针对盲区/需补强考点。"""
    analysis = session.get(Analysis, analysis_id)
    if not analysis or not analysis.result:
        raise HTTPException(404, "分析不存在或未完成")
    topic = body.topic
    alignments = analysis.result.get("alignments", [])
    if topic not in {a["topic"] for a in alignments}:
        raise HTTPException(400, f"考点不在分析结果中: {topic}")

    try:
        out = generate_for_topic(topic, body.count)
    except Exception:  # noqa: BLE001 细节只写日志，对外返回通用错误
        logger.exception("考点出题失败 analysis=%s topic=%s", analysis_id, topic)
        raise HTTPException(502, "出题失败，请稍后重试") from None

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
            "warning": out.get("rag_warning"),
            "questions": [{"id": q.id, "question": q.question,
                           "source": q.source, "rag_refs": q.rag_refs} for q in created]}


@router.get("/analyses/{analysis_id}/questions")
def list_questions(analysis_id: int, session: Session = Depends(get_session)):
    _require_analysis(session, analysis_id)
    questions = (session.query(Question).filter_by(analysis_id=analysis_id)
                 .order_by(Question.id).all())
    return [{"id": q.id, "topic": q.topic, "question": q.question,
             "reference_answer": q.reference_answer, "source": q.source,
             "rag_refs": q.rag_refs} for q in questions]


def _schedule_repeats(session: Session, task: StudyTask, offsets) -> list[str]:
    """为自评非「会」的任务安排间隔复习（幂等：同题目同日期已存在则跳过）。

    autoflush=False 时同事务内刚 add 的任务对查询不可见，先 flush 再查，
    并记录本次已安排的日期，保证同一会话内重复调用也不会重复插入。
    """
    session.flush()
    base = date.fromisoformat(task.scheduled_date)
    created_dates = []
    scheduled_in_call: set[str] = set()
    for off in offsets:
        sched = (base + timedelta(days=off)).isoformat()
        if sched in scheduled_in_call:
            continue
        exists = session.query(StudyTask.id).filter_by(
            analysis_id=task.analysis_id, question_id=task.question_id,
            scheduled_date=sched).first()
        if exists:
            continue
        scheduled_in_call.add(sched)
        session.add(StudyTask(
            analysis_id=task.analysis_id, question_id=task.question_id,
            topic=task.topic, day_index=task.day_index + off,
            scheduled_date=sched, done=False, mastery=None))
        created_dates.append(sched)
    return created_dates


@router.post("/plan")
def create_plan(body: CreatePlanBody, session: Session = Depends(get_session)):
    """按盲区优先、高频优先排序题目，均分到 days 天，生成每日打卡任务。

    - interview_date 已设置且早于 days 天后：计划自动压缩到面试日前一天（倒排），
      优先级排序保证被压缩掉的低优先题目排在面试日之后；
    - 重建时保留每题的 done/mastery（按最近一次自评），错题的复习任务随之重排。
    """
    analysis = session.get(Analysis, body.analysis_id)
    if not analysis or not analysis.result:
        raise HTTPException(404, "分析不存在或未完成")

    interview_date = None
    if body.interview_date:
        if parse_iso_date(body.interview_date) is None:
            raise HTTPException(422, "interview_date 格式应为 YYYY-MM-DD")
        interview_date = body.interview_date
        analysis.interview_date = interview_date  # 允许后补/修改，随计划一起落库

    # 重排前记录已打卡与最近一次自评：计划结构变化不应清零练习进度
    prev_tasks = (session.query(StudyTask)
                  .filter_by(analysis_id=body.analysis_id)
                  .order_by(StudyTask.scheduled_date, StudyTask.id).all())
    done_qids = {t.question_id for t in prev_tasks if t.done}
    mastery_by_qid: dict[int, str] = {}
    eval_count_by_qid: dict[int, int] = {}
    for t in prev_tasks:  # 已按时间升序，后写覆盖 => 每题取最近一次自评
        if t.mastery:
            mastery_by_qid[t.question_id] = t.mastery
            eval_count_by_qid[t.question_id] = eval_count_by_qid.get(t.question_id, 0) + 1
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

    days = body.days
    compressed = False
    iv_date = parse_iso_date(analysis.interview_date) if analysis.interview_date else None
    today = date.today()
    if iv_date is not None and iv_date >= today:
        days_before = (iv_date - today).days + 1  # 面试当天也算可练
        if days_before < days:
            days, compressed = days_before, True

    per_day = -(-len(ordered) // days)  # ceil
    tasks = []
    base_by_qid: dict[int, StudyTask] = {}
    day_index = 0
    for i, q in enumerate(ordered):
        day_index = i // per_day
        t = StudyTask(analysis_id=body.analysis_id, question_id=q.id, topic=q.topic,
                      day_index=day_index,
                      scheduled_date=(today + timedelta(days=day_index)).isoformat(),
                      done=q.id in done_qids,
                      mastery=mastery_by_qid.get(q.id))
        session.add(t)
        tasks.append(t)
        base_by_qid[q.id] = t

    # 错题复习重排：保留的自评为 模糊/不会 的题，从新排期日起重新安排复习。
    # 已经历过至少一次复习自评（mastery 记录 >= 2 次）的题只排下一个间隔，
    # 不重新铺满首次 1/3/7 梯度，避免重排把已推进的复习进度打回起点。
    repeats = 0
    for q in ordered:
        m = mastery_by_qid.get(q.id)
        if m in REPEAT_OFFSETS_FIRST:
            offsets = (REPEAT_OFFSETS_NEXT if eval_count_by_qid.get(q.id, 0) >= 2
                       else REPEAT_OFFSETS_FIRST)[m]
            repeats += len(_schedule_repeats(session, base_by_qid[q.id], offsets))
    session.commit()
    return {"created": len(tasks), "days": day_index + 1 if tasks else 0,
            "done_preserved": sum(1 for t in tasks if t.done),
            "review_tasks": repeats, "compressed": compressed,
            "interview_date": analysis.interview_date}


@router.get("/analyses/{analysis_id}/plan")
def get_plan(analysis_id: int, session: Session = Depends(get_session)):
    """按 scheduled_date 分组返回计划（复习任务日期独立于主排期，不能再按 day_index 分组）。
    is_repeat 标记间隔复习产生的重复任务；mastery 为该次练习的自评结果。"""
    _require_analysis(session, analysis_id)
    tasks = (session.query(StudyTask).filter_by(analysis_id=analysis_id)
             .order_by(StudyTask.scheduled_date, StudyTask.id).all())
    qids = {t.question_id for t in tasks}
    questions = {q.id: q for q in session.query(Question).filter(Question.id.in_(qids))}

    # 首任务集合 = 每题（日期最小, id 最小）的任务；其余为间隔复习产生的重复任务
    by_q: dict[int, list[StudyTask]] = {}
    for t in tasks:  # 已按日期升序
        by_q.setdefault(t.question_id, []).append(t)
    first_ids: set[int] = set()
    for _, ts in by_q.items():
        first_ids.add(ts[0].id)

    grouped: dict[str, list] = {}
    for t in tasks:
        q = questions.get(t.question_id)
        grouped.setdefault(t.scheduled_date, []).append({
            "task_id": t.id, "done": t.done, "date": t.scheduled_date,
            "topic": t.topic, "question": q.question if q else "",
            "reference_answer": q.reference_answer if q else "",
            "mastery": t.mastery, "is_repeat": t.id not in first_ids})
    return [{"day": i, "date": d, "tasks": grouped[d]}
            for i, d in enumerate(sorted(grouped))]


@router.post("/tasks/{task_id}/toggle")
def toggle_task(task_id: int, session: Session = Depends(get_session)):
    task = session.get(StudyTask, task_id)
    if not task:
        raise HTTPException(404, "任务不存在")
    task.done = not task.done
    session.commit()
    return {"id": task.id, "done": task.done}


@router.post("/tasks/{task_id}/mastery")
def set_mastery(task_id: int, body: MasteryBody, session: Session = Depends(get_session)):
    """练习自评：known/fuzzy/unknown。非「会」自动安排间隔复习任务。

    复习任务上再次自评只排下一个间隔（不会 → +3 天，模糊 → +2 天），
    不会从复习任务上重新铺满 1/3/7 梯度，防止任务无限级联。
    自评「会」时撤销该题在当前任务日期之后尚未完成的复习任务。
    """
    task = session.get(StudyTask, task_id)
    if not task:
        raise HTTPException(404, "任务不存在")

    task.mastery = body.mastery
    task.done = True  # 自评过即视为完成本次练习

    cancelled_dates: list[str] = []
    if body.mastery == "known":
        pending = (session.query(StudyTask)
                   .filter(StudyTask.analysis_id == task.analysis_id,
                           StudyTask.question_id == task.question_id,
                           StudyTask.scheduled_date > task.scheduled_date,
                           StudyTask.done.is_(False))
                   .order_by(StudyTask.scheduled_date).all())
        cancelled_dates = [t.scheduled_date for t in pending]
        for t in pending:
            session.delete(t)

    earlier = (session.query(StudyTask.id)
               .filter(StudyTask.analysis_id == task.analysis_id,
                       StudyTask.question_id == task.question_id,
                       StudyTask.scheduled_date < task.scheduled_date).first())
    offsets = (REPEAT_OFFSETS_NEXT if earlier else REPEAT_OFFSETS_FIRST).get(body.mastery, ())
    review_dates = _schedule_repeats(session, task, offsets) if offsets else []
    session.commit()
    return {"id": task.id, "done": task.done, "mastery": task.mastery,
            "scheduled_reviews": review_dates, "cancelled_reviews": cancelled_dates}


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
        prob = PROBABILITY_TEXT.get(a.get("probability"), "")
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
