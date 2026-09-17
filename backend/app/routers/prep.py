import logging
import os
import tempfile
import threading
import time
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..agents.prep_graph import run_prep
from ..db import Analysis, JD, Resume, get_engine, get_session, make_session
from ..services.pdf_parser import extract_pdf_text

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["prep"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10MB

# 图执行较慢（多个 LLM 调用），放后台线程跑，前端轮询进度
_jobs: dict[int, dict] = {}
_jobs_lock = threading.Lock()
_JOBS_TTL_SECONDS = 30 * 60  # 已结束任务在内存中的保留时长，防止 _jobs 无限膨胀


def _prune_jobs_locked() -> None:
    """淘汰过期的已结束任务（调用方需持有 _jobs_lock）。结果已持久化，删掉后轮询走 DB。"""
    now = time.monotonic()
    expired = [k for k, v in _jobs.items()
               if v.get("status") in ("done", "failed")
               and now - v.get("ts", now) > _JOBS_TTL_SECONDS]
    for k in expired:
        del _jobs[k]
    if expired:
        logger.info("已淘汰 %d 个过期分析任务缓存", len(expired))


class CreateJDBody(BaseModel):
    title: str = ""
    company: str = ""
    content: str = Field(min_length=30)


class CreateAnalysisBody(BaseModel):
    jd_id: int
    resume_id: int
    interview_date: str = ""  # 可选 YYYY-MM-DD，目标面试日（驱动计划倒排）


@router.post("/resumes")
async def upload_resume(file: UploadFile, session: Session = Depends(get_session)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "目前仅支持 PDF 简历")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "文件超过 10MB 上限")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(raw)
        tmp_path = f.name
    try:
        text = extract_pdf_text(tmp_path)
    except Exception as e:  # 损坏/加密 PDF 转为 400 而不是 500
        raise HTTPException(400, f"PDF 解析失败：{e}") from e
    finally:
        os.unlink(tmp_path)
    if len(text) < 50:
        raise HTTPException(400, "PDF 文本提取结果过短，可能是扫描件，请换文本版简历")

    resume = Resume(filename=os.path.basename(file.filename), raw_text=text)
    session.add(resume)
    session.commit()
    return {"id": resume.id, "filename": resume.filename, "chars": len(text)}


@router.get("/resumes")
def list_resumes(session: Session = Depends(get_session)):
    resumes = session.query(Resume).order_by(Resume.id.desc()).all()
    return [{"id": r.id, "filename": r.filename, "created_at": r.created_at.isoformat()} for r in resumes]


@router.post("/jds")
def create_jd(body: CreateJDBody, session: Session = Depends(get_session)):
    jd = JD(title=body.title, company=body.company, content=body.content)
    session.add(jd)
    session.commit()
    return {"id": jd.id}


@router.get("/analyses")
def list_analyses(session: Session = Depends(get_session)):
    """历史备考记录（倒序，最多 50 条），供前端历史列表载入。
    汇总读冗余列、result 大 JSON 默认不查；迁移前的旧记录回退按需懒加载计算。"""
    from sqlalchemy.orm import load_only

    items = (session.query(Analysis)
             .options(load_only(Analysis.id, Analysis.status, Analysis.created_at,
                                Analysis.position, Analysis.topic_total, Analysis.gap_count,
                                Analysis.jd_id, Analysis.resume_id))
             .order_by(Analysis.id.desc()).limit(50).all())
    out = []
    for a in items:
        topic_total, gap_count, position = a.topic_total, a.gap_count, a.position
        if not topic_total and a.status == "done":  # 旧数据：迁移前落库、无汇总列
            aligns = (a.result or {}).get("alignments", [])
            topic_total = len(aligns)
            gap_count = sum(1 for x in aligns if x.get("status") == "gap")
            position = a.result.get("position", "")
        out.append({
            "id": a.id,
            "status": a.status,
            "created_at": a.created_at.strftime("%m-%d %H:%M"),
            "position": position,
            "jd_title": a.jd.title if a.jd else "",
            "company": a.jd.company if a.jd else "",
            "topic_total": topic_total,
            "gap_count": gap_count,
        })
    return out


@router.post("/analyses")
def create_analysis(body: CreateAnalysisBody, session: Session = Depends(get_session)):
    jd, resume = session.get(JD, body.jd_id), session.get(Resume, body.resume_id)
    if not jd or not resume:
        raise HTTPException(404, "JD 或简历不存在")
    interview_date = body.interview_date.strip()
    if interview_date:
        try:
            datetime.strptime(interview_date, "%Y-%m-%d").date()
        except ValueError as e:
            raise HTTPException(422, "interview_date 格式应为 YYYY-MM-DD") from e

    analysis = Analysis(jd_id=body.jd_id, resume_id=body.resume_id, status="running",
                        interview_date=interview_date or None)
    session.add(analysis)
    session.commit()

    def _persist(analysis_id: int, **fields):
        s = make_session()
        try:
            obj = s.get(Analysis, analysis_id)
            if obj is None:
                logger.error("分析 %s 不存在，写库跳过", analysis_id)
                return
            for k, v in fields.items():
                setattr(obj, k, v)
            s.commit()
        except Exception:  # 写库失败不能让线程崩掉，内存态仍可供前端读取
            logger.exception("分析 %s 结果写库失败", analysis_id)
        finally:
            s.close()

    def _run(analysis_id: int, jd_text: str, resume_text: str):
        with _jobs_lock:
            _prune_jobs_locked()
            _jobs[analysis_id] = {"status": "running", "events": [], "result": None,
                                  "ts": time.monotonic()}

        def _push(evs: list[dict]) -> None:
            # 图每完成一个节点回调一次，前端轮询 /analyses/{id} 即可看到实时进度
            with _jobs_lock:
                job = _jobs.get(analysis_id)
                if job is not None:
                    job["events"] = (job.get("events") or []) + list(evs)

        try:
            result, events = run_prep(jd_text, resume_text, on_events=_push)
            aligns = result.get("alignments", [])
            summary = {
                "position": result.get("position", ""),
                "topic_total": len(aligns),
                "gap_count": sum(1 for x in aligns if x.get("status") == "gap"),
            }
            with _jobs_lock:
                _jobs[analysis_id].update(status="done", events=events, result=result,
                                          ts=time.monotonic())
            _persist(analysis_id, status="done", result=result, error=None, **summary)
        except Exception as e:
            logger.exception("analysis %s failed", analysis_id)
            with _jobs_lock:
                _jobs[analysis_id].update(status="failed", error=str(e), ts=time.monotonic())
            _persist(analysis_id, status="failed", error=str(e))

    threading.Thread(
        target=_run, args=(analysis.id, jd.content, resume.raw_text), daemon=True
    ).start()
    return {"id": analysis.id}


@router.get("/analyses/{analysis_id}")
def get_analysis(analysis_id: int, session: Session = Depends(get_session)):
    with _jobs_lock:
        _prune_jobs_locked()
        job = _jobs.get(analysis_id)
    if job:
        return {"id": analysis_id, "status": job["status"], "events": job["events"],
                "result": job["result"], "error": job.get("error")}
    analysis = session.get(Analysis, analysis_id)
    if not analysis:
        raise HTTPException(404, "分析不存在")
    events = [{"node": "db", "message": "历史分析（服务重启后事件不保留）"}] \
        if analysis.status == "running" else []
    return {"id": analysis_id, "status": analysis.status, "events": events,
            "result": analysis.result, "error": analysis.error}


def cleanup_stale_running() -> int:
    """启动时把上次进程遗留的 running 分析标记为 failed，避免前端无限轮询。"""
    s = make_session()
    stale = s.query(Analysis).filter_by(status="running").all()
    for a in stale:
        a.status = "failed"
        a.error = f"服务重启导致分析中断（{datetime.now().isoformat(timespec='seconds')}）"
    s.commit()
    s.close()
    return len(stale)
