import logging
import os
import tempfile
import threading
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


class CreateJDBody(BaseModel):
    title: str = ""
    company: str = ""
    content: str = Field(min_length=30)


class CreateAnalysisBody(BaseModel):
    jd_id: int
    resume_id: int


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
    """历史备考记录（倒序，最多 50 条），供前端历史列表载入。"""
    items = (session.query(Analysis).order_by(Analysis.id.desc()).limit(50).all())
    out = []
    for a in items:
        result = a.result or {}
        aligns = result.get("alignments", [])
        out.append({
            "id": a.id,
            "status": a.status,
            "created_at": a.created_at.strftime("%m-%d %H:%M"),
            "position": result.get("position", ""),
            "jd_title": a.jd.title if a.jd else "",
            "company": a.jd.company if a.jd else "",
            "topic_total": len(aligns),
            "gap_count": sum(1 for x in aligns if x.get("status") == "gap"),
        })
    return out


@router.post("/analyses")
def create_analysis(body: CreateAnalysisBody, session: Session = Depends(get_session)):
    jd, resume = session.get(JD, body.jd_id), session.get(Resume, body.resume_id)
    if not jd or not resume:
        raise HTTPException(404, "JD 或简历不存在")

    analysis = Analysis(jd_id=body.jd_id, resume_id=body.resume_id, status="running")
    session.add(analysis)
    session.commit()

    def _persist(analysis_id: int, **fields):
        try:
            s = make_session()
            obj = s.get(Analysis, analysis_id)
            if obj is None:
                logger.error("分析 %s 不存在，写库跳过", analysis_id)
                return
            for k, v in fields.items():
                setattr(obj, k, v)
            s.commit()
            s.close()
        except Exception:  # 写库失败不能让线程崩掉，内存态仍可供前端读取
            logger.exception("分析 %s 结果写库失败", analysis_id)

    def _run(analysis_id: int, jd_text: str, resume_text: str):
        with _jobs_lock:
            _jobs[analysis_id] = {"status": "running", "events": [], "result": None}
        try:
            result, events = run_prep(jd_text, resume_text)
            with _jobs_lock:
                _jobs[analysis_id].update(status="done", events=events, result=result)
            _persist(analysis_id, status="done", result=result, error=None)
        except Exception as e:
            logger.exception("analysis %s failed", analysis_id)
            with _jobs_lock:
                _jobs[analysis_id].update(status="failed", error=str(e))
            _persist(analysis_id, status="failed", error=str(e))

    threading.Thread(
        target=_run, args=(analysis.id, jd.content, resume.raw_text), daemon=True
    ).start()
    return {"id": analysis.id}


@router.get("/analyses/{analysis_id}")
def get_analysis(analysis_id: int, session: Session = Depends(get_session)):
    with _jobs_lock:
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
