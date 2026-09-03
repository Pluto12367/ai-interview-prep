import logging
import os
import tempfile
import threading

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from ..agents.prep_graph import run_prep
from ..config import get_settings
from ..db import Analysis, JD, Resume, get_engine, get_session
from ..services.pdf_parser import extract_pdf_text

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["prep"])

# 图执行较慢（多个 LLM 调用），放后台线程跑，前端轮询进度
_jobs: dict[int, dict] = {}
_jobs_lock = threading.Lock()
_write_engine = None


def _new_session() -> Session:
    # 后台线程独立于请求生命周期，单独建会话写结果
    global _write_engine
    if _write_engine is None:
        _write_engine = create_engine(get_settings().database_url,
                                      connect_args={"check_same_thread": False})
    return Session(bind=_write_engine, expire_on_commit=False)


@router.post("/resumes")
async def upload_resume(file: UploadFile, session: Session = Depends(get_session)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "目前仅支持 PDF 简历")
    raw = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(raw)
        tmp_path = f.name
    try:
        text = extract_pdf_text(tmp_path)
    finally:
        os.unlink(tmp_path)
    if len(text) < 50:
        raise HTTPException(400, "PDF 文本提取结果过短，可能是扫描件，请换文本版简历")

    resume = Resume(filename=file.filename, raw_text=text)
    session.add(resume)
    session.commit()
    return {"id": resume.id, "filename": resume.filename, "chars": len(text)}


@router.get("/resumes")
def list_resumes(session: Session = Depends(get_session)):
    resumes = session.query(Resume).order_by(Resume.id.desc()).all()
    return [{"id": r.id, "filename": r.filename, "created_at": r.created_at.isoformat()} for r in resumes]


@router.post("/jds")
def create_jd(body: dict, session: Session = Depends(get_session)):
    content = (body.get("content") or "").strip()
    if len(content) < 30:
        raise HTTPException(400, "JD 内容太短")
    jd = JD(title=body.get("title", ""), company=body.get("company", ""), content=content)
    session.add(jd)
    session.commit()
    return {"id": jd.id}


@router.post("/analyses")
def create_analysis(body: dict, session: Session = Depends(get_session)):
    jd_id, resume_id = body.get("jd_id"), body.get("resume_id")
    jd, resume = session.get(JD, jd_id), session.get(Resume, resume_id)
    if not jd or not resume:
        raise HTTPException(404, "JD 或简历不存在")

    analysis = Analysis(jd_id=jd_id, resume_id=resume_id, status="running")
    session.add(analysis)
    session.commit()

    def _run(analysis_id: int, jd_text: str, resume_text: str):
        with _jobs_lock:
            _jobs[analysis_id] = {"status": "running", "events": [], "result": None}
        try:
            result, events = run_prep(jd_text, resume_text)
            with _jobs_lock:
                _jobs[analysis_id].update(status="done", events=events, result=result)
            s = _new_session()
            obj = s.get(Analysis, analysis_id)
            obj.status, obj.result = "done", result
            s.commit()
            s.close()
        except Exception as e:
            logger.exception("analysis %s failed", analysis_id)
            with _jobs_lock:
                _jobs[analysis_id].update(status="failed", error=str(e))
            s = _new_session()
            obj = s.get(Analysis, analysis_id)
            obj.status, obj.error = "failed", str(e)
            s.commit()
            s.close()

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
    return {"id": analysis_id, "status": analysis.status, "events": [],
            "result": analysis.result, "error": analysis.error}
