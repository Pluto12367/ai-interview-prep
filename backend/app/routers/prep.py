import logging
import os
import tempfile

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, joinedload, load_only

from ..agents.prep_graph import run_prep
from ..config import get_settings
from ..db import JD, Analysis, Resume, get_session, local_time_str, make_session
from ..services.job_runner import TaskRegistry
from ..services.job_runner import cleanup_stale_running as _cleanup_stale_running
from ..services.pdf_parser import extract_pdf_text
from ..services.validation import parse_iso_date

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["prep"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10MB
UPLOAD_CHUNK_BYTES = 1024 * 1024

# 图执行较慢（多个 LLM 调用），放后台线程跑，前端轮询进度
_tasks = TaskRegistry("分析", max_concurrent=get_settings().max_background_jobs)


class CreateJDBody(BaseModel):
    title: str = Field(default="", max_length=255)
    company: str = Field(default="", max_length=255)
    content: str = Field(min_length=30, max_length=20000)


class CreateAnalysisBody(BaseModel):
    jd_id: int
    resume_id: int
    interview_date: str = Field(default="", max_length=10)  # 可选 YYYY-MM-DD，目标面试日（驱动计划倒排）


@router.post("/resumes")
async def upload_resume(file: UploadFile, session: Session = Depends(get_session)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "目前仅支持 PDF 简历")
    # 流式读取并在超限时立即中止，避免超大文件整体读入内存
    raw = bytearray()
    while True:
        chunk = await file.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        raw.extend(chunk)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(400, "文件超过 10MB 上限")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(raw)
        tmp_path = f.name
    try:
        text = extract_pdf_text(tmp_path, max_pages=get_settings().pdf_max_pages)
    except Exception:  # noqa: BLE001 损坏/加密/超页数 PDF 转为 400，细节只写日志
        logger.exception("PDF 解析失败 filename=%s", file.filename)
        raise HTTPException(400, "PDF 解析失败，请确认文件为可提取文本的 PDF") from None
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    if len(text) < 50:
        raise HTTPException(400, "PDF 文本提取结果过短，可能是扫描件，请换文本版简历")

    resume = Resume(filename=os.path.basename(file.filename or "resume.pdf"), raw_text=text)
    session.add(resume)
    session.commit()
    return {"id": resume.id, "filename": resume.filename, "chars": len(text)}


@router.get("/resumes")
def list_resumes(session: Session = Depends(get_session)):
    resumes = session.query(Resume).order_by(Resume.id.desc()).all()
    return [{"id": r.id, "filename": r.filename,
             "created_at": local_time_str(r.created_at)} for r in resumes]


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
    items = (session.query(Analysis)
             .options(load_only(Analysis.id, Analysis.status, Analysis.created_at,
                                Analysis.position, Analysis.topic_total, Analysis.gap_count,
                                Analysis.jd_id, Analysis.resume_id),
                      joinedload(Analysis.jd).load_only(JD.title, JD.company))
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
            "created_at": local_time_str(a.created_at),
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
    if interview_date and parse_iso_date(interview_date) is None:
        raise HTTPException(422, "interview_date 格式应为 YYYY-MM-DD")

    analysis = Analysis(jd_id=body.jd_id, resume_id=body.resume_id, status="running",
                        interview_date=interview_date or None)
    session.add(analysis)
    session.commit()
    analysis_id = analysis.id
    jd_text, resume_text = jd.content, resume.raw_text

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

    def _run():
        def _push(evs: list[dict]) -> None:
            # 图每完成一个节点回调一次，前端轮询 /analyses/{id} 即可看到实时进度
            _tasks.push_events(analysis_id, evs)

        try:
            result, events = run_prep(jd_text, resume_text, on_events=_push)
            aligns = result.get("alignments", [])
            summary = {
                "position": result.get("position", ""),
                "topic_total": len(aligns),
                "gap_count": sum(1 for x in aligns if x.get("status") == "gap"),
            }
            _persist(analysis_id, status="done", result=result, error=None, **summary)
            _tasks.finish(analysis_id, status="done", result=result)
        except Exception:  # noqa: BLE001 细节只写日志，对外返回通用错误
            logger.exception("analysis %s failed", analysis_id)
            msg = "分析失败，请稍后重试"
            _persist(analysis_id, status="failed", error=msg)
            _tasks.finish(analysis_id, status="failed", error=msg)

    if not _tasks.start(analysis_id, _run):
        analysis.status = "failed"
        analysis.error = "当前分析任务较多，请稍后重试"
        session.commit()
        raise HTTPException(429, "当前分析任务较多，请稍后重试")
    return {"id": analysis_id}


@router.get("/analyses/{analysis_id}")
def get_analysis(analysis_id: int, session: Session = Depends(get_session)):
    job = _tasks.get(analysis_id)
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
    return _cleanup_stale_running(Analysis, "分析")
