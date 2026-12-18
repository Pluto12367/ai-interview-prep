"""项目深挖 REST API：本地 Git 仓库 -> 面试包。

沿用 prep 路由的后台任务注册表 + 实时进度 + 前端轮询 + cleanup_stale_running 模式。
"""

import logging
from datetime import date

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, load_only

from ..agents.repo_graph import run_repo_pack
from ..config import get_settings
from ..db import RepoProject, get_session, local_time_str, make_session
from ..services.job_runner import TaskRegistry
from ..services.job_runner import cleanup_stale_running as _cleanup_stale_running
from ..services.repo_scanner import ensure_allowed_repo_path

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["repo"])

_tasks = TaskRegistry("项目分析", max_concurrent=get_settings().max_background_jobs)


class CreateRepoBody(BaseModel):
    path: str = Field(max_length=1000)
    goal: str = Field(default="", max_length=500)


@router.post("/repos")
def create_repo(body: CreateRepoBody, session: Session = Depends(get_session)):
    raw_path = (body.path or "").strip().strip('"').strip("'")
    if not raw_path:
        raise HTTPException(400, "仓库路径不能为空")
    try:
        resolved = ensure_allowed_repo_path(raw_path)
    except (ValueError, OSError) as e:
        raise HTTPException(400, str(e)) from e

    project = RepoProject(
        path=str(resolved),
        name=resolved.name or str(resolved),
        goal=(body.goal or "").strip(),
        status="running",
    )
    session.add(project)
    session.commit()
    repo_id = project.id
    goal = (body.goal or "").strip()

    def _persist(repo_id: int, **fields):
        s = make_session()
        try:
            obj = s.get(RepoProject, repo_id)
            if obj is None:
                logger.error("项目 %s 不存在，写库跳过", repo_id)
                return
            for k, v in fields.items():
                setattr(obj, k, v)
            s.commit()
        except Exception:  # 写库失败不能让线程崩掉
            logger.exception("项目 %s 结果写库失败", repo_id)
        finally:
            s.close()

    def _run():
        try:
            result, events = run_repo_pack(str(resolved), goal,
                                           on_live=lambda evs: _tasks.push_events(repo_id, evs))
            meta = result.get("meta", {}) or {}
            branch = meta.get("branch", "")
            _persist(repo_id, status="done", result=result, error=None,
                     commit=meta.get("commit", ""), branch=branch, meta=meta)
            _tasks.finish(repo_id, status="done", result=result)
        except Exception:  # noqa: BLE001 细节只写日志，对外返回通用错误
            logger.exception("repo %s failed", repo_id)
            msg = "项目分析失败，请稍后重试"
            _persist(repo_id, status="failed", error=msg)
            _tasks.finish(repo_id, status="failed", error=msg)

    if not _tasks.start(repo_id, _run):
        project.status = "failed"
        project.error = "当前项目分析任务较多，请稍后重试"
        session.commit()
        raise HTTPException(429, "当前项目分析任务较多，请稍后重试")
    return {"id": repo_id}


@router.get("/repos")
def list_repos(session: Session = Depends(get_session)):
    items = (session.query(RepoProject)
             .options(load_only(RepoProject.id, RepoProject.name,
                                RepoProject.goal, RepoProject.branch, RepoProject.commit,
                                RepoProject.status, RepoProject.meta,
                                RepoProject.created_at, RepoProject.updated_at))
             .order_by(RepoProject.id.desc()).limit(50).all())
    out = []
    for r in items:
        meta = r.meta or {}
        out.append({
            "id": r.id,
            "name": r.name,
            "goal": r.goal,
            "branch": r.branch,
            "commit": r.commit,
            "status": r.status,
            "files": meta.get("files", 0),
            "languages": meta.get("languages", {}),
            "created_at": local_time_str(r.created_at),
            "updated_at": local_time_str(r.updated_at),
        })
    return out


@router.get("/repos/{repo_id}")
def get_repo(repo_id: int, session: Session = Depends(get_session)):
    job = _tasks.get(repo_id)
    if job:
        return {"id": repo_id, "status": job["status"], "events": job["events"],
                "result": job["result"], "error": job.get("error")}
    project = session.get(RepoProject, repo_id)
    if not project:
        raise HTTPException(404, "项目分析不存在")
    events = [{"node": "db", "message": "历史项目分析（服务重启后事件不保留）"}] \
        if project.status == "running" else []
    return {
        "id": repo_id,
        "status": project.status,
        "events": events,
        "result": project.result,
        "error": project.error,
        "name": project.name,
        "goal": project.goal,
        "branch": project.branch,
        "commit": project.commit,
        "meta": project.meta,
    }


def _evidence_text(evidence: list | None, with_line: bool = True) -> str:
    parts = []
    for e in evidence or []:
        if not isinstance(e, dict):
            continue
        path = str(e.get("path", "") or "未知路径")
        if with_line and e.get("line") is not None:
            path = f"{path}:{e['line']}"
        if e.get("unverified"):
            path += "（未验证）"
        parts.append(f"`{path}`")
    return "、".join(parts) if parts else "（无）"


@router.get("/repos/{repo_id}/export")
def export_repo_pack(repo_id: int, session: Session = Depends(get_session)):
    project = session.get(RepoProject, repo_id)
    if not project or not project.result:
        raise HTTPException(404, "项目分析不存在或未完成")
    result = project.result
    meta = result.get("meta", {}) or {}
    languages = ", ".join(f"{k}×{v}" for k, v in (meta.get("languages") or {}).items())
    commit = (meta.get("commit") or project.commit or "")
    branch = project.branch or (project.meta or {}).get("branch", "")

    lines = [f"# 项目面试包 · {project.name}", ""]
    lines.append(f"> 生成时间：{date.today().isoformat()} · AI 面试小助手")
    lines.append(f"> 分支：`{branch or '无'}` · Commit：`{commit[:12] or '无'}` · "
                 f"文件数：{meta.get('files', 0)} · 语言：{languages or '未知'}")
    if project.goal:
        lines.append(f"> 目标方向：{project.goal}")
    lines.append("")

    # 一、项目地图
    pm = result.get("project_map", {}) or {}
    lines.append("## 一、项目地图")
    lines.append("")
    lines.append(pm.get("summary", "") or "（无摘要）")
    lines.append("")
    for m in pm.get("modules", []) or []:
        paths = "、".join(f"`{p}`" for p in (m.get("key_paths") or [])) or "无"
        lines.append(f"### {m.get('name', '')}")
        lines.append("")
        lines.append(f"- 职责：{m.get('responsibility', '')}")
        lines.append(f"- 关键路径：{paths}")
        lines.append("")

    # 二、黄金链路
    kf = result.get("key_flow", {}) or {}
    lines.append("## 二、黄金链路")
    lines.append("")
    lines.append(f"**{kf.get('name', '') or '核心链路'}**")
    lines.append("")
    for s in kf.get("steps", []) or []:
        lines.append(f"{s.get('order', '')}. **{s.get('title', '')}**："
                     f"{s.get('description', '')}")
        lines.append(f"   - 证据：{_evidence_text(s.get('evidence'), with_line=True)}")
    lines.append("")

    # 三、设计决策
    lines.append("## 三、设计决策")
    lines.append("")
    for d in result.get("decisions", []) or []:
        lines.append(f"### {d.get('decision', '')}")
        lines.append("")
        lines.append(f"- 理由：{d.get('rationale', '')}")
        lines.append(f"- 备选方案：{d.get('alternatives', '')}")
        lines.append(f"- 权衡：{d.get('tradeoff', '')}")
        lines.append(f"- 证据：{_evidence_text(d.get('evidence'), with_line=False)}")
        lines.append("")

    # 四、面经卡片
    lines.append("## 四、面经卡片")
    lines.append("")
    for i, c in enumerate(result.get("cards", []) or [], 1):
        category = c.get("category", "")
        lines.append(f"### 卡片 {i} {f'[{category}]' if category else ''} {c.get('question', '')}")
        lines.append("")
        lines.append(f"**30 秒回答**：{c.get('answer_30s', '')}")
        lines.append("")
        lines.append(f"**2 分钟回答**：{c.get('answer_2m', '')}")
        lines.append("")
        followups = c.get("followups") or []
        if followups:
            lines.append("**可能追问**：")
            for f in followups:
                lines.append(f"- {f}")
            lines.append("")
        lines.append(f"**证据**：{_evidence_text(c.get('evidence'), with_line=True)}")
        lines.append("")

    md = "\n".join(lines)
    return Response(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename=repo_{repo_id}.md"},
    )


@router.delete("/repos/{repo_id}")
def delete_repo(repo_id: int, session: Session = Depends(get_session)):
    project = session.get(RepoProject, repo_id)
    if not project:
        raise HTTPException(404, "项目分析不存在")
    session.delete(project)
    session.commit()
    _tasks.remove(repo_id)
    return {"id": repo_id, "deleted": True}


def cleanup_stale_running() -> int:
    """启动时把上次进程遗留的 running 项目分析标记为 failed。"""
    return _cleanup_stale_running(RepoProject, "项目分析")
