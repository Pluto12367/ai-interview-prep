import logging
import secrets
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .db import get_engine
from .routers import interview, prep, repo, study

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

get_engine()  # 启动时建表
stale = prep.cleanup_stale_running()
if stale:
    logging.warning("已把 %d 个服务重启遗留的 running 分析标记为 failed", stale)
stale_repo = repo.cleanup_stale_running()
if stale_repo:
    logging.warning("已把 %d 个服务重启遗留的 running 项目分析标记为 failed", stale_repo)

app = FastAPI(title="AI 面试小助手", version="0.1.0")
_settings = get_settings()
_origins = [o.strip() for o in _settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins or ["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_methods=["*"], allow_headers=["*"],
)


@app.middleware("http")
async def api_token_guard(request: Request, call_next):
    """可选访问令牌：配置 API_TOKEN 后所有 /api/* 请求必须携带令牌。

    支持 X-API-Token 头、Authorization: Bearer <token>，以及导出下载用的 ?token=。
    """
    token = get_settings().api_token.strip()
    if token and request.url.path.startswith("/api/"):
        provided = request.headers.get("x-api-token", "").strip()
        if not provided:
            auth = request.headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                provided = auth[7:].strip()
        if not provided:
            provided = request.query_params.get("token", "")
        if not provided or not secrets.compare_digest(provided, token):
            return JSONResponse({"detail": "未授权：缺少或错误的访问令牌"}, status_code=401)
    return await call_next(request)


app.include_router(prep.router)
app.include_router(study.router)
app.include_router(interview.router)
app.include_router(repo.router)

static_dir = Path(__file__).parent.parent / "static"
app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
