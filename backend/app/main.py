import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from .config import get_settings
from .db import get_engine
from .routers import interview, prep, study

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

get_engine()  # 启动时建表
stale = prep.cleanup_stale_running()
if stale:
    logging.warning("已把 %d 个服务重启遗留的 running 分析标记为 failed", stale)

app = FastAPI(title="AI 面试小助手", version="0.1.0")
_settings = get_settings()
_origins = [o.strip() for o in _settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins or ["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_methods=["*"], allow_headers=["*"],
)
app.include_router(prep.router)
app.include_router(study.router)
app.include_router(interview.router)

static_dir = Path(__file__).parent.parent / "static"
app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
