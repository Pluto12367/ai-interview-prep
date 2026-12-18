"""后台任务注册表：统一进度缓存、TTL 淘汰、并发上限与启动清理。

prep / repo 两套后台分析共用，避免各自维护一份 _jobs/_prune/_run。
任务仅存内存态（结果落库），服务重启由 cleanup_stale_running 标记失败。
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Any, Callable

logger = logging.getLogger(__name__)


class TaskRegistry:
    def __init__(self, name: str, ttl_seconds: int = 30 * 60, max_concurrent: int = 4):
        self.name = name
        self.ttl_seconds = ttl_seconds
        self._jobs: dict[int, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(max(1, int(max_concurrent)))

    def start(self, key: int, target: Callable[[], None]) -> bool:
        """占用并发槽并启动后台线程；并发已满时返回 False。"""
        if not self._slots.acquire(blocking=False):
            return False
        with self._lock:
            self._prune_locked()
            self._jobs[key] = {"status": "running", "events": [], "result": None,
                               "ts": time.monotonic()}

        def _runner() -> None:
            try:
                target()
            except Exception:  # noqa: BLE001 兜底记录，任务内部应自行更新状态
                logger.exception("%s 任务 %s 出现未捕获异常", self.name, key)
            finally:
                self._slots.release()

        try:
            threading.Thread(target=_runner, daemon=True, name=f"{self.name}-{key}").start()
        except Exception:
            self._slots.release()
            with self._lock:
                self._jobs.pop(key, None)
            raise
        return True

    def push_events(self, key: int, events: list[dict]) -> None:
        with self._lock:
            job = self._jobs.get(key)
            if job is not None:
                job["events"] = (job.get("events") or []) + list(events)

    def finish(self, key: int, *, status: str, result: Any = None, error: str | None = None) -> None:
        with self._lock:
            job = self._jobs.get(key)
            if job is not None:
                job.update(status=status, result=result, error=error, ts=time.monotonic())

    def get(self, key: int) -> dict[str, Any] | None:
        with self._lock:
            self._prune_locked()
            job = self._jobs.get(key)
            if job is None:
                return None
            snap = dict(job)
            snap["events"] = list(job.get("events") or [])
            return snap

    def remove(self, key: int) -> None:
        with self._lock:
            self._jobs.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._jobs.clear()

    def _prune_locked(self) -> None:
        now = time.monotonic()
        expired = [k for k, v in self._jobs.items()
                   if v.get("status") in ("done", "failed")
                   and now - v.get("ts", now) > self.ttl_seconds]
        for k in expired:
            del self._jobs[k]
        if expired:
            logger.info("已淘汰 %d 个过期%s任务缓存", len(expired), self.name)


def cleanup_stale_running(model, label: str) -> int:
    """启动时把上次进程遗留的 running 记录标记为 failed，避免前端无限轮询。"""
    from ..db import make_session

    s = make_session()
    try:
        stale = s.query(model).filter_by(status="running").all()
        for obj in stale:
            obj.status = "failed"
            obj.error = f"服务重启导致{label}中断（{datetime.now().isoformat(timespec='seconds')}）"
        s.commit()
        return len(stale)
    finally:
        s.close()
