"""跨模块共享的状态枚举与展示映射（前后端文案保持一致的单一来源）。"""

ALIGNMENT_STATUSES = ("covered", "partial", "gap")
STATUS_TEXT = {"covered": "✅ 已覆盖", "partial": "⚠️ 需补强", "gap": "❌ 盲区"}
PROBABILITY_TEXT = {"high": "高频", "mid": "中频", "low": "低频"}
JOB_STATUSES = ("pending", "running", "done", "failed")
INTERVIEW_STATUSES = ("active", "finished", "failed")
