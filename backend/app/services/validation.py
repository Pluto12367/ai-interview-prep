"""请求参数校验公共工具：日期等格式在不同路由间保持同一套规则。"""

from __future__ import annotations

import re
from datetime import date

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def parse_iso_date(value: str | None) -> date | None:
    """严格解析 YYYY-MM-DD 日期。

    `date.fromisoformat` 会接受 `20260105`、ISO 周日期等非标准写法，
    这里先用正则限定为 10 位 YYYY-MM-DD，再交给 fromisoformat 校验真实日期。
    格式非法或日期不存在（如 2026-02-30）返回 None。
    """
    if not value:
        return None
    text = str(value).strip()
    if not _ISO_DATE_RE.match(text):
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None
