"""前端静态资源检查：<script> 标签必须配对闭合，且内联 JS 语法可解析。

回归背景：<script> 未闭合曾让浏览器把 </body></html> 吞进脚本，整段 JS
语法错误、页面完全失去交互——而既有测试只覆盖 API 层，CI 全绿也发现不了。
配对检查不依赖 node（任何环境都强制执行）；语法检查在有 node 时执行。
"""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

INDEX = Path(__file__).resolve().parent.parent / "backend" / "static" / "index.html"


def test_script_tags_balanced():
    html = INDEX.read_text(encoding="utf-8")
    opens = re.findall(r"<script\b[^>]*>", html)
    closes = re.findall(r"</script\s*>", html)
    assert len(opens) >= 1, "index.html 应至少有一个 script 块"
    assert len(opens) == len(closes), (
        f"<script> 标签未配对：{len(opens)} 个开标签 / {len(closes)} 个闭标签"
    )


def test_frontend_poll_guard_and_token_support():
    html = INDEX.read_text(encoding="utf-8")
    assert "startPrepPoll" in html and "prepPollSeq" in html, "轮询需有序号取消机制"
    assert "X-API-Token" in html, "前端需支持访问令牌"
    assert "apiUrl(" in html, "导出链接需支持附带令牌"


def test_frontend_xss_escaping_and_single_status_map():
    """用户可控内容渲染前必须经过 esc；状态映射在前端只定义一份。"""
    html = INDEX.read_text(encoding="utf-8")
    assert 'const esc = s => String(s ?? "").replace(/[&<>"\']/g' in html
    assert html.count("const STATUS_TEXT =") == 1
    assert html.count("const STATUS_ICON =") == 1
    assert html.count("const JOB_ICON =") == 1
    assert html.count("const IV_STATUS_TEXT =") == 1
    for expr in ("esc(e.message)", "esc(a.topic)", "esc(v.topic)",
                 "esc(c.question)", "esc(q.question)", "escText("):
        assert expr in html, f"缺少转义渲染：{expr}"


def test_inline_script_syntax_valid():
    html = INDEX.read_text(encoding="utf-8")
    m = re.search(r"<script>([\s\S]*?)</script>", html)
    assert m, "未找到内联 script 块"

    node = shutil.which("node")
    if node is None:
        pytest.skip("本机无 node，跳过 JS 语法检查")

    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False,
                                     encoding="utf-8") as f:
        f.write(m.group(1))
        tmp = f.name
    try:
        r = subprocess.run([node, "--check", tmp], capture_output=True, text=True)
        assert r.returncode == 0, f"index.html 内联 JS 语法错误: {r.stderr[:500]}"
    finally:
        os.unlink(tmp)
