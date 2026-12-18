"""仓库扫描服务测试：安全黑名单、语言统计、Git 元信息、截断与摘录。"""

import shutil
import subprocess
from pathlib import Path

import pytest


def _git_commit(repo: Path) -> bool:
    if shutil.which("git") is None:
        return False
    try:
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True, timeout=10)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, timeout=10)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, timeout=10)
        subprocess.run(["git", "add", "."], cwd=repo, check=True, timeout=10)
        subprocess.run(["git", "commit", "-q", "-m", "init project"], cwd=repo, check=True, timeout=10)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def test_scan_repo_basic_and_safety(fake_env):
    from app.services.repo_scanner import scan_repo

    root = fake_env / "demo_repo"
    (root / "app").mkdir(parents=True)
    (root / "web").mkdir()
    (root / "node_modules" / "pkg").mkdir(parents=True)
    (root / "README.md").write_text("# Demo Repo\n\n一个演示项目。", encoding="utf-8")
    (root / "app" / "main.py").write_text("print('main')\n", encoding="utf-8")
    (root / "app" / "util.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (root / "web" / "index.html").write_text("<h1>hi</h1>", encoding="utf-8")
    # 必须被忽略的文件
    (root / ".env").write_text("SECRET_KEY=top-secret\n", encoding="utf-8")
    (root / ".env.local").write_text("SECRET=1\n", encoding="utf-8")
    (root / "cert.pem").write_text("PRIVATE KEY", encoding="utf-8")
    (root / "server.key").write_text("PRIVATE KEY", encoding="utf-8")
    (root / "requirements.lock").write_text("locked==1.0", encoding="utf-8")
    (root / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1;", encoding="utf-8")
    (root / "blob.bin").write_bytes(b"\x00\x01\x02binary")
    (root / "big.txt").write_bytes(b"a" * 1_000_001)
    has_git = _git_commit(root)

    snap = scan_repo(root)
    assert snap["files"] == 4
    assert set(snap["file_list"]) == {"README.md", "app/main.py", "app/util.py", "web/index.html"}
    assert snap["languages"]["Python"] == 2
    assert snap["languages"]["Markdown"] == 1
    assert snap["languages"]["HTML"] == 1
    assert "Demo Repo" in snap["readme"]
    assert snap["readme_path"] == "README.md"
    assert all(not p.startswith(".env") and not p.endswith((".pem", ".key", ".lock"))
               for p in snap["file_list"])
    assert all("node_modules" not in p for p in snap["file_list"])
    assert snap["skipped"]["binary"] >= 1
    assert snap["skipped"]["large"] >= 1
    assert snap["skipped"]["ignored"] >= 5
    assert any("超大文件" in w for w in snap["warnings"])
    if has_git:
        assert snap["commit"] and len(snap["commit"]) >= 7
        assert snap["branch"]
        assert snap["log"] and "init project" in snap["log"][0]


def test_scan_repo_truncates_file_limit(fake_env, monkeypatch):
    from app.config import get_settings
    from app.services.repo_scanner import scan_repo

    root = fake_env / "many_files"
    root.mkdir()
    for i in range(5):
        (root / f"m{i}.py").write_text(f"x = {i}\n", encoding="utf-8")
    monkeypatch.setenv("REPO_MAX_FILES", "2")
    get_settings.cache_clear()

    snap = scan_repo(root)
    assert snap["files"] == 2
    assert snap["truncated"] is True
    assert any("上限" in w for w in snap["warnings"])


def test_read_excerpt_line_numbers_and_limits(fake_env):
    from app.services.repo_scanner import read_excerpt

    f = fake_env / "sample.py"
    f.write_text("\n".join(f"line_{i}" for i in range(1, 11)), encoding="utf-8")

    text = read_excerpt(f, start_line=3, max_chars=80)
    assert "   3: line_3" in text
    assert "line_1" not in text
    assert len(text) <= 80
    lines = text.splitlines()
    assert lines[0].lstrip().startswith("3:")

    # 超过硬上限被截到 repo_max_file_chars
    from app.config import get_settings
    hard_cap = get_settings().repo_max_file_chars
    assert len(read_excerpt(f, 1, hard_cap + 9999)) <= hard_cap


def test_read_excerpt_rejects_sensitive_and_binary(fake_env):
    from app.services.repo_scanner import read_excerpt

    for name, content in [(".env", "SECRET=1"), ("a.pem", "KEY"), ("b.key", "KEY"),
                          ("c.lock", "lock")]:
        p = fake_env / name
        p.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            read_excerpt(p, 1, 100)

    bin_file = fake_env / "x.bin"
    bin_file.write_bytes(b"\x00\x01\x02")
    with pytest.raises(ValueError):
        read_excerpt(bin_file, 1, 100)

    with pytest.raises(FileNotFoundError):
        read_excerpt(fake_env / "missing.py", 1, 100)


def test_scan_repo_invalid_path(fake_env):
    from app.services.repo_scanner import scan_repo

    with pytest.raises(ValueError):
        scan_repo(fake_env / "not_exists")
    f = fake_env / "a.txt"
    f.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError):
        scan_repo(f)


def test_scan_repo_extra_sensitive_names(fake_env):
    from app.services.repo_scanner import read_excerpt, scan_repo

    root = fake_env / "sec"
    root.mkdir()
    (root / "main.py").write_text("x = 1\n", encoding="utf-8")
    names = ["credentials.json", "id_rsa", ".npmrc", ".netrc", "secret.p12", ".ssh/config"]
    for name in names:
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("SECRET", encoding="utf-8")

    snap = scan_repo(root)
    assert snap["file_list"] == ["main.py"]
    for name in names:
        with pytest.raises(ValueError):
            read_excerpt(root / name, 1, 100, root=root)


def test_read_excerpt_root_relative_ignored_dirs(fake_env):
    """仓库位于 data/build 等父目录下时，不应因绝对路径段被误判为忽略。"""
    from app.services.repo_scanner import is_ignored_path, read_excerpt

    root = fake_env / "data" / "myrepo"
    (root / "node_modules").mkdir(parents=True)
    f = root / "app.py"
    f.write_text("print(1)\n", encoding="utf-8")
    nm = root / "node_modules" / "x.js"
    nm.write_text("x = 1\n", encoding="utf-8")

    assert read_excerpt(f, 1, 100, root=root).strip().endswith("print(1)")
    with pytest.raises(ValueError):
        read_excerpt(nm, 1, 100, root=root)
    assert is_ignored_path(Path("/tmp/data/proj/a.py")) is False


def test_scan_repo_rejects_outside_allowed_roots(fake_env, tmp_path_factory):
    from app.services.repo_scanner import scan_repo

    outside = tmp_path_factory.mktemp("outside_repo")
    (outside / "a.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="允许扫描"):
        scan_repo(outside)


def test_git_info_bounded_subprocess_calls(fake_env, monkeypatch):
    """git_info 至多 3 次子进程调用；非 Git 目录只探测 1 次即返回空。"""
    from app.services import repo_scanner as rs

    calls: list[list[str]] = []

    def fake_run(root, args):
        calls.append(list(args))
        if "--abbrev-ref" in args:
            return "main"
        if args[:2] == ["rev-parse", "HEAD"]:
            return "abc123"
        return "abc123 init"

    monkeypatch.setattr(rs, "_run_git", fake_run)
    info = rs.git_info(fake_env)
    assert info["branch"] == "main" and info["commit"] == "abc123"
    assert info["log"] == ["abc123 init"]
    assert len(calls) <= 3

    calls.clear()
    monkeypatch.setattr(rs, "_run_git", lambda root, args: calls.append(list(args)) or "")
    assert rs.git_info(fake_env) == {"branch": "", "commit": "", "log": []}
    assert len(calls) == 1


def test_read_excerpt_streams_lines_and_handles_no_trailing_newline(fake_env):
    from app.services.repo_scanner import read_excerpt

    f = fake_env / "no_nl.py"
    f.write_text("a\nb\nc", encoding="utf-8")  # 无结尾换行
    text = read_excerpt(f, 1, 100)
    assert text.splitlines() == ["   1: a", "   2: b", "   3: c"]

    text = read_excerpt(f, 2, 100)
    assert text.splitlines() == ["   2: b", "   3: c"]
