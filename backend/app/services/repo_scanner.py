"""本地 Git 仓库扫描服务：安全遍历、语言统计、README 摘要、Git 元信息与带行号摘录。

安全约束：
- 只接受已存在的本地目录；
- 忽略黑名单目录/文件强制生效（.env* / *.pem / *.key / *.lock 绝不读取）；
- 跳过符号链接、二进制文件与超大文件；
- 文件数与单文件字符数有硬上限，超限截断并记录 warnings。
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from ..config import get_settings

IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "data",
    "dist",
    "build",
    "target",
    "vendor",
    "coverage",
    ".uvcache",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".tox",
    ".cache",
    ".next",
    ".idea",
    ".vscode",
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    "secrets",
}
IGNORED_FILE_PREFIXES = (
    ".env", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
    ".npmrc", ".pypirc", ".netrc", ".git-credentials", ".htpasswd",
    "credentials.", "service-account", "token.",
)
IGNORED_FILE_SUFFIXES = (
    ".pem", ".key", ".lock", ".p12", ".pfx", ".jks", ".keystore",
    ".ppk", ".kdbx", ".secret", ".secrets",
)
IGNORED_EXACT_NAMES = {"credentials", "secrets"}
MAX_FILE_BYTES = 1_000_000  # 超过 1MB 视为超大文件，跳过
README_SUMMARY_CHARS = 4000
_GIT_TIMEOUT_SECONDS = 5

LANGUAGE_BY_EXT: dict[str, str] = {
    ".py": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".html": "HTML",
    ".htm": "HTML",
    ".css": "CSS",
    ".scss": "CSS",
    ".md": "Markdown",
    ".markdown": "Markdown",
    ".json": "JSON",
    ".yml": "YAML",
    ".yaml": "YAML",
    ".toml": "TOML",
    ".ini": "INI",
    ".java": "Java",
    ".kt": "Kotlin",
    ".go": "Go",
    ".rs": "Rust",
    ".c": "C",
    ".h": "C",
    ".cpp": "C++",
    ".hpp": "C++",
    ".cs": "C#",
    ".rb": "Ruby",
    ".php": "PHP",
    ".sql": "SQL",
    ".sh": "Shell",
    ".bat": "Batch",
    ".ps1": "PowerShell",
    ".xml": "XML",
}


def is_ignored_name(name: str) -> bool:
    """敏感/忽略文件名判断（.env* / 私钥 / 凭证 / 锁文件等）。"""
    lower = name.lower()
    if lower in IGNORED_EXACT_NAMES:
        return True
    if any(lower.startswith(p) for p in IGNORED_FILE_PREFIXES):
        return True
    return any(lower.endswith(s) for s in IGNORED_FILE_SUFFIXES)


def is_ignored_path(path: Path, root: Path | None = None) -> bool:
    """路径相对仓库根目录的任一段命中忽略目录，或文件名命中敏感规则。

    注意：必须相对 root 判断；若用绝对路径全段匹配，仓库恰好位于 data/build 等
    父目录下时会把所有文件误判为忽略。
    """
    p = Path(path)
    if root is not None:
        try:
            rel = p.resolve().relative_to(Path(root).resolve())
            parts = rel.parts
        except (ValueError, OSError):
            parts = (p.name,)
    elif p.is_absolute() or p.anchor:
        parts = (p.name,)
    else:
        parts = p.parts
    if any(part in IGNORED_DIRS for part in parts[:-1]):
        return True
    return is_ignored_name(parts[-1] if parts else p.name)


def allowed_repo_roots(settings=None) -> list[Path]:
    """解析允许扫描的根目录配置；留空默认用户主目录。"""
    settings = settings or get_settings()
    raw = (settings.repo_allowed_roots or "").strip() or str(Path.home())
    roots: list[Path] = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            roots.append(Path(part).expanduser().resolve())
    return roots


def ensure_allowed_repo_path(path: str | Path) -> Path:
    """校验仓库路径存在、是目录且位于允许扫描的根目录内，返回解析后的路径。"""
    p = Path(path).expanduser()
    if not p.exists():
        raise ValueError(f"仓库路径不存在：{p}")
    if not p.is_dir():
        raise ValueError(f"路径不是目录：{p}")
    resolved = p.resolve()
    roots = allowed_repo_roots()
    if not any(resolved == r or resolved.is_relative_to(r) for r in roots):
        raise ValueError("仓库路径不在允许扫描的目录范围内（请配置 REPO_ALLOWED_ROOTS）")
    return resolved


def _language_for(path: Path) -> str:
    ext = path.suffix.lower()
    return LANGUAGE_BY_EXT.get(ext, ext.lstrip(".").upper() or "Other")


def _looks_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]


def _run_git(root: Path, args: list[str]) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


def git_info(path: str | Path) -> dict[str, Any]:
    """读取本地 Git 元信息；非 Git 仓库或缺少 git 命令时返回空字段。

    合并为至多 3 次子进程调用（分支 / commit / 最近提交），避免重复探测。
    """
    root = Path(path).expanduser().resolve()
    branch = _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"])
    if not branch:
        return {"branch": "", "commit": "", "log": []}
    commit = _run_git(root, ["rev-parse", "HEAD"])
    log_text = _run_git(root, ["log", "--oneline", "-20"]) if commit else ""
    log = [line for line in log_text.splitlines() if line.strip()]
    return {"branch": branch, "commit": commit, "log": log}


def _read_readme(root: Path, max_chars: int) -> tuple[str, str, bool]:
    try:
        entries = list(root.iterdir())
    except OSError:
        return "", "", False
    candidates = sorted(
        (p for p in entries if p.is_file() and p.name.lower().startswith("readme")),
        key=lambda p: (p.suffix.lower() not in (".md", ".markdown", ".txt"), p.name.lower()),
    )
    for p in candidates:
        if is_ignored_name(p.name) or p.is_symlink():
            continue
        try:
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
            raw = p.read_bytes()
            if _looks_binary(raw):
                continue
            text = raw.decode("utf-8", errors="replace").strip()
        except OSError:
            continue
        truncated = len(text) > max_chars
        return text[:max_chars], p.name, truncated
    return "", "", False


def scan_repo(path: str | Path) -> dict[str, Any]:
    """扫描本地 Git 仓库，返回确定性快照（供图节点与证据校验使用）。"""
    root = ensure_allowed_repo_path(path)
    settings = get_settings()
    max_files = max(1, int(settings.repo_max_files))
    max_file_chars = max(1, int(settings.repo_max_file_chars))

    file_list: list[str] = []
    languages: dict[str, int] = {}
    skipped = {"ignored": 0, "binary": 0, "large": 0}
    truncated = False
    warnings: list[str] = []

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in IGNORED_DIRS and not (current / d).is_symlink()
        )
        for filename in sorted(filenames):
            fp = current / filename
            if fp.is_symlink():
                continue
            if is_ignored_name(filename):
                skipped["ignored"] += 1
                continue
            try:
                size = fp.stat().st_size
            except OSError:
                continue
            if size > MAX_FILE_BYTES:
                skipped["large"] += 1
                continue
            try:
                with fp.open("rb") as f:
                    head = f.read(8192)
            except OSError:
                continue
            if _looks_binary(head):
                skipped["binary"] += 1
                continue
            if len(file_list) >= max_files:
                truncated = True
                break
            rel = fp.relative_to(root).as_posix()
            file_list.append(rel)
            lang = _language_for(fp)
            languages[lang] = languages.get(lang, 0) + 1
        if truncated:
            break

    if truncated:
        warnings.append(f"文件数超过上限 {max_files}，已截断")
    if skipped["large"]:
        warnings.append(f"跳过超大文件 {skipped['large']} 个（>{MAX_FILE_BYTES} 字节）")
    if skipped["binary"]:
        warnings.append(f"跳过二进制文件 {skipped['binary']} 个")
    if skipped["ignored"]:
        warnings.append(f"跳过敏感/忽略文件 {skipped['ignored']} 个")

    readme, readme_path, readme_truncated = _read_readme(
        root, min(max_file_chars, README_SUMMARY_CHARS)
    )
    if readme_truncated:
        warnings.append("README 过长，摘要已截断")

    git = git_info(root)
    return {
        "root": str(root),
        "name": root.name,
        "files": len(file_list),
        "file_list": file_list,
        "languages": dict(sorted(languages.items(), key=lambda kv: (-kv[1], kv[0]))),
        "readme": readme,
        "readme_path": readme_path,
        "commit": git["commit"],
        "branch": git["branch"],
        "log": git["log"],
        "truncated": truncated,
        "warnings": warnings,
        "skipped": skipped,
        "max_file_chars": max_file_chars,
    }


def read_excerpt(path: str | Path, start_line: int = 1, max_chars: int | None = None,
                 root: str | Path | None = None) -> str:
    """返回带行号的文本摘录（行号从 1 开始），供 LLM 引用 path:line。

    忽略/敏感文件、二进制文件与超大文件拒绝读取；传入 root 时还会校验
    目标位于仓库根目录内，且忽略目录按相对路径判断。
    """
    p = Path(path).expanduser()
    if root is not None:
        try:
            p.resolve().relative_to(Path(root).expanduser().resolve())
        except (ValueError, OSError) as e:
            raise ValueError("拒绝读取仓库根目录之外的文件") from e
    if is_ignored_path(p, root=Path(root) if root is not None else None):
        raise ValueError("拒绝读取敏感或忽略的文件")
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"文件不存在：{p}")
    if p.is_symlink():
        raise ValueError("拒绝读取符号链接")
    if p.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("文件过大，拒绝读取")
    try:
        with p.open("rb") as f:
            head = f.read(8192)
    except OSError as e:
        raise OSError(f"读取文件失败：{p}") from e
    if _looks_binary(head):
        raise ValueError("二进制文件不支持摘录")

    settings = get_settings()
    hard_cap = max(1, int(settings.repo_max_file_chars))
    limit = hard_cap if max_chars is None else min(max(1, int(max_chars)), hard_cap)
    start = max(1, int(start_line or 1))

    # 流式逐行读取：只读需要展示的行，不把整个文件读入内存
    out: list[str] = []
    used = 0
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for idx, raw_line in enumerate(f, 1):
            if idx < start:
                continue
            line = raw_line.rstrip("\r\n")
            prefix = f"{idx:>4}: "
            piece = prefix + line
            sep = 1 if out else 0
            if used + sep + len(piece) > limit:
                remain = limit - used - sep
                if remain > len(prefix):
                    out.append(piece[:remain])
                break
            out.append(piece)
            used += sep + len(piece)
    return "\n".join(out)
