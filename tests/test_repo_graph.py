"""项目深挖子图测试（fake 模式）：结构、事件序列、on_events、evidence 路径校验。"""

import shutil
import subprocess
from pathlib import Path


def _make_repo(root: Path, with_git: bool = False) -> Path:
    (root / "backend" / "app").mkdir(parents=True)
    (root / "README.md").write_text("# Demo Project\n\n一个用于测试的项目深挖示例。", encoding="utf-8")
    (root / "backend" / "app" / "main.py").write_text(
        "def main():\n    return 'hello'\n", encoding="utf-8")
    (root / "backend" / "app" / "service.py").write_text(
        "def process(x):\n    return x * 2\n", encoding="utf-8")
    if with_git and shutil.which("git"):
        try:
            subprocess.run(["git", "init", "-q"], cwd=root, check=True, timeout=10)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=root, check=True, timeout=10)
            subprocess.run(["git", "config", "user.name", "T"], cwd=root, check=True, timeout=10)
            subprocess.run(["git", "add", "."], cwd=root, check=True, timeout=10)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            pass
    return root


def test_run_repo_pack_structure_and_events(fake_env):
    from app.agents.repo_graph import run_repo_pack

    repo = _make_repo(fake_env / "repo", with_git=True)
    result, events = run_repo_pack(str(repo), "Agent 开发岗项目讲解")

    assert set(result.keys()) == {"meta", "project_map", "key_flow", "decisions", "cards"}
    meta = result["meta"]
    assert isinstance(meta["files"], int) and meta["files"] >= 3
    assert meta["languages"].get("Python", 0) >= 2
    assert "commit" in meta

    pm = result["project_map"]
    assert pm["summary"]
    assert 1 <= len(pm["modules"]) <= 12
    for m in pm["modules"]:
        assert {"name", "responsibility", "key_paths"} <= set(m.keys())

    kf = result["key_flow"]
    assert kf["name"]
    assert 1 <= len(kf["steps"]) <= 6
    assert all({"order", "title", "description", "evidence"} <= set(s.keys())
               for s in kf["steps"])
    assert all(isinstance(s["order"], int) for s in kf["steps"])
    assert result["decisions"], "设计决策不能为空"
    for d in result["decisions"]:
        assert {"decision", "rationale", "alternatives", "tradeoff", "evidence"} <= set(d.keys())
    assert len(result["cards"]) >= 1
    for c in result["cards"]:
        assert {"id", "category", "question", "followups", "answer_30s",
                "answer_2m", "evidence"} <= set(c.keys())
        assert isinstance(c["followups"], list)

    # 节点事件按图顺序出现，且每个节点都有开始/完成
    nodes = [e["node"] for e in events]
    order = ["scan", "plan_modules", "map_modules", "key_flow",
             "design_decisions", "interview_cards"]
    first_pos = [nodes.index(n) for n in order]
    assert first_pos == sorted(first_pos)
    assert nodes.count("scan") == 2
    assert nodes.count("plan_modules") == 2
    assert nodes.count("key_flow") == 2
    assert nodes.count("design_decisions") == 2
    assert nodes.count("interview_cards") == 2
    # map_modules 逐模块进度：至少节点开始 + 模块开始/完成 + 总完成
    n_modules = len(pm["modules"])
    assert nodes.count("map_modules") == 2 + 2 * n_modules
    assert any("正在分析模块 1/" in e["message"] for e in events)


def test_run_repo_pack_streams_events_via_callback(fake_env):
    from app.agents.repo_graph import run_repo_pack

    repo = _make_repo(fake_env / "repo_cb")
    batches: list[list] = []
    result, events = run_repo_pack(str(repo), "通用讲解", on_events=batches.append)
    assert len(batches) == 6, f"六个节点应各回调一次，实际 {len(batches)}"
    flat = [e for b in batches for e in b]
    assert flat == events


def test_run_repo_pack_live_callback_gets_each_event(fake_env):
    """on_live：节点内部每产生一条事件立即回调（路由实时逐模块进度依赖此）。"""
    from app.agents.repo_graph import run_repo_pack

    repo = _make_repo(fake_env / "repo_live")
    live: list[dict] = []
    result, events = run_repo_pack(str(repo), on_live=lambda evs: live.extend(evs))
    assert live == events
    assert any(e["node"] == "map_modules" and "正在分析模块 1/" in e["message"]
               for e in live)


def test_evidence_path_validation_marks_unverified(fake_env, monkeypatch):
    from app.agents.repo_graph import run_repo_pack
    from app.llm.client import FakeClient

    repo = _make_repo(fake_env / "repo_ev")

    def _bad_key_flow(self, user: str) -> dict:
        return {
            "name": "链路",
            "steps": [
                {"order": 1, "title": "真实路径",
                 "description": "d",
                 "evidence": [{"path": "README.md", "line": 1}]},
                {"order": 2, "title": "伪造路径",
                 "description": "d",
                 "evidence": [{"path": "not/exist.py", "line": 9}]},
            ],
        }

    monkeypatch.setattr(FakeClient, "_fake_repo_key_flow", _bad_key_flow)
    result, _ = run_repo_pack(str(repo))
    steps = result["key_flow"]["steps"]
    assert "unverified" not in steps[0]["evidence"][0]
    assert steps[1]["evidence"][0]["unverified"] is True


def test_evidence_validation_all_sections(fake_env, monkeypatch):
    from app.agents.repo_graph import run_repo_pack
    from app.llm.client import FakeClient

    repo = _make_repo(fake_env / "repo_bad")

    def _bad_decisions(self, user: str) -> dict:
        return {"decisions": [{"decision": "d", "rationale": "r", "alternatives": "a",
                               "tradeoff": "t",
                               "evidence": [{"path": ".env"}, {"path": "README.md"}]}]}

    def _bad_cards(self, user: str) -> dict:
        return {"cards": [{"id": "c1", "category": "x", "question": "q",
                           "followups": ["f"], "answer_30s": "a", "answer_2m": "b",
                           "evidence": [{"path": "ghost.py", "line": 3}]}]}

    monkeypatch.setattr(FakeClient, "_fake_repo_design_decisions", _bad_decisions)
    monkeypatch.setattr(FakeClient, "_fake_repo_interview_cards", _bad_cards)
    result, _ = run_repo_pack(str(repo))
    ev = result["decisions"][0]["evidence"]
    assert ev[0]["unverified"] is True
    assert "unverified" not in ev[1]
    assert result["cards"][0]["evidence"][0]["unverified"] is True


def test_evidence_line_range_validated(fake_env, monkeypatch):
    """行号超出文件实际行数、为 0 或非整数时同样标记 unverified。"""
    from app.agents.repo_graph import run_repo_pack
    from app.llm.client import FakeClient

    repo = _make_repo(fake_env / "repo_line")

    def _flow(self, user: str) -> dict:
        return {
            "name": "链路",
            "steps": [
                {"order": 1, "title": "合法行号", "description": "d",
                 "evidence": [{"path": "README.md", "line": 1}]},
                {"order": 2, "title": "越界行号", "description": "d",
                 "evidence": [{"path": "README.md", "line": 999}]},
                {"order": 3, "title": "非法行号", "description": "d",
                 "evidence": [{"path": "README.md", "line": 0},
                              {"path": "README.md", "line": -5}]},
            ],
        }

    monkeypatch.setattr(FakeClient, "_fake_repo_key_flow", _flow)
    result, _ = run_repo_pack(str(repo))
    steps = result["key_flow"]["steps"]
    assert "unverified" not in steps[0]["evidence"][0]
    assert steps[1]["evidence"][0]["unverified"] is True
    assert all(e["unverified"] for e in steps[2]["evidence"])


def test_excerpts_read_once_per_run(fake_env, monkeypatch):
    """三个下游节点共享摘录缓存：同一文件在单次运行内只读一次。"""
    import app.agents.repo_graph as rg
    from app.agents.repo_graph import run_repo_pack

    calls: list[str] = []
    original = rg.read_excerpt

    def counting(path, *args, **kwargs):
        calls.append(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(rg, "read_excerpt", counting)
    repo = _make_repo(fake_env / "repo_cache")
    run_repo_pack(str(repo))
    assert calls, "应至少读取过一次摘录"
    assert len(calls) == len(set(calls)), f"同一文件被重复读取: {calls}"
