"""项目深挖子图：scan -> plan_modules -> map_modules -> key_flow
-> design_decisions -> interview_cards。

scan 为确定性节点（仓库扫描）；其余节点经 ask_json(task=...) 调用 LLM。
events 用 operator.add reducer 累积，run_repo_pack 用 stream(updates) 逐节点
回调 on_events——与 prep_graph 一致，前端轮询看到的是真进度。
所有 evidence 的 path 在代码层对照扫描快照校验，不在快照中的标 unverified: true。
"""

from __future__ import annotations

import logging
import operator
from contextvars import ContextVar
from pathlib import Path
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from ..config import get_settings
from ..llm import LLMError, ask_json
from ..services.repo_scanner import read_excerpt, scan_repo
from . import prompts

logger = logging.getLogger(__name__)

# 节点内部实时进度回调（路由用它把逐模块进度立刻推送到轮询缓存）；
# 不设置时事件仍随节点 updates 在节点结束时一次性返回，on_events 语义不变。
_LIVE_SINK: ContextVar[Callable[[dict[str, Any]], None] | None] = ContextVar(
    "repo_live_sink", default=None
)
# 单次 run_repo_pack 内的文件读取/行数缓存：多个节点复用同一批摘录，避免重复读盘。
_RUN_CACHE: ContextVar[dict[str, Any] | None] = ContextVar("repo_run_cache", default=None)


def _run_cache() -> dict[str, Any]:
    cache = _RUN_CACHE.get()
    if cache is None:
        cache = {"excerpts": {}, "lines": {}}
        _RUN_CACHE.set(cache)
    return cache


def _emit(events: list[dict[str, Any]], event: dict[str, Any]) -> None:
    events.append(event)
    sink = _LIVE_SINK.get()
    if sink is not None:
        sink(event)


class RepoState(TypedDict):
    repo_path: str
    goal: str
    snapshot: dict[str, Any]
    project_map: dict[str, Any]
    module_cards: list[dict[str, Any]]
    key_flow: dict[str, Any]
    decisions: list[dict[str, Any]]
    cards: list[dict[str, Any]]
    events: Annotated[list[dict[str, Any]], operator.add]
    error: str | None


def _ask_json(system: str, user: str, task: str) -> dict:
    """调用 ask_json；真实模型偶发非法 JSON 时重试一次，仍失败向上抛。"""
    last_err: LLMError | None = None
    for attempt in (1, 2):
        try:
            return ask_json(system, user, task=task)
        except LLMError as e:
            last_err = e
            logger.warning("repo task=%s 第 %d 次调用失败: %s", task, attempt, str(e)[:200])
    raise RuntimeError(str(last_err)) from last_err


def _norm_rel(path: Any) -> str:
    p = str(path or "").strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def _file_set(snapshot: dict[str, Any]) -> set[str]:
    return {_norm_rel(p) for p in snapshot.get("file_list", [])}


def _line_count(root: Path, rel: str, cache: dict[str, int | None]) -> int | None:
    """统计仓库内某文件的物理行数（流式逐行计数，不整文件读入）。"""
    if rel in cache:
        return cache[rel]
    count: int | None = None
    try:
        with (root / rel).open("r", encoding="utf-8", errors="replace") as f:
            count = sum(1 for _ in f)
    except OSError:
        count = None
    cache[rel] = count
    return count


def _validate_evidence(snapshot: dict[str, Any], evidence: list | None,
                       line_cache: dict[str, int | None] | None = None) -> None:
    """校验 evidence：path 必须来自扫描快照，line 必须落在文件真实行号范围内。

    任一不满足即标 unverified: true，前端与导出会显式标注「未验证」。
    """
    files = _file_set(snapshot)
    root_text = snapshot.get("root", "")
    root = Path(root_text) if root_text else None
    cache = line_cache if line_cache is not None else {}
    root_rel = _norm_rel(root_text).rstrip("/")
    for item in evidence or []:
        if not isinstance(item, dict):
            continue
        rel = _norm_rel(item.get("path", ""))
        if root_rel and rel.startswith(root_rel + "/"):
            rel = rel[len(root_rel) + 1:]
        if not rel or rel not in files:
            item["unverified"] = True
            continue
        line = item.get("line")
        if line is None:
            continue
        if isinstance(line, bool) or not isinstance(line, int) or line < 1:
            item["unverified"] = True
            continue
        if root is None:
            continue
        total = _line_count(root, rel, cache)
        if total is None or line > total:
            item["unverified"] = True


def _file_list_text(snapshot: dict[str, Any], limit: int = 300, max_chars: int = 12000) -> str:
    all_files = snapshot.get("file_list", [])
    lines: list[str] = []
    used = 0
    for rel in all_files[:limit]:
        line = f"- {rel}"
        if used + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    if len(all_files) > len(lines):
        lines.append(f"...（其余 {len(all_files) - len(lines)} 个文件省略）")
    return "\n".join(lines)


def _truncate_excerpt(text: str, limit: int) -> str:
    """按整行截断已带行号的摘录，尽量保持行完整。"""
    if limit <= 0 or len(text) <= limit:
        return text
    out: list[str] = []
    used = 0
    for line in text.splitlines():
        sep = 1 if out else 0
        if used + sep + len(line) > limit:
            break
        out.append(line)
        used += sep + len(line)
    if not out:
        return text[:limit]
    return "\n".join(out)


def _read_excerpt_cached(snapshot: dict[str, Any], rel: str, max_chars: int) -> str:
    """同一轮运行内按相对路径缓存完整摘录（hard cap），小窗口需求直接按行截断。"""
    cache = _run_cache()["excerpts"]
    hard_cap = max(1, int(get_settings().repo_max_file_chars))
    if rel not in cache:
        root = Path(snapshot.get("root", ""))
        try:
            cache[rel] = read_excerpt(root / rel, 1, hard_cap, root=root)
        except (OSError, ValueError):
            cache[rel] = ""
    text = cache[rel]
    if not text or max_chars >= hard_cap:
        return text
    return _truncate_excerpt(text, max_chars)


def _candidate_paths(snapshot: dict[str, Any], project_map: dict[str, Any],
                     limit: int = 12) -> list[str]:
    """模块关键路径优先、其余文件补齐的候选摘录路径列表（去重保序）。"""
    paths: list[str] = []
    seen: set[str] = set()
    for m in project_map.get("modules", []) or []:
        for p in m.get("key_paths", []) or []:
            rel = _norm_rel(p)
            if rel and rel not in seen:
                seen.add(rel)
                paths.append(rel)
    for rel in snapshot.get("file_list", []):
        if rel not in seen:
            seen.add(rel)
            paths.append(rel)
        if len(paths) >= limit:
            break
    return paths[:limit]


def _project_context(state: RepoState, *, include_flow: bool = False,
                     include_decisions: bool = False,
                     max_files: int = 6, max_chars: int = 2500) -> str:
    """key_flow / design_decisions / interview_cards 三个节点共用的上下文拼装。"""
    snap = state["snapshot"]
    project_map = state["project_map"]
    parts = [
        f"面试目标方向：{state.get('goal') or '通用技术面试讲解'}",
        f"项目地图摘要：{project_map.get('summary', '')}",
        f"模块列表：\n{_module_lines(project_map)}",
        f"模块分析：\n{_module_card_lines(state['module_cards'])}",
    ]
    if include_flow:
        parts.append(f"黄金链路：\n{_flow_lines(state['key_flow'])}")
    if include_decisions:
        parts.append(f"设计决策：\n{_decision_lines(state['decisions'])}")
    paths = _candidate_paths(snap, project_map)
    excerpts = _collect_excerpts(snap, paths, max_files=max_files, max_chars_each=max_chars)
    parts.append(f"仓库文件列表（相对路径）：\n{_file_list_text(snap, limit=200)}")
    parts.append(f"关键代码摘录（带行号）：\n{excerpts}")
    return "\n\n".join(parts)


def _collect_excerpts(snapshot: dict[str, Any], paths: list[str],
                      max_files: int = 6, max_chars_each: int = 2500) -> str:
    files = _file_set(snapshot)
    seen: set[str] = set()
    parts: list[str] = []
    for rel_raw in paths:
        rel = _norm_rel(rel_raw)
        if not rel or rel in seen or rel not in files:
            continue
        seen.add(rel)
        text = _read_excerpt_cached(snapshot, rel, max_chars_each)
        if text:
            parts.append(f"=== 文件 {rel} ===\n{text}")
        if len(seen) >= max_files:
            break
    return "\n\n".join(parts) if parts else "（无可用代码摘录）"


def _module_lines(project_map: dict[str, Any]) -> str:
    lines = []
    for i, m in enumerate(project_map.get("modules", []), 1):
        paths = ", ".join(m.get("key_paths", []) or [])
        lines.append(f"{i}. {m.get('name', '')}：{m.get('responsibility', '')}"
                     f"（关键路径：{paths or '无'}）")
    return "\n".join(lines) or "（无模块信息）"


def _module_card_lines(module_cards: list[dict[str, Any]]) -> str:
    lines = []
    for c in module_cards:
        points = "；".join(c.get("key_points", []) or [])
        lines.append(f"- {c.get('module', '')}：{c.get('summary', '')}（要点：{points}）")
    return "\n".join(lines) or "（无模块分析）"


def _decision_lines(decisions: list[dict[str, Any]]) -> str:
    lines = []
    for d in decisions:
        lines.append(f"- {d.get('decision', '')}：{d.get('rationale', '')}"
                     f"；备选：{d.get('alternatives', '')}；权衡：{d.get('tradeoff', '')}")
    return "\n".join(lines) or "（无设计决策）"


def _flow_lines(key_flow: dict[str, Any]) -> str:
    lines = [f"链路名：{key_flow.get('name', '')}"]
    for s in key_flow.get("steps", []):
        lines.append(f"{s.get('order', '')}. {s.get('title', '')}：{s.get('description', '')}")
    return "\n".join(lines)


def scan_node(state: RepoState) -> dict:
    events: list[dict[str, Any]] = []
    _emit(events, {"node": "scan", "message": "正在扫描本地仓库…"})
    snap = scan_repo(state["repo_path"])
    lang = "、".join(f"{k} {v}" for k, v in list(snap.get("languages", {}).items())[:4]) or "未知"
    _emit(events, {"node": "scan",
                   "message": f"扫描完成：{snap.get('files', 0)} 个文件（{lang}），"
                              f"分支 {snap.get('branch') or '无'}，"
                              f"commit {(snap.get('commit') or '无')[:8]}"})
    return {"snapshot": snap, "events": events}


def plan_modules_node(state: RepoState) -> dict:
    snap = state["snapshot"]
    goal = state.get("goal") or "通用技术面试讲解"
    limit = max(1, int(get_settings().repo_module_limit))
    readme = snap.get("readme", "") or "（无 README）"
    user = (
        f"面试目标方向：{goal}\n\n"
        f"仓库名称：{snap.get('name', '')}\n"
        f"文件总数：{snap.get('files', 0)}\n"
        f"语言统计：{snap.get('languages', {})}\n"
        f"README 摘要：\n{readme}\n\n"
        f"仓库文件列表（相对路径）：\n{_file_list_text(snap)}\n\n"
        f"模块数量上限：{limit}"
    )
    events: list[dict[str, Any]] = []
    _emit(events, {"node": "plan_modules", "message": "正在规划项目模块地图…"})
    out = _ask_json(prompts.REPO_PLAN_MODULES_SYSTEM, user, task="repo_plan_modules")
    modules = []
    for m in out.get("modules", [])[:limit]:
        modules.append({
            "name": m.get("name", ""),
            "responsibility": m.get("responsibility", ""),
            "key_paths": [str(p) for p in (m.get("key_paths") or [])],
        })
    project_map = {"summary": out.get("summary", ""), "modules": modules}
    _emit(events, {"node": "plan_modules", "message": f"模块地图完成：{len(modules)} 个模块"})
    return {"project_map": project_map, "events": events}


def map_modules_node(state: RepoState) -> dict:
    snap = state["snapshot"]
    modules = state["project_map"].get("modules", [])
    events: list[dict[str, Any]] = []
    _emit(events, {"node": "map_modules", "message": f"开始逐模块分析（共 {len(modules)} 个）…"})
    module_cards: list[dict[str, Any]] = []
    max_each = min(3000, max(1, int(get_settings().repo_max_file_chars)))
    files = _file_set(snap)
    for i, m in enumerate(modules, 1):
        name = m.get("name", f"模块{i}")
        _emit(events, {"node": "map_modules",
                       "message": f"正在分析模块 {i}/{len(modules)}：{name}…"})
        parts: list[str] = []
        for rel_raw in (m.get("key_paths") or [])[:3]:
            rel = _norm_rel(rel_raw)
            if rel not in files:
                continue
            text = _read_excerpt_cached(snap, rel, max_each)
            if text:
                parts.append(f"文件 {rel} 摘录：\n{text}")
        context = "\n\n".join(parts) if parts else "（未找到可读文件摘录，请基于模块职责概述）"
        user = (f"模块名：{name}\n职责：{m.get('responsibility', '')}\n\n"
                f"关键文件摘录：\n{context}")
        out = _ask_json(prompts.REPO_MODULE_ANALYZE_SYSTEM, user, task="repo_module_analyze")
        module_cards.append({
            "module": name,
            "summary": out.get("summary", ""),
            "key_points": out.get("key_points", []) or [],
        })
        _emit(events, {"node": "map_modules", "message": f"模块 {name} 分析完成"})
    _emit(events, {"node": "map_modules", "message": f"全部 {len(modules)} 个模块分析完成"})
    return {"module_cards": module_cards, "events": events}


def key_flow_node(state: RepoState) -> dict:
    snap = state["snapshot"]
    user = _project_context(state, max_files=6, max_chars=2500)
    line_cache = _run_cache()["lines"]
    events: list[dict[str, Any]] = []
    _emit(events, {"node": "key_flow", "message": "正在梳理项目黄金链路…"})
    out = _ask_json(prompts.REPO_KEY_FLOW_SYSTEM, user, task="repo_key_flow")
    steps = []
    for idx, s in enumerate(out.get("steps", []), 1):
        evidence = s.get("evidence", []) or []
        _validate_evidence(snap, evidence, line_cache)
        steps.append({
            "order": s.get("order", idx),
            "title": s.get("title", ""),
            "description": s.get("description", ""),
            "evidence": evidence,
        })
    steps.sort(key=lambda x: (x.get("order", 0),))
    key_flow = {"name": out.get("name", "项目核心链路"), "steps": steps}
    _emit(events, {"node": "key_flow",
                   "message": f"黄金链路完成：{key_flow['name']}（{len(steps)} 步）"})
    return {"key_flow": key_flow, "events": events}


def design_decisions_node(state: RepoState) -> dict:
    snap = state["snapshot"]
    user = _project_context(state, include_flow=True, max_files=5, max_chars=2000)
    line_cache = _run_cache()["lines"]
    events: list[dict[str, Any]] = []
    _emit(events, {"node": "design_decisions", "message": "正在提炼设计决策与权衡…"})
    out = _ask_json(prompts.REPO_DESIGN_DECISIONS_SYSTEM, user, task="repo_design_decisions")
    decisions = []
    for d in out.get("decisions", []):
        evidence = d.get("evidence", []) or []
        _validate_evidence(snap, evidence, line_cache)
        decisions.append({
            "decision": d.get("decision", ""),
            "rationale": d.get("rationale", ""),
            "alternatives": d.get("alternatives", ""),
            "tradeoff": d.get("tradeoff", ""),
            "evidence": evidence,
        })
    _emit(events, {"node": "design_decisions", "message": f"设计决策完成：{len(decisions)} 条"})
    return {"decisions": decisions, "events": events}


def interview_cards_node(state: RepoState) -> dict:
    snap = state["snapshot"]
    user = _project_context(state, include_flow=True, include_decisions=True,
                            max_files=3, max_chars=1200)
    line_cache = _run_cache()["lines"]
    events: list[dict[str, Any]] = []
    _emit(events, {"node": "interview_cards", "message": "正在生成面经卡片…"})
    out = _ask_json(prompts.REPO_INTERVIEW_CARDS_SYSTEM, user, task="repo_interview_cards")
    cards = []
    for idx, c in enumerate(out.get("cards", []), 1):
        evidence = c.get("evidence", []) or []
        _validate_evidence(snap, evidence, line_cache)
        cards.append({
            "id": str(c.get("id") or f"card-{idx}"),
            "category": c.get("category", ""),
            "question": c.get("question", ""),
            "followups": c.get("followups", []) or [],
            "answer_30s": c.get("answer_30s", ""),
            "answer_2m": c.get("answer_2m", ""),
            "evidence": evidence,
        })
    _emit(events, {"node": "interview_cards", "message": f"面经卡片完成：{len(cards)} 张"})
    return {"cards": cards, "events": events}


def build_repo_graph():
    graph = StateGraph(RepoState)
    graph.add_node("scan", scan_node)
    graph.add_node("plan_modules", plan_modules_node)
    graph.add_node("map_modules", map_modules_node)
    graph.add_node("key_flow", key_flow_node)
    graph.add_node("design_decisions", design_decisions_node)
    graph.add_node("interview_cards", interview_cards_node)
    graph.add_edge(START, "scan")
    graph.add_edge("scan", "plan_modules")
    graph.add_edge("plan_modules", "map_modules")
    graph.add_edge("map_modules", "key_flow")
    graph.add_edge("key_flow", "design_decisions")
    graph.add_edge("design_decisions", "interview_cards")
    graph.add_edge("interview_cards", END)
    return graph.compile()


repo_graph = build_repo_graph()


def run_repo_pack(repo_path: str, goal: str = "",
                  on_events: Callable[[list[dict[str, Any]]], None] | None = None,
                  on_live: Callable[[list[dict[str, Any]]], None] | None = None
                  ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """执行项目深挖图，返回 (面试包结果, 完整事件流)。

    on_events：按节点结束时回调一次（与 prep_graph 一致）；
    on_live：节点内部每产生一条进度事件就立即回调（路由用于实时逐模块进度）。
    """
    state: RepoState = {
        "repo_path": repo_path,
        "goal": goal or "",
        "snapshot": {},
        "project_map": {},
        "module_cards": [],
        "key_flow": {},
        "decisions": [],
        "cards": [],
        "events": [],
        "error": None,
    }
    final: dict[str, Any] = dict(state)
    sink = (lambda ev: on_live([ev])) if on_live else None
    token = _LIVE_SINK.set(sink)
    cache_token = _RUN_CACHE.set({"excerpts": {}, "lines": {}})
    try:
        for chunk in repo_graph.stream(state, stream_mode="updates"):
            for _node, updates in chunk.items():
                if not isinstance(updates, dict):
                    continue
                for k, v in updates.items():
                    if k == "events":
                        final["events"] = final.get("events", []) + list(v or [])
                    else:
                        final[k] = v
                if on_events and updates.get("events"):
                    on_events(updates["events"])
    finally:
        _LIVE_SINK.reset(token)
        _RUN_CACHE.reset(cache_token)

    snap = final.get("snapshot", {})
    result = {
        "meta": {
            "files": int(snap.get("files", 0)),
            "languages": snap.get("languages", {}),
            "commit": snap.get("commit", ""),
            "branch": snap.get("branch", ""),
        },
        "project_map": final.get("project_map", {}),
        "key_flow": final.get("key_flow", {}),
        "decisions": final.get("decisions", []),
        "cards": final.get("cards", []),
    }
    return result, final["events"]
