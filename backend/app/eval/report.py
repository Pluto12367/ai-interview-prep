"""评测报告：汇总结果为 Markdown，输出到 eval_reports/。"""

from datetime import datetime
from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parent.parent.parent.parent / "eval_reports"

_DIMS = {"prep": ["relevance", "granularity", "evidence"],
         "question": ["on_topic", "answer_quality"]}


def render_suite(name: str, results: list) -> str:
    lines = [f"## Suite: {name}\n"]
    dims = _DIMS.get(name, [])
    header = "| 用例 | 规则断言 | " + " | ".join(dims) + " | judge均分 |"
    sep = "|---|---|" + "---|" * len(dims) + "---|"
    lines += [header, sep]
    for res, _raw in results:
        rule = "✅" if res.rule_pass else f"❌ {'; '.join(res.rule_failures[:2])}"
        if res.error:
            rule = f"💥 {res.error[:40]}"
        scores = " | ".join(str(res.judge.get(d, "-")) for d in dims)
        avg = res.judge_avg if res.judge_avg is not None else "-"
        lines.append(f"| {res.case_id} {res.case_name} | {rule} | {scores} | {avg} |")

    issues = [(res.case_id, i) for res, _raw in results for i in res.judge_issues]
    if issues:
        lines.append("\n### judge 发现的问题\n")
        lines += [f"- **{cid}** {i}" for cid, i in issues]

    failed = [(res, raw) for res, raw in results if not res.passed]
    if failed:
        lines.append("\n### 失败用例详情\n")
        for res, raw in failed:
            lines.append(f"#### {res.case_id} {res.case_name}\n")
            for f in res.rule_failures:
                lines.append(f"- 规则失败：{f}")
            if raw:
                lines.append("\n<details><summary>原始输出</summary>\n")
                lines.append(f"```json\n{__import__('json').dumps(raw, ensure_ascii=False, indent=1)[:2000]}\n```")
                lines.append("\n</details>\n")
    return "\n".join(lines) + "\n"


def write_report(suites: dict[str, list]) -> Path:
    """suites: {suite_name: [(CaseResult, raw), ...]}，写文件并返回路径。"""
    now = datetime.now()
    lines = [f"# 评测报告 · {now.strftime('%Y-%m-%d %H:%M')}",
             f"> 生成自 AI 面试小助手评测集 · 规则断言 + LLM-as-judge", ""]
    for name, results in suites.items():
        passed = sum(1 for r, _ in results if r.passed)
        lines.append(f"- **{name}**: {passed}/{len(results)} 通过")
    lines.append("")
    for name, results in suites.items():
        lines.append(render_suite(name, results))
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / f"report_{now.strftime('%Y%m%d_%H%M%S')}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
