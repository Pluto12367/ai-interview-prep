r"""评测 CLI：跑评测集并生成 Markdown 报告。

fake 冒烟（零成本，验链路）：
  cd backend
  LLM_PROVIDER=fake LLM_FALLBACK_PROVIDER=fake EMBEDDING_PROVIDER=fake \\
  CHROMA_DIR=./data/chroma_fake RAG_HIT_THRESHOLD=0.08 \\
  ../.venv/Scripts/python ../scripts/run_eval.py --suite all --limit 2

真实评测（judge 与被评模型建议错开）：
  ../.venv/Scripts/python ../scripts/run_eval.py --suite prep --limit 5
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.eval import report, runner  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="AI 面试小助手评测集")
    parser.add_argument("--suite", choices=["prep", "question", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="每套件最多跑几条（控成本）")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    suite_names = ["prep", "question"] if args.suite == "all" else [args.suite]
    suites: dict[str, list] = {}
    failed_cases = 0
    total_cases = 0
    for name in suite_names:
        print(f"\n=== 运行套件 {name} ===")
        results = runner.run_suite(name, limit=args.limit)
        suites[name] = results
        for res, _raw in results:
            total_cases += 1
            status = "💥异常" if res.error else ("✅" if res.rule_pass else "❌规则失败")
            if res.error or not res.rule_pass:
                failed_cases += 1
            print(f"  {status} {res.case_id} {res.case_name} "
                  f"judge均分={res.judge_avg if res.judge_avg is not None else '-'}")
        if not results:
            print("  （无结果）")

    path = report.write_report(suites)
    print(f"\n📄 报告已写入: {path}")
    print(f"共 {total_cases} 条用例，规则失败/异常 {failed_cases} 条")
    if failed_cases:
        print("❌ 评测未通过：存在规则断言失败或执行异常的用例")
        sys.exit(1)


if __name__ == "__main__":
    main()
