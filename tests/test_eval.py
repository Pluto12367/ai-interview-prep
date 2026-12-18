"""评测模块测试：用例集加载、fake 全链路跑通、报告生成。"""

from app.eval import report, runner


def test_case_files_load(fake_env):
    prep = runner.load_cases("prep_cases.jsonl")
    question = runner.load_cases("question_cases.jsonl")
    assert len(prep) >= 8 and len(question) >= 8
    ids = [c["id"] for c in prep]
    assert len(ids) == len(set(ids)), "用例 id 不能重复"
    # 每条用例必须带 JD 与简历
    assert all(c["jd"] and c["resume"] for c in prep)


def test_run_prep_suite_fake(fake_env):
    results = runner.run_suite("prep", limit=2)
    assert len(results) == 2
    for res, raw in results:
        assert res.error is None, f"{res.case_id} 执行失败: {res.error}"
        assert raw, "必须有原始输出供报告展示"
        assert isinstance(res.rule_pass, bool)


def test_run_question_suite_fake(fake_env):
    results = runner.run_suite("question", limit=2)
    assert len(results) == 2
    # fake 模式下 expect_rag=true 的用例若空库会规则失败——这是断言机制在工作
    res, _ = results[0]
    assert res.judge, "fake judge 必须返回分数"


def test_report_written(fake_env, tmp_path, monkeypatch):
    results = runner.run_suite("prep", limit=1)
    monkeypatch.setattr(report, "REPORTS_DIR", tmp_path)
    path = report.write_report({"prep": results})
    content = path.read_text(encoding="utf-8")
    assert "# 评测报告" in content
    assert "| 用例 |" in content, "必须有结果表格"
    assert results[0][0].case_id in content


def test_judge_failure_returns_empty_scores(fake_env, monkeypatch):
    """judge 调用失败或输出 schema 非法时只丢弃评分，不影响规则断言链路。"""
    from app.eval import judge

    class Boom:
        def chat_json(self, *args, **kwargs):
            raise RuntimeError("llm down")

    monkeypatch.setattr(judge, "_judge_llm", lambda: Boom())
    assert judge.judge_prep("jd", "resume", {"topics": [], "alignments": []}) == {}
    assert judge.judge_question("topic", False, [], []) == {}

    class BadSchema:
        def chat_json(self, *args, **kwargs):
            return {"scores": "not-a-dict"}

    monkeypatch.setattr(judge, "_judge_llm", lambda: BadSchema())
    assert judge.judge_prep("jd", "resume", {"topics": [], "alignments": []}) == {}
