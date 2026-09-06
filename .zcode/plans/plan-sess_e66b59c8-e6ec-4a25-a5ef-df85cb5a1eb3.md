# AI 面试小助手 · 优化轮计划（稳定性加固 + 评测闭环）

## 包一：稳定性加固（约 1 天，修审计发现的真问题）

### 1. LLM 客户端加固 — `backend/app/llm/client.py`
- OpenAI 客户端加 `timeout=60, max_retries=2`（现在默认 600s 超时，主模型挂起会阻塞 10 分钟才降级）
- `resp.choices[0].message.content` 判空：为 None 时抛 `LLMError` 走降级，而不是 `json.loads(None)` 抛 TypeError
- FakeClient 无匹配标记时改为 raise（现在静默返回 `{}`，prompt 标记丢了根本发现不了）

### 2. fake 模式解耦（脆弱字符串匹配 → 显式参数）— client.py + 各 agent
- `chat_json(system, user, temperature, task=None)` 增加 `task` 参数；FakeClient 按 `task` 分发，不再靠 system prompt 里的 `"jd_parse"` 等子串匹配（措辞一改就静默失效的隐患根除）
- 5 处调用点（prep_graph / question_graph / interview_graph）传入显式 task 名

### 3. 路由层参数校验（消灭裸 int() 的 500）— 三个 routers
- 所有 body 从裸 `dict` 换成 pydantic 模型：`CreateJD` / `CreateAnalysis` / `GenQuestions(topic, count: 1-5)` / `CreatePlan(analysis_id, days: 1-60)` / `StartInterview(topic, max_rounds: 1-10)` / `Answer(answer, force_end: bool = False)`
- **`__FORCE_END__` 哨兵改为显式 `force_end` 字段**——用户手输该字符串不再误触终止面试
- `study.py` 的 `gen_questions` 加 try/except 兜底（现在 LLM/Chroma 失败直接 500）
- 上传加固：文件大小上限 10MB、PDF 解析异常转 400、filename 做 basename 清洗

### 4. 面试路由修复 — `routers/interview.py`
- forceEnd 流程：**成功后才置 `status=finished`**（现在先置再调图，失败会话永久卡 finished 无报告）；删除 `if content == FORCE_END: content = FORCE_END` 恒等死代码

### 5. 后台任务收尾 — `routers/prep.py` + `main.py`
- 应用启动时把 DB 中遗留 `running` 状态的 analysis 置为 failed（防重启后前端无限轮询）
- 后台线程写库段套 try/except + 日志；删除 `_write_engine`，复用 `db.get_engine` 的 sessionmaker

### 6. 前端加固 — `backend/static/index.html`
- **刷新恢复**：`analysisId/resumeId` 写 localStorage，页面载入时若有 analysisId 则自动 poll 恢复结果（GET /api/analyses/{id} 本就幂等）——自用最大痛点
- 所有 fetch 补 `r.ok` 检查（poll 挂掉现在会静默卡死）
- 统一 `escapeHtml()` 再 innerHTML（现在 LLM 输出直插有 XSS）；「模拟面试」按钮改事件委托，删脆弱的内联 onclick
- `sendAnswer`/`btnGen` 提交期间禁用按钮 + try/finally 恢复（防双发 interrupt resume）
- `toggleTask` 只更新该行勾选样式，不再整页 `makePlan()` 重建（现在 delete 全部任务重建，连点互相覆盖）

### 7. 数据库与卫生 — `db.py`、`main.py`、`prep_graph.py`
- SQLite 启用 `PRAGMA foreign_keys=ON`；`Question.analysis_id`、`Analysis.jd_id/resume_id` 加索引
- CORS 从 `*` 收敛为 `http://127.0.0.1:8000`
- 删死代码：`prep_graph.STATUSES`、interview 返回的恒空 `"question"` 字段、状态文案三处重复收敛到一处

**包一验收**：fake 模式全链路冒烟（上传→分析→出题→计划→面试→force_end）+ 刷新页面状态恢复 + 传非数字 count 返回 422 而非 500。commit + push。

---

## 包二：评测闭环（约 1-2 天，命中 JD「评测经验」加分项）

### 目录结构
```
backend/app/eval/
  schemas.py    # EvalCase / EvalResult pydantic 模型
  judge.py      # LLM-as-judge（只评主观维度）
  runner.py     # 执行器：跑 prep_graph / question_graph + 规则断言 + judge 汇总
  report.py     # 生成 markdown 报告
tests/eval_cases/
  prep_cases.jsonl      # ~15 条 JD 评测用例
  question_cases.jsonl  # ~10 条出题评测用例
scripts/run_eval.py      # CLI：python scripts/run_eval.py --suite prep --limit 5
eval_reports/            # 报告输出目录（留一份样例报告在仓库展示）
```

### 评测集设计
**prep 用例**（JD → 考点拆解质量）：sample_jd + 3-4 个构造的不同方向 JD（Java 后端 / 数据分析 / 算法岗）+ 边界用例（超短 JD、中英混合）。
- 规则断言（代码判，不走 LLM，省钱且确定）：考点数量 5-12、`must_cover` 关键词命中（如 Agent JD 必须出 RAG 相关考点）、对齐 status 三色合法
- LLM judge 主观维度：考点是否真来自该 JD（相关性）、粒度是否可练习、简历对齐 evidence 是否有依据

**question 用例**（考点 → 出题质量）：显式包含「知识库外考点」用例——**把之前真实发生的「弱相关片段导致缝合题」bug 固化成回归用例**（考点 A + 仅命中弱相关片段时，题目必须仍紧扣 A）
- 规则断言：有参考答案、used_rag 与引用一致性
- LLM judge：题目紧扣度、答案可背诵性

### judge 设计
- 复用 LLMRouter，新 prompt 按 rubric 输出 JSON `{score: 1-10, issues: [...]}`
- **judge 模型与被评模型错开**（如出题用 DeepSeek、评审用 GLM），防自我偏好——本身就是面试谈资
- 成本控制：每条用例 1 次 judge 调用，`--limit` 支持小规模试跑

### fake 冒烟与报告
- runner 支持 fake 模式（验链路不断，不评质量，零成本）
- 报告：总分表 + 每用例得分/失败详情，输出 `eval_reports/report_YYYYMMDD_HHMM.md`
- README 增加评测章节（含样例报告摘录），面试可讲「自建评测集 + LLM-as-judge 回归」

**包二验收**：fake 模式跑通两套 suite；真实模型 `--suite prep --limit 5` 产出报告（成本几分钱）；报告至少能暴露一个真实质量问题，证明评测有效。commit + push。

---

## 明确不做（本轮范围外）
- alembic 迁移（自用删库可接受）、SSE 流式、Docker、全面 pytest、历史分析列表 UI（下轮体验包）

## 实施顺序
1. 包一（稳定性）→ 冒烟验收 → commit/push
2. 包二 fake 解耦已在包一覆盖 → 评测骨架 → 评测集 → judge/runner/报告 → 真实小规模验证 → README → commit/push