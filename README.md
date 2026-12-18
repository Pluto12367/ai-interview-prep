# 🎯 AI 面试小助手

> 输入简历 + 目标岗位 JD → LangGraph Agent 拆解考点、三色标记掌握状态 → RAG 双路径出题 → 学习计划打卡 → 一键导出复习册

![CI](https://github.com/Pluto12367/ai-interview-prep/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent编排-1C3C3C)
![Chroma](https://img.shields.io/badge/Chroma-向量库-FF6F61)
![License](https://img.shields.io/badge/License-MIT-green)

一个端到端的求职备考 Agent 应用：把「备考」这件事实拆成多个 Agent 节点编排，每个节点产出结构化数据供下游消费——而不是一个聊天机器人套壳。本项目为作者本人秋招自用而建，功能全部来自真实备考需求。

An end-to-end interview-prep Agent app: parses your resume & target JD, decomposes exam topics with a coverage matrix, generates questions via a dual-path RAG pipeline, and builds a daily study plan.

## ✨ 核心功能

- **JD 考点拆解**：解析 JD 中的硬性要求与隐含信号，拆成 5-12 个可练习的考点，按考察概率排序
- **简历三色对齐**：逐考点对照简历标记 ✅已覆盖 / ⚠️需补强 / ❌盲区，附简历原文依据与备考建议——一眼看出该练什么
- **RAG 双路径出题**：考点命中本地知识库（相似度过阈值）则基于你的笔记出题并附引用；未命中则自由生成，并把好题回沉知识库，越用越准
- **模拟面试官**：针对单个考点，AI 面试官结合简历与知识库连续追问 2-3 轮，逐题即时评分，结束生成结构化评估报告（综合分/亮点/不足/建议）
- **项目深挖**：输入本地 Git 仓库路径，扫描代码结构 → 规划模块地图 → 逐模块分析 → 黄金链路 → 设计决策 → 面经卡片，证据路径与行号对照扫描快照校验（仅允许扫描 `REPO_ALLOWED_ROOTS` 内的目录，敏感文件强制忽略）
- **学习计划**：盲区优先、高频优先排序，均分到 N 天；可设目标面试日自动倒排压缩
- **错题本 + 间隔复习**：每题练完自评「会/模糊/不会」，非「会」自动安排间隔复习（不会 = 1/3/7 天梯度，模糊 = 2 天），复习任务带 🔁 标记出现在后续日期，重排计划不丢进度；自评「会」会自动撤销未来未完成的复习
- **Markdown 复习册导出**：考点清单 + 全部题目答案，手机可刷
- **工程可用性**：LLM 主备双通道自动降级（备用仅支持真实模型，禁止降级 fake）；fake 模式无 Key 也能全链路联调；可选 `API_TOKEN` 访问令牌；上传/后台任务/PDF 均有资源上限

## 🏗 架构

```
┌──────────────────────────────────────────────┐
│  前端（原生 HTML/JS，轮询进度）                 │
│  上传简历 → 粘贴JD → 考点看板 → 出题 →         │
│  模拟面试(聊天) → 打卡                         │
└──────────────────┬───────────────────────────┘
                   │ REST
┌──────────────────▼───────────────────────────┐
│  FastAPI                                      │
│  ┌────────────────────────────────────────┐  │
│  │ LangGraph 编排层                        │  │
│  │  备考图: JD解析 → 考点拆解 → 简历对齐    │  │
│  │  出题图: 知识库检索 → 双路径生成 → 回沉   │  │
│  │  面试图: 提问⇄作答循环(interrupt) → 评分 │  │
│  │  深挖图: 扫描→模块→链路→决策→面经卡片    │  │
│  └────────────────────────────────────────┘  │
│  LLM 接入层: OpenAI兼容协议 / 主备降级 / fake  │
└───────┬──────────────────────┬───────────────┘
        │                      │
  ┌─────▼─────┐        ┌──────▼───────┐
  │  SQLite   │        │ Chroma 向量库 │
  │ 简历/JD/   │        │ 知识笔记/生成 │
  │ 题目/打卡/ │        │ 题目(回沉)    │
  │ 面试报告   │        └──────────────┘
  └──────┬────┘
         │ checkpointer 持久化会话状态（data/graph.db）
  ┌──────▼──────┐
  │ 面试状态机   │
  │ (每轮中断/续)│
  └─────────────┘
        │
  LLM API（DeepSeek / GLM，embedding 走 GLM embedding-3）
```

## 🧠 设计亮点

1. **多子图编排而非单一大 Prompt**：备考图、出题图、面试图职责独立，节点间用共享 State 传递结构化 JSON。每步的输入输出可独立测试，失败可定位到具体节点，也方便单独迭代某个环节的 Prompt。
2. **模拟面试 = 带循环的交互状态机**：`提问(ask) → 候选人作答(interrupt 挂起) → 即时评估(judge) → 继续追问或收尾` 由条件边驱动；`interrupt()` + SqliteSaver checkpointer 实现 human-in-the-loop——每个问题抛出后会话状态落库（`data/graph.db`），服务重启、浏览器刷新都不丢，下一次作答从断点精确续跑。
3. **RAG 双路径 + 回沉机制**：检索分数过阈值走「基于知识库出题」（题目贴笔记、附引用），否则走「自由生成」并把生成的题回沉向量库——知识库随使用自动生长，缓解冷启动。
4. **按语义结构切块**：Markdown 笔记按二级标题切块，保留知识点的语义完整性，而非定长滑窗硬切。
5. **弱命中拦截**：RAG 命中阈值（默认 0.35，fake 联调可用 0.08）——低于阈值的弱相关片段会被拦截，避免「考点是A、题目问B」的缝合题。
6. **LLM 接入层抽象**：统一 OpenAI 兼容协议，主模型异常（网络/限流/Key 失效）自动降级备用真实模型（备用配成 fake 会被拒绝并告警，避免真实故障被假数据掩盖）；fake 模式返回确定性固定数据，无 Key 也能跑通全链路，方便开发与 CI。
7. **成本意识**：后台线程 + 轮询做异步分析；出题逐考点串行触发，进度可见且不放大并发成本；后台任务有并发上限，embedding 失败触发熔断并批量回沉。
8. **项目深挖安全边界**：只允许扫描 `REPO_ALLOWED_ROOTS` 内的目录，强制忽略 `.env*`/私钥/凭证/锁文件等敏感文件；返回与导出不暴露本机绝对路径；LLM 给出的证据路径与行号会对照扫描快照校验，越界标「未验证」。

## 🚀 快速开始

```bash
git clone https://github.com/Pluto12367/ai-interview-prep.git
cd ai-interview-prep
py -3.13 -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # 需要完全可复现环境时用 requirements.lock
copy .env.example .env      # 填入 GLM_API_KEY / DEEPSEEK_API_KEY；或先用 fake 模式联调

cd backend
..\.venv\Scripts\python -m app.kb.ingest ../knowledge   # 知识库入库
..\.venv\Scripts\python -m uvicorn app.main:app --reload
```

打开 http://127.0.0.1:8000 ，上传 `samples/sample_resume.pdf`、粘贴 `samples/sample_jd.md` 中的 JD 全文，即可体验完整流程。

> fake 模式（无需任何 Key）：`.env` 中设 `LLM_PROVIDER=fake`、`LLM_FALLBACK_PROVIDER=`（留空）、`EMBEDDING_PROVIDER=fake`、`RAG_HIT_THRESHOLD=0.08`。
>
> 可选配置：`API_TOKEN=xxx` 开启访问令牌（首次打开 `http://127.0.0.1:8000/?token=xxx` 会自动保存到浏览器）；`REPO_ALLOWED_ROOTS=D:/code,E:/work` 指定项目深挖允许扫描的根目录（默认用户主目录）。

## 📁 项目结构

```
backend/
  app/
    config.py            # pydantic-settings 配置
    constants.py         # 状态枚举与展示文案（前后端共用口径）
    db.py                # SQLAlchemy 模型（简历/JD/分析/题目/打卡/面试/项目深挖）
    llm/client.py        # LLM 接入层：主备降级 + fake 模式
    kb/
      store.py           # Chroma 封装 + embedding 抽象 + 熔断
      ingest.py          # Markdown 按二级标题切块入库（代码块保护/内容寻址 ID）/ 生成题回沉
    agents/
      prompts.py         # 全部 Prompt（带任务标记，fake 模式依赖）
      prep_graph.py      # 备考子图：JD解析→考点拆解→简历对齐
      question_graph.py  # 出题子图：检索→双路径生成→回沉
      interview_graph.py # 面试子图：提问⇄作答(interrupt)→逐轮评分→综合报告
      repo_graph.py      # 项目深挖子图：扫描→模块→链路→决策→面经卡片
    routers/             # prep / study / interview / repo 四组 REST API
    services/            # repo_scanner（仓库扫描）、job_runner（后台任务注册表）、
                         # pdf_parser、validation（日期校验）
    eval/                # 评测：schemas / runner（规则断言）/ judge（LLM-as-judge）/ report
    static/index.html    # 前端页面（备考 / 项目深挖两个页签）
knowledge/               # 种子知识笔记（RAG/Agent/Prompt/评测）
samples/                 # 示例简历 PDF + 示例 JD
scripts/                 # smoke_test.py 冒烟 / run_eval.py 评测 / 示例简历生成
tests/eval_cases/        # 评测集（JSONL，含边界与回归用例）
eval_reports/            # 评测报告输出（保留真实样例）
pyproject.toml           # ruff 规则配置
.github/workflows/ci.yml # CI：ruff + pytest + 评测门禁
```

## 📚 知识库冷启动

三源汇入，边用边长：

1. **种子笔记**（`knowledge/`）：RAG、Agent 与 LangGraph、Prompt 与结构化输出、LLM 工程与评测
2. **个人沉淀**：把自己的实习笔记 / 面经整理成 Markdown 放进目录，一条命令入库
3. **Agent 回沉**：出题图自由生成的题目自动写回向量库

```bash
cd backend && ..\.venv\Scripts\python -m app.kb.ingest ../knowledge
```

## 🔌 API 一览

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | /api/resumes | 上传 PDF 简历（≤10MB / ≤50 页），返回 id 与提取字数 |
| GET | /api/resumes | 简历列表 |
| POST | /api/jds | 创建 JD |
| POST | /api/analyses | 触发备考分析（后台异步执行，并发受限） |
| GET | /api/analyses | 历史备考记录列表（倒序，最多 50 条） |
| GET | /api/analyses/{id} | 轮询进度与结果 |
| GET | /api/analyses/{id}/questions | 该分析的题目列表 |
| POST | /api/analyses/{id}/questions | 对单考点出题（RAG 双路径） |
| POST | /api/analyses/{id}/interviews | 针对某考点发起模拟面试，返回首问 |
| POST | /api/interviews/{id}/answer | 提交作答（`force_end: true` 提前结束评分，此时 answer 可为空） |
| GET | /api/interviews/{id} | 会话快照（对话/逐轮评分/报告） |
| DELETE | /api/interviews/{id} | 删除面试（DB 记录与 checkpointer 会话状态一并清理） |
| GET | /api/analyses/{id}/interviews | 该分析的面试历史列表 |
| POST | /api/plan | 生成学习计划（盲区优先、高频优先；`interview_date` 可选，设置后自动倒排压缩） |
| GET | /api/analyses/{id}/plan | 按天查看计划（含 🔁 复习任务与自评结果） |
| POST | /api/tasks/{id}/toggle | 打卡/取消 |
| POST | /api/tasks/{id}/mastery | 自评掌握度（known/fuzzy/unknown），非「会」自动排间隔复习，「会」撤销未来未完成复习 |
| GET | /api/analyses/{id}/export | 导出 Markdown 复习册 |
| POST | /api/repos | 触发项目深挖（本地仓库路径，需在 `REPO_ALLOWED_ROOTS` 内） |
| GET | /api/repos | 项目深挖历史列表（不返回本机绝对路径） |
| GET | /api/repos/{id} | 轮询进度与面试包结果 |
| GET | /api/repos/{id}/export | 导出项目面试包 Markdown |
| DELETE | /api/repos/{id} | 删除项目深挖记录 |
| GET | /api/kb/status | 知识库片段数 |

> 配置 `API_TOKEN` 后，所有 `/api/*` 请求需携带 `X-API-Token: <token>`（或 `Authorization: Bearer <token>`，导出链接可用 `?token=<token>`）。

## 🧪 评测闭环（规则断言 + LLM-as-judge）

改 Prompt 不能靠肉眼。项目自带评测集与回归脚本：

- **规则断言**（确定性、零成本）：考点数量区间、必备关键词覆盖（如 Agent JD 必须拆出 RAG 相关考点）、对齐 status 合法性、题目/答案非空、RAG 命中与期望路径一致性
- **LLM-as-judge**（主观维度）：考点相关性 / 粒度可练习性 / 对齐依据真实性 / 题目紧扣度 / 答案可背诵性，按 rubric 打 1-10 分；judge 模型可与被评模型错开（`EVAL_JUDGE_PROVIDER`）防自我偏好
- 评测集见 `tests/eval_cases/*.jsonl`，含边界用例（超短 JD、英文 JD）与回归用例（「弱相关片段导致缝合题」的真实 bug 已固化为 q-006）
- **CI 门禁**：`ruff check` + `pytest` + 评测门禁（fake 模式入库 `knowledge/` 后跑 question 套件前 4 条）；`run_eval.py` 有规则失败或异常时退出码为 1

```bash
# fake 冒烟（零成本，验链路）
# 真实评测（GLM 链路 + GLM judge，10 条 prep ≈ 40 次调用，免费额度内）
EVAL_JUDGE_PROVIDER=glm .venv/Scripts/python scripts/run_eval.py --suite prep --limit 10
```

报告输出到 `eval_reports/`（仓库内保留一份真实样例）。样例报告曾直接暴露真实问题：
embedding 余额耗尽 → 4 条 `expect_rag=true` 用例规则失败，精准定位到「知识库检索不可用」而非出题质量。

## 🧯 测试策略

三层防护，全部零 API 成本：

1. **pytest 单测/集成**（`tests/`，90 例，CI 强制执行；CI 另跑 ruff 与评测门禁）：LangGraph 图逻辑（面试循环收敛、FORCE_END、哨兵不误触、transcript 不重复累积、作答中途失败断点恢复、并发面试不串行、force_end 断点恢复——每个用例对应一个真实踩过的坑）、LLM 降级链路与输出 schema 校验、API 校验与全链路、仓库扫描安全边界/路径白名单/证据行号校验、知识库熔断与入库、评测模块、前端静态检查（script 配对 + JS 语法 + 转义与轮询守卫）。
   ```bash
   python -m pip install -r requirements-dev.txt
   python -m pytest tests/ -q
   ruff check backend scripts tests
   ```
2. **端到端冒烟**（`scripts/smoke_test.py`，15 项断言）：对运行中的 fake 模式服务做真实 HTTP 验收。
   ```bash
   cd backend
   LLM_PROVIDER=fake LLM_FALLBACK_PROVIDER= EMBEDDING_PROVIDER=fake \
   CHROMA_DIR=./data/chroma_fake RAG_HIT_THRESHOLD=0.08 \
   DATABASE_URL="sqlite:///绝对路径/data/smoke.db" \
   ../.venv/Scripts/python -m uvicorn app.main:app --port 8001
   # 另开终端
   .venv/Scripts/python scripts/smoke_test.py
   ```
3. **评测回归**（见下节）：守 Prompt 质量。

## 🗺 Roadmap

- [x] JD 考点拆解与简历三色对齐
- [x] RAG 双路径出题 + 生成题回沉
- [x] 学习计划打卡 / Markdown 复习册导出
- [x] 模拟面试官：LangGraph 循环状态机 + interrupt 多轮追问 + 结构化评分报告
- [x] 评测闭环：规则断言 + LLM-as-judge 回归（judge/被评模型可错开）
- [x] pytest 测试套件 + GitHub Actions CI（fake 模式，零成本）
- [x] 历史备考记录载入 / 面试记录回看与续答
- [x] 错题本与间隔复习（自评驱动 1/3/7 天梯度）、面试日期倒排计划
- [x] 项目深挖：本地 Git 仓库 → 模块地图 / 黄金链路 / 设计决策 / 面经卡片（路径白名单 + 证据校验）
- [ ] Docker 一键部署
- [ ] 面试复盘诊断：真实面试问答 → 薄弱点定位 → 定向补练
- [ ] SSE 流式输出

## 📄 License

[MIT](LICENSE)
