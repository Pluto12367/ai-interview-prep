# Agent 与 LangGraph

## LangGraph 核心概念

LangGraph 把 Agent 建模为状态图（StateGraph）：
- State：TypedDict 定义的共享状态，节点间传递数据
- Node：函数节点，接收 state、返回 state 增量
- Edge：固定边 / 条件边（conditional edge），条件边实现分支路由
- Checkpointer：状态持久化，支持中断恢复、时间旅行调试
与 LangChain AgentExecutor 相比：图结构显式可控、支持循环和人工介入（human-in-the-loop）。

## ReAct 模式

推理-行动循环：模型先思考（Reason），再决定调用工具（Act），拿到工具结果继续思考，
直到给出最终答案。实现要点：工具描述写清楚使用时机；工具返回结果要精炼；
给模型设置最大迭代轮数防止死循环。

## 多 Agent 编排

拆分原则：按职责拆（规划者/执行者/评审者），不是按功能堆。
常见拓扑：主管模式（supervisor 路由任务）、流水线模式、辩论模式。
子图（subgraph）用于封装独立流程，如「备考子图」「出题子图」各自独立成图再组合。

## Agent 状态管理与中断

长流程 Agent 必须做检查点：LangGraph 的 SqliteSaver/PostgresSaver 按 thread_id 存状态。
中断（interrupt）允许流程暂停等人工确认再继续，是生产级 Agent 的标配能力。
