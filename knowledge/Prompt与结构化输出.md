# Prompt 工程与结构化输出

## Function Calling

给模型声明工具的名称、描述、JSON Schema 参数，模型决定何时调用并生成参数。
要点：工具描述是给模型看的文档，要写清「什么时候用我」；
参数 schema 越严格模型生成越稳；工具报错要把错误信息返回给模型让它自行调整。

## 结构化输出

三种方案按可靠性排序：
1. 原生 JSON mode / response_format（DeepSeek、GLM 均支持 json_object）
2. Prompt 约束 + 解析重试：prompt 里给 schema，解析失败带着报错重试
3. 函数调用式强制输出 schema
工程实践：解析失败不重试超过 2 次，降级走兜底；JSON 里不要让模型输出多余文字。

## Prompt 设计原则

- 角色设定 + 任务描述 + 输出格式 + 少量示例（few-shot），按需增减
- 把硬约束（只输出 JSON）放在 system 首尾各强调一次
- 用分隔符隔开指令与用户输入，防注入
- 迭代方法：坏例本驱动——收集失败 case，针对性加规则或示例

## 温度与采样

抽取/分类/结构化任务 temperature 0-0.3；创作类 0.7+。
同一 prompt 多次运行结果不稳定时，先降温度再改 prompt。
