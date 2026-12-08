# Deep Research & Data Analysis Multi-Agent 架构设计文档

网页工作台的启动方式、API 和事件边界见 [web-workspace.md](web-workspace.md)。

## 1. 核心角色阵容（7 个节点）

1. **Clarifier（需求澄清官）**：判断提问是否过于宽泛，若需聚焦则触发 HITL 暂停反问 2~3 个关键问题；若已清晰则直接跳过。
2. **Planner（规划师）**：结合澄清后的目标与上传文件元数据，拆解报告大纲与可执行子任务（`web` / `rag` / `data_analysis`），触发 HITL 人工审批确认。
3. **Web Research Agent（外部联网调研员）**：独立子图，负责检索公开实时信息并提炼带 URL 溯源的 `EvidenceNote`。
4. **RAG Research Agent（内部知识库研究员）**：独立子图，负责混合检索私有 PDF/Markdown 文档并提炼带页码溯源的 `EvidenceNote`。
5. **Data Analyst Agent（数据分析师）**：独立子图，内置「写代码 → 沙箱执行 → 报错自愈（上限 3 次）」小闭环，输出精确统计结论与图表路径。
6. **Critic（审稿人 / 事实核查官）**：校验覆盖度与事实支撑，若发现关键缺口且未达 `max_revisions` 上限，仅针对缺口生成 `missing_tasks` 定向补查。
7. **Writer（主笔）+ Verifier（确定性引用校验）**：综合所有 `EvidenceNote` 生成带 `[source_id]` 溯源与图表的报告，并由纯 Python 规则拦截伪造引用与无效图表路径。

## 2. 主图流转拓扑

```mermaid
flowchart TD
    S0["preprocessor (文件预处理)"] --> CL["clarifier (需求澄清 + HITL #1)"]
    CL --> PL["planner (大纲规划)"]
    PL --> PA["plan_approval (人工确认大纲 + HITL #2)"]
    PA -- "修改大纲" --> PL
    PA -- "确认执行" --> D["Send 动态并行分发"]
    D --> W["web_researcher (子图)"]
    D --> R["rag_researcher (子图)"]
    D --> A["data_analyst (子图)"]
    W --> CR["critic (覆盖度与事实核验)"]
    R --> CR
    A --> CR
    CR -- "有缺口 且 revision_count < max_revisions" --> D
    CR -- "通过 或 达上限" --> WR["writer (撰写带引用研报)"]
    WR --> VF["verifier (纯Python引用与图表校验)"]
    VF --> END["输出最终研报"]
```

## 3. 分层目录规范

- `core/`：基础配置、Pydantic 数据卡片、LLM 工厂（零业务耦合）
- `prompts/`：各节点提示词模板（与逻辑代码分离）
- `services/`：搜索、RAG、沙箱、文件加载等能力接口与实现（不依赖 LangGraph）
- `memory/`：Checkpointer 持久化封装（M1 SqliteSaver → M3 PostgresSaver + Store）
- `graph/`：LangGraph 状态定义、节点、专家子图、集中路由边与总装器
