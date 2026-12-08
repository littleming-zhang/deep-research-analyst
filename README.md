# Deep Research Analyst

基于 **LangGraph + FastAPI + React** 构建的多 Agent 深度调研与数据分析系统。支持公网深度检索、私有文档混合检索（Hybrid RAG）、OS 内核级 Docker 沙箱数据分析与可视化，以及双阶段人工介入（HITL）审批，最终输出带强溯源引用与图表的可验证研报。

---

## 核心特性

- **多 Agent 编排与双 HITL 审批（LangGraph）**
  - **Clarifier（需求澄清）**：自动判断问题是否宽泛，必要时触发 HITL #1 追问聚焦。
  - **Planner（大纲与任务规划）**：拆解报告大纲与 `web` / `rag` / `data_analysis` 并行子任务，触发 HITL #2 人工审阅与编辑。
  - **Critic（覆盖度与事实复核）**：基于证据充分性做有界打回补查（`max_revisions` 硬上限防死循环）。
  - **Writer + Verifier（确定性引用校验）**：纯 Python 规则拦截伪造 `[source_id]` 与无效图表路径，支持有界审稿修订。
- **三大独立专家子图**
  - **Web Research Agent**：多 Query 双语规划、Tavily/DuckDuckGo 自动降级 + arXiv 垂直路由、权威域名与时间衰减加权、正文深度抓取与远程 PDF 解析、多跳追查。
  - **RAG Research Agent**：结构化 PDF 解析（双栏 XY-Cut、表格与跨页表头、章节路径追踪）、父子块 Small-to-Big、Qdrant + `jieba` BM25 混合检索 + RRF + Rerank、两级目录路由与多跳精读。
  - **Data Analyst Agent**：内置「生成代码 → 沙箱执行 → 报错自愈」闭环，基于 **Docker Warm Pool** 容器隔离（`--network=none`、`--read-only`、`--cap-drop=ALL`、非 root、`cgroups` 内存/CPU/PIDs 硬限 + AST 预检）。
- **本地 Web 研究工作台（FastAPI + React）**
  - 全局共享资料库（支持 PDF / Markdown / TXT / CSV / XLSX / XLS，内容指纹自动去重与跨任务复用）。
  - SSE 实时进度时间线、报告流式预览、任务取消 / 重试 / 删除、单次研究高级参数覆盖。
  - **可交互引用溯源抽屉**：点击报告正文中的 `[source_id]` 徽章直接查看原 URL、PDF 页码、原文摘录及沙箱执行的 Python 代码。
  - 内置全链路耗时、Token（含 Prompt 缓存命中率）与成本统计面板；支持导出 PDF 与 Markdown+图表 ZIP 包。
- **离线消融评测体系（`src/deep_research/eval/`）**
  - 支持对分块策略、混合检索与 Agentic 多跳策略进行隔离消融实验，并自动输出指标汇总与 Bad Case 对比报告。

---

## 架构概览

```mermaid
flowchart TD
    S0["preprocessor (文件预处理与RAG入库)"] --> CL["clarifier (需求澄清 + HITL #1)"]
    CL --> PL["planner (大纲与子任务规划)"]
    PL --> PA["plan_approval (人工审阅/编辑 + HITL #2)"]
    PA -- "修改大纲" --> PL
    PA -- "确认执行" --> D["Send 动态并行分发"]
    D --> W["web_researcher (联网调研子图)"]
    D --> R["rag_researcher (私有文档RAG子图)"]
    D --> A["data_analyst (Docker沙箱数据分析子图)"]
    W --> CR["critic (覆盖度与事实复核)"]
    R --> CR
    A --> CR
    CR -- "存在缺口且未达上限" --> D
    CR -- "通过或达上限" --> WR["writer (撰写带引用与图表的研报)"]
    WR --> VF["verifier (确定性引用与图表校验)"]
    VF -- "发现问题且未达修订上限" --> WR
    VF -- "通过" --> END["输出最终研报"]
```

更详细的架构与接口文档见：
- [docs/architecture.md](docs/architecture.md)
- [docs/web-workspace.md](docs/web-workspace.md)

---

## 快速开始

### 1. 环境准备

需要 Python `>= 3.11`、[`uv`](https://docs.astral.sh/uv/)、Node.js（用于构建前端），以及 Docker（如需运行真实 Python 数据分析沙箱）。

```bash
# 1. 安装后端依赖
uv sync --extra dev

# 2. 复制并填写环境变量
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY（以及可选的 TAVILY_API_KEY、DASHSCOPE_API_KEY）
```

### 2. （可选）构建数据分析沙箱镜像

```bash
docker build -f docker/sandbox.Dockerfile -t deep-research-sandbox:latest .
```

> 若暂不使用 Docker，可在 `configs/settings.yaml` 中将 `sandbox.mode` 设为 `stub` 进行纯链路体验。

### 3. 启动 Web 研究工作台

```bash
# 构建前端静态资源
cd frontend
npm install
npm run build
cd ..

# 启动 FastAPI 服务（默认绑定本机 127.0.0.1:8000）
uv run uvicorn deep_research.web.app:app --host 127.0.0.1 --port 8000
```

浏览器打开 `http://127.0.0.1:8000` 即可使用。前端开发热更新可在另一个终端运行 `cd frontend && npm run dev`。

### 4. CLI 命令行使用

```bash
# 直接发起深度调研（支持附带本地文件）
uv run deep-research "结合财报与销售数据，分析 2024 年各区域增长驱动因素" --files data/samples/sales_2024.csv data/samples/annual_report_2024.md

# 打印编译后的 LangGraph Mermaid 拓扑图
uv run deep-research --print-mermaid
```

---

## 目录结构

```text
.
├── configs/settings.yaml       # 工作流、沙箱、搜索、RAG、观测与计费配置
├── data/samples/               # 轻量示例数据（销售表与示例年报）
├── docker/sandbox.Dockerfile   # 数据分析沙箱镜像（pandas/matplotlib/seaborn/scipy 等）
├── docs/                       # 架构设计与 Web 工作台文档
├── frontend/                   # React + TypeScript + Vite 工作台前端
├── scripts/                    # RAG 消融评测、Web 基准对比与语料构建脚本
├── src/deep_research/
│   ├── core/                   # 配置、Pydantic Schema、LLM 工厂、可观测性
│   ├── eval/                   # RAG 离线消融评测引擎与 SQLite API 缓存
│   ├── graph/                  # LangGraph 主图、节点与三大专家子图
│   ├── memory/                 # Checkpointer 持久化封装
│   ├── prompts/                # 各节点提示词模板
│   ├── services/               # 搜索、网页抓取、文档解析、分块、Hybrid RAG、Docker 沙箱
│   └── web/                    # FastAPI 路由、SSE 事件流、任务与报告服务
└── tests/                      # 单元与工作流集成测试
```

---

## 测试与代码检查

```bash
# 运行全部后端测试
uv run pytest -q

# 代码静态检查
uv run ruff check src tests scripts

# 前端类型检查与构建
cd frontend && npm run build
```
