# Deep Research Analyst · 多 Agent 深度研究与企业经营分析（FP&A）工作台

基于 **LangGraph + FastAPI + React + TypeScript** 构建的双模式多 Agent 深度研究与企业经营分析工作台：
- **企业经营分析模式（`biz_ops`，默认入口）**：Semantic Layer 指标口径字典 + Stage 1 确定性算账与零残差桥图 + Stage 2「数→文」内部文档联动破案 + 交互式高管驾驶舱 & What-If 推演 + 原生 Excel 公式底稿导出。
- **通用深度研究模式（`general`，一键切换）**：面向真实上市公司年报 PDF、财务 CSV 数据表与公网实时情报的 **RAG + Data Analyst（Python 沙箱画图）+ Web Search** 三路并行深度研报系统。

---

## 一、核心能力全景

### 1. Planner 结构化大纲细化与「定段锁定」局部 AI 重规划
- 报告大纲升级为结构化 `OutlineSection`（章节标题 + 段落写作要点 `key_points` + 特殊写作要求 `writing_requirements`），并透传给 Writer 严格执行。
- **局部定段重规划**：在 HITL #2 审批界面（`PlanEditor`），用户可直接编辑任意章节要点与子任务，或**勾选指定章节/子任务**让 AI 仅按反馈重写选中项——未勾选项在后置合并阶段由代码**确定性锁死**，确保不被 LLM 漂移误改。

### 2. 单条 `GroundedClaim` 统一粒度溯源 + 简洁数字角标 Popover
- 所有专家节点（`web`、`rag`、`data_analysis` 以及经分 `biz_*` 账本卡片）统一产出带唯一编号 `claim_id`（如 `web_T1_c1`、`rag_T2_c3`、`data_T3_c1`、`biz_scorecard_c2`）的 `GroundedClaim`。
- 报告正文渲染为简洁数字角标 `[1]`、`[2]`；点击即在正文旁弹出**轻量气泡卡片（Popover）**，直接展示该句对应的结论、逐字原文片段（`evidence_text`）及来源链接/文档页码；点击「查看完整证据卡片」可自动滚动并高亮定位至 `EvidenceDrawer` 中的精确条目。

### 3. 两级逐句核对 Verifier + 前端正文红/黄高亮
- **第一级（确定性零成本）**：校验全部 `[claim_id]` / `[source_id]` 白名单与本地图表路径，逐句比对正文数值是否真实来源于对应引用原文片段；在 `biz_ops` 模式下额外强制校验核心 KPI 一致性与无文档依据异常的反幻觉红线（必须标注 `【原因缺失 / 待核实】`）。
- **第二级（`fast_llm` 批量语义蕴含）**：对全文事实句批量判定 `supported` / `exaggerated_or_contradicted` / `unsupported` / `uncited_fact`，输出原因与修改建议。
- 未通过时优先打回 Writer 按句级反馈定向修订；若重试上限后仍有存疑句，则在前端正文直接**标红（无依据/数字冲突）或标黄（夸大/缺引用）**，点击徽标即可查看核验详情。

### 4. 划词入队 + 非阻塞侧边对话 + 精准局部 Diff 修改（双模式通用）
- 在已完成报告的正文中，**按住鼠标左键拖选任意段落、句子或单个数字** → 松开弹出「添加到对话」→ 连续划选多处加入右侧非阻塞对话面板的**引用队列**（支持单独移出）。
- **多源查证 + 按需联网**：追问或改写时自动融合当前证据池、上传文档 RAG、上传 CSV / 企业底层多表穿透，并支持按需触发实时联网搜索（竞品动态、最新行情、外部基准）。
- **只改选中处（Surgical Patch）+ 自动局部核验 + 撤销栈**：修改指令仅针对选中锚点生成红绿 Diff 预览，自动执行局部数字/事实一致性核验，用户点击「确认应用到报告」后仅替换精确字符区间（正文其余内容一字不动），并支持随时一键撤销回退。

### 5. 多风格 PPT Skill 工坊 + 自定义 `.pptx` 母版 + 全格式职场导出
- **两阶段 PPT 生成**：由 LLM 先将长报告与关键指标提炼为结构化幻灯片脚本（封面、目录、执行摘要、KPI 卡片、图表洞察、原生表格、双栏分析、行动方案、结束页），再通过 `python-pptx` 自动排版并嵌入高清图表。
- **可扩展 PPT Skill 库**：内置 5 套专业风格（高管深蓝 / 麦肯锡极简 / 董事会暗夜 / 清雅研报 / 数据叙事），并支持从 `configs/skills/ppt/*.yaml` 扩展新风格（已附带 `investor_pitch.yaml` 共 6 套），也支持自然语言自定义风格描述。
- **自定义 `.pptx` 企业母版**：支持上传企业 `.pptx` 母版文件，自动保留母版配色、LOGO 与版式。
- **全套原生交付物**：除 `.pptx` 外，同时支持 **5-Sheet 带真实 Excel 公式的核算底稿（`.xlsx`）**、**内嵌高清图表的 Word 报告（`.docx`）**、PDF 与 Markdown+图表 ZIP 包。

### 6. 双数据集开箱即用：企业内部仿真包 + A 股真实上市公司年报包
- **企业经营分析包（「星云数科 NebulaCloud」）**：13,885 行 / 9 张业财关联表（只读 SQLite + 多 CSV）/ 12 份含噪声企业文档，内置 6 类典型经营暗雷（大盘均值陷阱、外包超红线未审批项目、KA 流失与 V3.2 故障遥测、逾期应收、无依据总账突刺、Q4 高危待续约 KA），首页一键载入。
- **真实 A 股上市公司年报 + 财务 CSV 工具链**：内置 [fetch_cninfo_reports.py](scripts/fetch_cninfo_reports.py)、[fetch_financial_csv.py](scripts/fetch_financial_csv.py) 与 [import_real_reports_to_library.py](scripts/import_real_reports_to_library.py)，可一键从巨潮资讯网下载真实上市公司近 3 年年报 PDF 并拉取 2022–2025 公开财务指标 CSV 批量导入 Web 资料库，用于通用研究模式三路协同实验。

---

## 二、系统架构全景

```mermaid
flowchart TD
    S0["preprocessor (文件预处理 · 识别SQLite/CSV/PDF · 内部文档Hybrid RAG入库)"]
    S0 -- "biz_ops (经营分析模式)" --> S1["biz_stage1 (~90ms 确定性算账)\n勾稽体检 · 18项KPI · 4张零残差桥图 · 6类异常穿透 · 4张高管图表"]
    S0 -- "general (通用研究模式)" --> CL["clarifier + HITL #1"]
    CL --> PL["planner (结构化大纲 OutlineSection + 局部锁定重规划)"]
    S1 --> PL
    PL --> PA["plan_approval_hitl (HITL #2)\n逐章编辑要点 · 勾选局部定段AI重规划 · 财务BP线下补录"]
    PA -- "全量/局部定段重规划" --> PL
    PA -- "确认执行" --> D["Send 动态并行分发"]
    D --> R["rag_researcher (Hybrid RAG · 多跳 · 定向精读 · 沙箱验算 · 单条claim_id)"]
    D --> W["web_researcher (多跳深抓 · 权威度分级 · 独立佐证 · 单条claim_id)"]
    D --> A["data_analyst (Docker Warm Pool Python 沙箱计算与画图 · 单条claim_id)"]
    R --> CR["critic (覆盖度与数文互证复核)"]
    W --> CR
    A --> CR
    CR -- "存在缺口且未达上限" --> D
    CR -- "通过" --> WR["writer (精准标注单条 [claim_id] 的结构化报告)"]
    WR --> VF["verifier (两级逐句核对: 确定性数字/白名单 + fast_llm 语义蕴含)"]
    VF -- "违规则打回修订" --> WR
    VF -- "通过/输出高亮清单" --> END["数字角标Popover · 红黄高亮 · 划词侧边对话Diff · PPT工坊 / Excel / Word / PDF"]
```

---

## 三、快速开始与使用指南

### 1. 环境准备

需要 Python `>= 3.11`、[`uv`](https://docs.astral.sh/uv/)、Node.js `>= 18`（构建前端），以及可选 Docker（如需在隔离容器中执行 Python 数据分析代码）。

```bash
# 1. 安装后端依赖（包含 python-pptx、pymupdf、qdrant-client、langgraph 等）
uv sync --extra dev

# 2. 复制并填写环境变量
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY（以及可选的 TAVILY_API_KEY、DASHSCOPE_API_KEY）

# 3. 构建前端静态资源
cd frontend
npm install
npm run build
cd ..
```

### 2. 启动 Web 工作台

```bash
# 启动 FastAPI 服务（开发建议加 --reload，修改后端代码自动热重载）
uv run uvicorn deep_research.web.app:app --host 127.0.0.1 --port 8000 --reload
```

浏览器打开 `http://127.0.0.1:8000` 即可使用。

### 3. 两种模式的推荐操作流程

#### 模式 A：企业经营分析（`biz_ops`）
1. 在默认首页点击 **「只读 SQLite 库 + 12 份文档」**（或 **「9 张多表 CSV + 12 份文档」**）一键载入星云数科示例企业包（如本地未生成，先执行 `uv run python scripts/generate_saas_ops_dataset.py`）。
2. 选择剧本 **「月度/季度经营复盘（MBR/QBR）」** 或 **「单指标异动诊断」**，点击发起分析。
3. 在 **HITL #2 计划审阅** 页面：查看 Stage 1 抓出的 6 条红黄灯异常，可补录财务 BP 线下说明，也可修改各章写作要点或勾选特定章节/子任务执行「AI 定段重规划」。
4. 报告完成后：
   - 查看顶部 **高管 1 分钟驾驶舱** 与 **What-If 联动滑块**；
   - 点击正文数字角标 `[1]` 查看单条原文 Popover；
   - 在正文**按住左键划选段落或数字** → 「添加到对话」→ 追问底层明细或生成局部 Diff 预览确认应用；
   - 点击 **导出 PPT**（挑风格 / 写要求 / 传企业母版）、Excel 公式底稿、Word 或 PDF。

#### 模式 B：通用深度研究（真实上市公司年报 + 财务 CSV + 联网三路协同）
1. 一键拉取 5 家 A 股上市公司（金山办公、用友网络、科大讯飞、宁德时代、贵州茅台）近 3 年共 15 份真实年报 PDF + 2022–2025 真实财务指标 CSV，并导入 Web 资料库：
   ```bash
   uv run python scripts/fetch_cninfo_reports.py
   uv run python scripts/fetch_financial_csv.py
   uv run python scripts/import_real_reports_to_library.py
   ```
2. 在 Web 端切换到 **「通用深度调研」** → 点击「从资料库选择」勾选 `financial_metrics_5companies_2022_2025.csv` 与目标公司年报 PDF（如用友网络/金山办公/科大讯飞 2025 年报）。
3. 输入综合研究问题（如对比三家公司盈利质量、研发效率、现金流、拆解用友网络亏损原因并结合最新 AI 商业化动态），即可触发 `data_analysis`（画真实财务图）+ `rag`（年报精读溯源）+ `web`（联网最新动态）三路并行研究，报告生成后同样支持划词追问、按需联网与精准局部修改。

---

## 四、评测体系、运行命令与实测结果

### 1. 自动化测试与代码质量

```bash
# 全量后端单元、工作流、导出与 5 项新能力回归测试
uv run pytest -q

# 代码静态检查 & 前端类型构建
uv run ruff check src tests scripts
cd frontend && npm run build
```

- **最新实测结果**：`pytest -q` **129 passed, 2 skipped, 0 failed**；`ruff check` **0 errors**；前端 `tsc -b && vite build` **0 errors**。

### 2. 企业经营分析 4 维自动化 Benchmark（离线零 Token）

```bash
uv run python scripts/run_biz_ops_eval.py
# 结果输出至 outputs/eval/biz_ops_benchmark/report.md 与 summary.json
```

**实测结果（星云数科 9 表 13,885 行 + 12 份含噪声文档，Stage 1 耗时 `90.0 ms`）**：

| 评测维度 | 得分 | 核心验收项 |
| :--- | :---: | :--- |
| 1. 核心数字与零残差桥图准确率 | **100.0%** | SQLite/CSV 逐字段一致、11 项核心 KPI 零误差、4 张桥图最大残差 `<= 0.01` |
| 2. 6 类经营暗雷全量穿透检出率 | **100.0%** | 均值陷阱、外包超 12% 未审批项目、KA 流失、逾期应收、总账突刺凭证、Q4 高危 KA |
| 3. 局部下钻精度与内部文档抗噪率 | **100.0%** | 5 类明细表穿透 100% 路由命中 + 12 份含噪声文档精准召回 Q2 纪要旧账并排除行政噪声 |
| 4. 反幻觉拦截与交付物完整性 | **100.0%** | Verifier 同步拦截伪造引用/篡改毛利率/无依据脑补 + Excel 5-Sheet 真公式 & Word 嵌图通过 |
| **综合总分** | **100.0%** | **16 / 16 项验收全部通过** |

### 3. 长文档 Hybrid RAG 量化消融评测（34 份多领域文档 / 2,801 页 / 120 题）

```bash
# 零成本离线烟雾测试（120 题）
uv run python scripts/run_rag_eval.py --suite retrieval --offline

# 完整 3 层消融实验（分块 + 检索重排 + Agentic 改写多跳，自动启用 SQLite API 缓存）
uv run python scripts/run_rag_eval.py --suite all --scope global
```

**实测消融结果**（详见 [docs/rag_optimization_retrospective.md](docs/rag_optimization_retrospective.md)）：

| 实验组 | 层级 | Hit@1 | Hit@5 | Recall@5 | MRR@5 | NDCG@5 | ΔNDCG@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V0_legacy_flat` | 分块基线 | 0.683 | 0.767 | 0.676 | 0.720 | 0.662 | BASE |
| `V2_parent_child` | 父子块结构化 | 0.750 | 0.800 | 0.754 | 0.768 | 0.736 | +0.074 |
| `R0_bm25_only` | 纯 BM25 | 0.325 | 0.667 | 0.606 | 0.435 | 0.464 | -0.198 |
| `R1_vector_only` | 纯向量 | 0.492 | 0.750 | 0.718 | 0.588 | 0.606 | -0.056 |
| `R3_hybrid_rerank` | 混合检索 + Rerank | 0.767 | 0.875 | 0.840 | 0.805 | 0.790 | +0.128 |
| `A1_rewrite_routing` | + 查询改写与章节路由 | **0.783** | **0.925** | **0.878** | **0.832** | **0.818** | **+0.156** |
| `A2_multi_hop` | + 迭代多跳精读 | 0.775 | 0.908 | 0.876 | 0.821 | 0.813 | +0.152 |

> 在最难的 `finance_macro`（含 26 道官方 FinanceBench 10-K 财报题）切片上，`A1/A2` 将 `Hit@5` 从基线 `58.8%` 提升至 **`82.4%`**（页码命中率 `PgHit@5 = 88.2%`），`Recall@5` 从 `0.554` 提升至 **`0.779`（+0.225）**。

### 4. A 股真实上市公司年报专属 RAG 消融评测（15 份年报 / 3,681 页 / 45 题）

针对 5 家 A 股上市公司（金山办公、用友网络、科大讯飞、宁德时代、贵州茅台）2023–2025 年共 **15 份真实巨潮年报 PDF（3,681 页）**，我们专项修复了 7 项中文年报解析与分块问题（新增纯几何快速有框表解析器 `_extract_ruled_tables_fast`，15 份全量解析耗时从 >1 小时降至 **2 分 06 秒**；过滤 OLE 脏书签、页眉、`11 / 262` 斜杠页码与复选框噪声；修复中文日期/金额误判标题），并构建了 45 题解耦评测集 `cn_annual_v1`（`table_qa` 15 / `multi_hop` 10 / `section_specific` 8 / `semantic_paraphrase` 7 / `exact_code` 5）：

```bash
# 生成 45 题 A 股年报专属评测集与语料清单
uv run python scripts/build_cn_annual_eval.py

# 全量 9 组 Live API 消融评测（跨全部 15 份 3,681 页全局检索，自动复用 SQLite 向量/精排缓存）
uv run python scripts/run_rag_eval.py \
  --dataset data/eval/datasets/cn_annual_v1.jsonl \
  --manifest data/real_annual_reports/eval_manifest.json \
  --suite all --scope global
```

**实测消融结果（`scope=global`，`LIVE API: DashScope text-embedding-v3 + qwen3-rerank`）**：

| 实验组 | 层级 | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR@5 | NDCG@5 | ΔNDCG@5 | Avg Hops |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V0_legacy_flat` | 分块基线 | 0.267 | 0.400 | 0.489 | 0.456 | 0.342 | 0.351 | BASE | 1.00 |
| `V1_struct_chunk` | 结构化切块（无前缀） | 0.156 | 0.356 | 0.400 | 0.374 | 0.254 | 0.281 | -0.070 | 1.00 |
| `V2_parent_child` | 父子块（无前缀） | 0.156 | 0.311 | 0.356 | 0.356 | 0.233 | 0.264 | -0.087 | 1.00 |
| `R0_bm25_only` | 纯 BM25（+上下文前缀） | 0.111 | 0.200 | 0.289 | 0.289 | 0.173 | 0.202 | -0.149 | 1.00 |
| `R1_vector_only` | 纯向量（+上下文前缀） | 0.156 | 0.222 | 0.333 | 0.326 | 0.212 | 0.241 | -0.110 | 1.00 |
| `R2_hybrid_rrf` | BM25 + 向量 RRF | 0.311 | 0.400 | 0.467 | 0.467 | 0.360 | 0.386 | +0.035 | 1.00 |
| `R3_hybrid_rerank` | 混合检索 + Rerank | 0.400 | 0.644 | 0.644 | 0.626 | 0.507 | 0.526 | +0.176 | 1.00 |
| `A1_rewrite_routing` | + 查询改写与章节路由 | 0.467 | **0.822** | **0.867** | 0.796 | 0.640 | 0.657 | +0.306 | 1.00 |
| **`A2_multi_hop`** | **+ 迭代多跳与跨文档多样性保护** | **0.489** | 0.800 | 0.844 | **0.811** | **0.643** | **0.674** | **+0.323** | **1.11** |

> **关键发现**：① 多公司/多年份年报全局检索中，「去页眉」必须与「`[文档|章节|页码]` 上下文前缀」成对开启（`V2` 去页眉但无前缀时 `NDCG@5=0.264`，补上前缀后 `R3` 跃升至 **`0.526`**）；② 双路 RRF（`0.386`）显著高于纯 BM25（`0.202`）与纯向量（`0.241`），叠加 `qwen3-rerank` 再涨 `+0.140`；③ `A2_multi_hop` 经冲刺优化（跨文档对比多样性保底 + 保留 3 拆分子查询+锚点 + 单主体早停保护）后，在 `exact_code`（`1.000`）、`section_specific`（`1.000 / 0.908`）保持满分的同时，整体 `Recall@5` / `NDCG@5` 全面反超 `A1`（`multi_hop` 对比题较 `R3` 提升超 **4.5 倍**，`Recall@5` 从 `0.117` → **`0.550`**，`NDCG@5` 从 `0.126` → **`0.533`**）。

### 5. 深度联网研究对比评测（Baseline vs Deep Web Researcher）

```bash
uv run python scripts/eval_web_research.py --limit 3
# 输出对比报告至 outputs/eval/web_eval_<timestamp>.md
```

---

## 五、目录结构

```text
.
├── configs/
│   ├── settings.yaml                         # 工作流、沙箱、搜索、RAG、观测与计费配置
│   ├── domains/saas_ops/metrics.yaml         # 18 项 SaaS 经营指标口径字典（Semantic Layer）
│   └── skills/ppt/                           # 可扩展 PPT 风格 Skill 配置（YAML）
├── docker/sandbox.Dockerfile                 # 数据分析沙箱镜像
├── docs/                                     # 架构设计、Web 工作台文档与长文档 RAG 优化复盘
├── frontend/                                 # React + TypeScript + Vite 双模式工作台
│   └── src/features/
│       ├── bizops/                           # 高管驾驶舱、口径字典抽屉、What-If 滑块
│       ├── hitl/                             # 需求澄清 + 结构化定段重规划 PlanEditor
│       └── report/                           # ReportViewer（角标Popover/红黄高亮/划词）、SelectionChatPanel、PptExportModal
├── scripts/                                  # 数据生成、巨潮年报/财务CSV拉取、资料库导入、4维经分与RAG评测脚本
├── src/deep_research/
│   ├── core/                                 # 配置、Pydantic Schema（OutlineSection/GroundedClaim/Verification）、LLM工厂
│   ├── domain/                               # 口径字典、biz_kit、图表、局部下钻、划词局部修改引擎、PPT/Word/Excel导出
│   ├── eval/                                 # 经分 4 维 Benchmark 与 RAG 离线消融评测引擎
│   ├── graph/                                # LangGraph 主图、biz_stage1、双 HITL、两级逐句 Verifier、三大专家子图
│   ├── prompts/                              # 通用与经分双剧本提示词
│   ├── services/                             # 搜索、网页深抓、文档解析、分块、Hybrid RAG、Docker 沙箱
│   └── web/                                  # FastAPI 路由（runs、domain、reports、ppt skills/templates、selection-chat）
└── tests/                                    # 129 项全链路单元、工作流、导出、接口与新能力回归测试
```
