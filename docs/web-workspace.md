# 深度研究工作台

工作台使用 FastAPI 提供任务 API、SSE 进度和报告导出，React 页面负责上传、两次人工审阅和报告阅读。现有 CLI 与研究图仍可独立使用。

## 本地启动

在项目根目录执行：

```powershell
uv sync
cd frontend
npm install
npm run build
cd ..
uv run uvicorn deep_research.web.app:app --host 127.0.0.1 --port 8000
```

打开 `http://127.0.0.1:8000`。服务会直接提供 `frontend/dist` 中的构建结果。修改前端后重新执行 `npm run build` 并刷新页面。

前端开发时可在另一个终端运行 `cd frontend; npm run dev`，Vite 会将 `/api` 代理到本地 8000 端口。运行研究仍需项目根目录 `.env` 中的模型配置；数据分析还需要当前沙箱配置对应的 Docker 服务。

## 任务与事件

1. `POST /api/runs` 创建草稿任务，得到 `run_id`（可选传 `options` 覆盖单次任务的澄清、大纲审批、补查轮数与输出语言）。
2. `POST /api/runs/{id}/files` 或 `POST /api/files` 上传 PDF、Markdown（`.md`/`.markdown`）、TXT、CSV、XLSX 或 XLS。文件按内容指纹去重保存在 `data/uploads/library`，单文件上限 50 MB，可跨任务复用。

`biz_ops` 的 Stage 1 使用 CSV 中的字段识别业财表，原始文件名无需与标准表名一致；字段与口径需符合 `configs/domains/saas_ops/metrics.yaml`。至少需要有目标季度记录的 `financial_monthly`，其余表可按现有资料逐步上传。缺表或缺少目标季度数据时，相关指标标为“未计算”，依赖它的异常和图表跳过；PDF、Markdown、TXT 可供后续文档追查使用。Web 上传的 Excel 文件不会进入 Stage 1 确定性经分引擎。
3. `POST /api/runs/{id}/start` 开始研究。`GET /api/runs/{id}` 提供刷新后的状态快照（含 `research_notes` 证据溯源与运行指标），`GET /api/runs/{id}/events` 推送可按事件 ID 续接的进度。
4. 遇到澄清或计划审批时，通过 `POST /api/runs/{id}/resume` 提交决定。计划编辑会在继续执行前校验章节、子任务和目标文件。运行中或等待人工确认的任务可通过 `POST /api/runs/{id}/cancel` 取消；历史任务支持 `POST /api/runs/{id}/retry` 一键复用重跑与 `DELETE /api/runs/{id}` 删除。
5. 完成后由 `GET /api/runs/{id}/report` 返回适合页面渲染的 Markdown，正文中的 `[source_id]` 引用可点击展开证据溯源抽屉（查看原文摘录、URL、页码及沙箱代码）；图表通过任务内已登记的资源 ID 提供。`/export/pdf` 下载 PDF，`/export/markdown` 下载包含 `report.md` 和图表的 ZIP。

`data/web_runs.db` 保存任务元数据和 UI 事件；LangGraph 仍使用配置中的 SQLite checkpoint。服务重启后等待人工确认的任务可继续；重启时正在执行的任务标记为失败，避免页面持续显示“运行中”。当前版本面向本机单人使用，服务默认只绑定 `127.0.0.1`。
