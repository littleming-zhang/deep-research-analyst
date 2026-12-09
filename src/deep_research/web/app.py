"""FastAPI entrypoint and lifespan for the local research workspace."""

from __future__ import annotations

from contextlib import ExitStack, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from deep_research.core.config import load_settings
from deep_research.graph.builder import build_research_graph, create_services
from deep_research.memory.checkpointer import sqlite_checkpointer
from deep_research.web.routes import domain, files, reports, runs, uploads
from deep_research.web.services.event_log import EventLog
from deep_research.web.services.graph_runner import GraphRunner
from deep_research.web.services.report_service import ReportService
from deep_research.web.services.run_repository import RunRepository
from deep_research.web.services.run_service import RunService
from deep_research.web.services.upload_store import UploadStore

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def create_app(project_root: Path = PROJECT_ROOT) -> FastAPI:
    project_root = project_root.resolve()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = load_settings(project_root / "configs/settings.yaml", project_root / ".env")

        def absolute(value: str) -> str:
            path = Path(value)
            return str(path if path.is_absolute() else project_root / path)

        settings.env.sqlite_db_path = absolute(settings.env.sqlite_db_path)
        settings.rag.qdrant_path = absolute(settings.rag.qdrant_path)
        settings.rag.parsed_cache_dir = absolute(settings.rag.parsed_cache_dir)
        settings.sandbox.chart_output_root = absolute(settings.sandbox.chart_output_root)
        services = create_services(settings)
        with ExitStack() as stack:
            checkpointer = stack.enter_context(sqlite_checkpointer(settings.env.sqlite_db_path))
            graph = build_research_graph(services, checkpointer=checkpointer)
            runner = GraphRunner(graph, settings=settings)
            db_path = project_root / "data" / "web_runs.db"
            repository = RunRepository(db_path)
            events = EventLog(db_path)
            for run_id in repository.incomplete():
                message = "服务在执行期间重启；本次任务已停止，请新建研究重新运行。"
                repository.set_status(run_id, "failed", message)
                events.append(run_id, "run.failed", {"status": "failed", "message": message})
            app.state.project_root = project_root
            app.state.services = services
            app.state.runs = RunService(
                repository,
                events,
                UploadStore(project_root / "data" / "uploads"),
                runner,
                rag=services.rag,
            )
            app.state.reports = ReportService(
                project_root,
                runner,
                chart_root=settings.sandbox.chart_output_root,
                repository=repository,
            )
            try:
                yield
            finally:
                app.state.runs.close()
                for dependency in (services.sandbox, services.rag):
                    if hasattr(dependency, "close"):
                        dependency.close()

    app = FastAPI(title="Deep Research Analyst", lifespan=lifespan)
    app.include_router(domain.router)
    app.include_router(runs.router)
    app.include_router(uploads.router)
    app.include_router(files.router)
    app.include_router(reports.router)
    dist = project_root / "frontend" / "dist"
    if dist.is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="frontend-assets")

        @app.get("/{path:path}", include_in_schema=False)
        def frontend(path: str):
            if path.startswith("api/"):
                raise HTTPException(404, "接口不存在")
            target = (dist / path).resolve()
            if target.is_file() and target.is_relative_to(dist.resolve()):
                return FileResponse(target)
            return FileResponse(dist / "index.html")

    return app


app = create_app()
