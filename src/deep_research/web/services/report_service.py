"""Safe chart URLs and portable Markdown/PDF report downloads."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from pathlib import Path

import pymupdf
from markdown_it import MarkdownIt

from deep_research.web.services.graph_runner import GraphRunner

IMAGE_RE = re.compile(r"(!\[[^\]]*\]\()([^\s)]+)(\))")


class ReportService:
    def __init__(
        self,
        project_root: Path,
        runner: GraphRunner,
        chart_root: Path | str | None = None,
    ) -> None:
        self.root = project_root.resolve()
        if chart_root is None:
            self.chart_root = (self.root / "outputs" / "charts").resolve()
        else:
            candidate = Path(chart_root)
            self.chart_root = (
                candidate if candidate.is_absolute() else self.root / candidate
            ).resolve()
        self.runner = runner

    def _state(self, run_id: str) -> dict:
        return self.runner.snapshot(run_id).values

    def _assets(self, run_id: str) -> dict[str, tuple[str, Path]]:
        assets: dict[str, tuple[str, Path]] = {}
        for note in self._state(run_id).get("research_notes", []):
            for source in note.chart_paths:
                path = Path(source)
                path = (path if path.is_absolute() else self.root / path).resolve()
                if not path.is_file() or not path.is_relative_to(self.chart_root):
                    continue
                asset_id = hashlib.sha256(str(path).encode()).hexdigest()[:20]
                assets[asset_id] = (source.replace("\\", "/"), path)
        return assets

    def asset(self, run_id: str, asset_id: str) -> Path:
        item = self._assets(run_id).get(asset_id)
        if item is None:
            raise KeyError("图表不存在")
        return item[1]

    def _rewrite(
        self, report: str, assets: dict[str, tuple[str, Path]], mode: str, run_id: str
    ) -> str:
        by_source = {source: (asset_id, path) for asset_id, (source, path) in assets.items()}

        def replace(match: re.Match[str]) -> str:
            source = match.group(2).replace("\\", "/")
            found = by_source.get(source)
            if found is None:
                alt = match.group(1)[2:-2]
                return f"[未登记图表：{alt or '无标题'}]"
            asset_id, path = found
            if mode == "view":
                target = f"/api/runs/{run_id}/assets/{asset_id}"
            elif mode == "bundle":
                target = f"assets/{asset_id}_{path.name}"
            else:
                target = path.relative_to(self.chart_root).as_posix()
            return f"{match.group(1)}{target}{match.group(3)}"

        return IMAGE_RE.sub(replace, report)

    def markdown_for_view(self, run_id: str) -> str:
        return self._rewrite(
            self._state(run_id).get("final_report", ""), self._assets(run_id), "view", run_id
        )

    def markdown_bundle(self, run_id: str) -> bytes:
        report = self._state(run_id).get("final_report", "")
        assets = self._assets(run_id)
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            bundle.writestr("report.md", self._rewrite(report, assets, "bundle", run_id))
            for asset_id, (_, path) in assets.items():
                bundle.write(path, f"assets/{asset_id}_{path.name}")
        return output.getvalue()

    def pdf(self, run_id: str) -> bytes:
        report = self._state(run_id).get("final_report", "")
        report = self._rewrite(report, self._assets(run_id), "pdf", run_id)
        html = MarkdownIt("commonmark", {"html": False}).enable("table").render(report)
        css = """
            body {
                font-family: "Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "WenQuanYi Zen Hei", sans-serif;
                color: #17243a;
                font-size: 10.5pt;
                line-height: 1.62;
            }
            h1, h2, h3, h4 { color: #152b49; margin-top: 20pt; margin-bottom: 8pt; }
            h1 { font-size: 20pt; border-bottom: 1pt solid #dce4ed; padding-bottom: 6pt; }
            h2 { font-size: 15pt; } h3 { font-size: 12.5pt; }
            p, li { margin-bottom: 7pt; }
            blockquote {
                color: #45556c;
                border-left: 3pt solid #9db7d5;
                margin-left: 0;
                padding-left: 10pt;
            }
            img { max-width: 100%; height: auto; margin: 10pt 0; }
            table { border-collapse: collapse; width: 100%; font-size: 9pt; margin: 10pt 0; }
            th, td { border: 1px solid #cad5e2; padding: 5pt 6pt; text-align: left; }
            th { background: #eef3f9; color: #152b49; }
            code { background: #f2f5f8; padding: 1pt 3pt; font-size: 9pt; }
            pre { background: #f2f5f8; padding: 9pt; white-space: pre-wrap; font-size: 8.5pt; }
        """
        archive_root = self.chart_root if self.chart_root.exists() else self.root
        story = pymupdf.Story(html, user_css=css, archive=pymupdf.Archive(str(archive_root)))
        output = io.BytesIO()
        writer = pymupdf.DocumentWriter(output)

        def page_rect(_number: int, _filled: pymupdf.Rect):
            return pymupdf.Rect(0, 0, 595, 842), pymupdf.Rect(48, 48, 547, 794), None

        try:
            story.write(writer, page_rect)
        finally:
            writer.close()
        return output.getvalue()
