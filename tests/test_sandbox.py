"""Unit & OS kernel-level security integration tests for DockerWarmPoolSandbox."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from deep_research.services.sandbox import (
    DockerWarmPoolSandbox,
    _collect_input_file_entries,
    truncate_output,
    validate_code_ast,
)


def _docker_image_ready(image: str = "deep-research-sandbox:latest") -> bool:
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image],
            check=False,
            capture_output=True,
            timeout=5,
        )
        return proc.returncode == 0
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Fast unit tests (zero Docker dependency)
# ---------------------------------------------------------------------------


def test_ast_precheck_blocks_dangerous_code_and_allows_safe_pandas() -> None:
    assert validate_code_ast("import subprocess\nsubprocess.run(['ls'])") is not None
    assert validate_code_ast("from socket import socket") is not None
    assert validate_code_ast("eval('1+1')") is not None
    assert validate_code_ast("import os\nos.system('whoami')") is not None
    assert validate_code_ast("def broken(:\n  pass") is not None

    safe_code = """
import os
import pandas as pd
import matplotlib.pyplot as plt
path = os.path.join(os.environ.get("DATA_DIR", "/workspace/data"), "sales.csv")
print(path)
"""
    assert validate_code_ast(safe_code) is None


def test_truncate_output_preserves_head_and_tail() -> None:
    text = "HEAD_" + ("x" * 5000) + "_TAIL"
    truncated = truncate_output(text, max_chars=200)
    assert truncated.startswith("HEAD_")
    assert truncated.endswith("_TAIL")
    assert "已截断" in truncated


def test_collect_input_file_entries_honors_filename_aliases(tmp_path: Path) -> None:
    hashed_csv = tmp_path / "csv_a1b2c3d4e5f6.csv"
    hashed_csv.write_text("region,revenue\n华东,120.5\n", encoding="utf-8")

    # Dict mapping preserves user-facing filename inside /workspace/data/
    entries = _collect_input_file_entries({"../sales_2025.csv": str(hashed_csv)})
    assert len(entries) == 1
    arcname, payload, mode = entries[0]
    assert arcname == "sales_2025.csv"
    assert b"120.5" in payload
    assert mode == 0o444

    # Backward-compatible list[str] uses disk basename
    list_entries = _collect_input_file_entries([str(hashed_csv)])
    assert list_entries[0][0] == "csv_a1b2c3d4e5f6.csv"


def test_xlsx_schema_preview_extracts_sheets_and_columns(tmp_path: Path) -> None:
    import zipfile

    from deep_research.services.file_loader import inspect_uploaded_files

    xlsx_path = tmp_path / "financials.xlsx"
    with zipfile.ZipFile(xlsx_path, "w") as zf:
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="季度营收" sheetId="1" r:id="rId1"/></sheets>'
            "</workbook>",
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "xl/sharedStrings.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<si><t>季度</t></si>"
            "<si><t>营收万元</t></si>"
            "<si><t>2025Q1</t></si>"
            "</sst>",
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<sheetData>"
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>888.5</v></c></row>'
            "</sheetData></worksheet>",
        )

    metas = inspect_uploaded_files([str(xlsx_path)])
    assert len(metas) == 1
    meta = metas[0]
    assert meta.file_type == "excel"
    assert "季度营收" in meta.schema_preview
    assert "季度, 营收万元" in meta.schema_preview
    assert "2025Q1" in meta.schema_preview
    assert "888.5" in meta.schema_preview


# ---------------------------------------------------------------------------
# Real OS kernel-level Docker integration & security tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _docker_image_ready(),
    reason="Docker sandbox image deep-research-sandbox:latest not built or Docker daemon unavailable",
)
def test_docker_sandbox_real_csv_calculation_and_chinese_chart(tmp_path: Path) -> None:
    csv_path = Path("data/samples/sales_2024.csv")
    assert csv_path.exists()

    sandbox = DockerWarmPoolSandbox(
        pool_size=1,
        chart_output_root=tmp_path / "charts",
        auto_warm=False,
    )
    try:
        sandbox.warm_up(blocking=True)
        code = """
import os
import pandas as pd
import matplotlib.pyplot as plt

data_path = os.path.join(os.environ["DATA_DIR"], "sales_2024.csv")
df = pd.read_csv(data_path)
q4_east = df[(df["quarter"] == "2024Q4") & (df["region"] == "华东")]["revenue_wan"].sum()
print(f"q4_east_revenue={q4_east:.1f}")

region_totals = df.groupby("region")["revenue_wan"].sum()
ax = region_totals.plot(kind="bar", title="2024年各区域总营收（万元）")
ax.set_ylabel("营收（万元）")
out_png = os.path.join(os.environ["CHART_OUTPUT_DIR"], "region_revenue.png")
plt.savefig(out_png, dpi=120, bbox_inches="tight")
plt.close()
"""
        res = sandbox.execute(code, input_files=[str(csv_path)])
        assert res.success, f"Sandbox failed: {res.stderr}"
        assert res.used_warm_container is True
        # 598.4 + 292.5 = 890.9
        assert "q4_east_revenue=890.9" in res.stdout
        assert len(res.generated_charts) == 1
        chart_file = Path(res.generated_charts[0])
        assert chart_file.exists() and chart_file.stat().st_size > 1000
    finally:
        sandbox.close()


@pytest.mark.skipif(
    not _docker_image_ready(),
    reason="Docker sandbox image deep-research-sandbox:latest not built or Docker daemon unavailable",
)
def test_docker_kernel_blocks_attacks_even_when_ast_is_bypassed(tmp_path: Path) -> None:
    """Prove OS kernel enforces isolation even if Python AST pre-check is completely disabled."""
    csv_path = Path("data/samples/sales_2024.csv")
    sandbox = DockerWarmPoolSandbox(
        pool_size=0,
        timeout_seconds=2,
        chart_output_root=tmp_path / "charts",
        enable_ast_precheck=False,  # Deliberately bypass AST to test raw Linux kernel security!
    )
    try:
        # 1. Verify non-root execution (uid=1000)
        uid_res = sandbox.execute("import os; print(f'uid={os.getuid()}')")
        assert uid_res.success
        assert "uid=1000" in uid_res.stdout

        # 2. Verify --network=none blocks outbound sockets at kernel level
        net_res = sandbox.execute(
            "import socket; socket.create_connection(('8.8.8.8', 53), timeout=1)"
        )
        assert not net_res.success
        assert "Network is unreachable" in net_res.stderr or "OSError" in net_res.stderr

        # 3. Verify --read-only rootfs blocks writing to /etc
        ro_res = sandbox.execute("open('/etc/pwned', 'w').write('hack')")
        assert not ro_res.success
        assert "Read-only file system" in ro_res.stderr or "Permission" in ro_res.stderr

        # 4. Verify input CSV is injected read-only (0o444)
        tamper_res = sandbox.execute(
            "open('/workspace/data/sales_2024.csv', 'a').write('tampered')",
            input_files=[str(csv_path)],
        )
        assert not tamper_res.success
        assert "PermissionError" in tamper_res.stderr

        # 5. Verify hard wall-clock timeout kills infinite loops
        loop_res = sandbox.execute("while True:\n    pass")
        assert not loop_res.success
        assert "TimeoutError" in loop_res.stderr
    finally:
        sandbox.close()
