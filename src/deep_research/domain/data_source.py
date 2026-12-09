"""Unified read-only enterprise data connector supporting SQLite DB and multi-CSV sources."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from deep_research.domain.metrics import MetricDictionary, load_metric_dictionary

SourceKind = Literal["sqlite", "csv_dir", "file_list"]

_INT_COLUMNS = frozenset(
    {
        "budget_new_customers",
        "health_score",
        "p1_tickets_90d",
        "overdue_days",
        "planned_mandays",
        "actual_internal_mandays",
        "outsource_mandays",
        "outsource_unit_cost_yuan",
        "seats_purchased",
        "seats_active",
        "monthly_active_days",
        "p1_tickets",
        "p2_tickets",
        "sales_hc",
        "presales_hc",
        "delivery_hc",
        "cs_hc",
        "total_hc",
        "monthly_attrition_count",
    }
)

_FLOAT_COLUMNS = frozenset(
    {
        "budget_revenue_wan",
        "forecast_revenue_wan",
        "budget_gross_profit_wan",
        "budget_gross_margin",
        "budget_sales_expense_wan",
        "budget_ndr",
        "amount_wan",
        "revenue_wan",
        "subscription_rev_wan",
        "implementation_rev_wan",
        "bookings_wan",
        "cash_collected_wan",
        "ar_ending_wan",
        "cloud_cost_wan",
        "delivery_labor_cost_wan",
        "outsource_cost_wan",
        "sales_expense_wan",
        "rd_expense_wan",
        "ga_expense_wan",
        "start_arr_wan",
        "end_arr_wan",
        "arr_delta_wan",
        "list_price_wan",
        "discount_rate",
        "invoice_amount_wan",
        "paid_amount_wan",
        "outstanding_wan",
        "seat_utilization",
        "avg_resolve_hours",
        "monthly_payroll_wan",
    }
)

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|TRIGGER)\b",
    re.IGNORECASE,
)


def _coerce_value(col: str, val: Any) -> Any:
    if val is None or val == "":
        return ""
    if col in _INT_COLUMNS:
        try:
            return int(float(val))
        except (TypeError, ValueError):
            return val
    if col in _FLOAT_COLUMNS:
        try:
            return float(val)
        except (TypeError, ValueError):
            return val
    return str(val)


def _coerce_row(row: dict[str, Any]) -> dict[str, Any]:
    return {k: _coerce_value(k, v) for k, v in row.items()}


def _validate_readonly_sql(sql: str) -> str:
    cleaned = sql.strip()
    if not cleaned:
        raise ValueError("SQL query must not be empty")
    # Strip trailing semicolon only; disallow multiple statements
    no_trailing = cleaned.rstrip(";").strip()
    if ";" in no_trailing:
        raise ValueError("Multiple SQL statements are not permitted in read-only mode")
    upper = no_trailing.lstrip("(").upper()
    if not upper.startswith(("SELECT", "WITH")):
        raise ValueError("Only SELECT / WITH read-only queries are permitted")
    if _FORBIDDEN_SQL_RE.search(no_trailing):
        raise ValueError("Forbidden write/DDL/PRAGMA keyword detected in read-only SQL")
    return no_trailing


class EnterpriseDataStore:
    """Unified read-only interface over either a SQLite database or CSV table files."""

    def __init__(
        self,
        *,
        source_kind: SourceKind,
        source_label: str,
        metrics: MetricDictionary,
        tables: dict[str, list[dict[str, Any]]],
        sqlite_path: Path | None = None,
    ) -> None:
        self.source_kind = source_kind
        self.source_label = source_label
        self.metrics = metrics
        self._tables = tables
        self.sqlite_path = sqlite_path

    @classmethod
    def from_sqlite(
        cls,
        db_path: Path | str,
        metrics: MetricDictionary | None = None,
    ) -> EnterpriseDataStore:
        path = Path(db_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"SQLite database not found: {path}")
        mdict = metrics or load_metric_dictionary("saas_ops")
        uri = f"file:{path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        tables: dict[str, list[dict[str, Any]]] = {}
        try:
            conn.execute("PRAGMA query_only = ON;")
            existing = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
                ).fetchall()
            }
            for table_name in mdict.tables:
                if table_name in existing:
                    rows = conn.execute(f'SELECT * FROM "{table_name}"').fetchall()
                    tables[table_name] = [_coerce_row(dict(r)) for r in rows]
        finally:
            conn.close()

        return cls(
            source_kind="sqlite",
            source_label=f"SQLite({path.name})",
            metrics=mdict,
            tables=tables,
            sqlite_path=path,
        )

    @classmethod
    def from_csv_dir(
        cls,
        tables_dir: Path | str,
        metrics: MetricDictionary | None = None,
    ) -> EnterpriseDataStore:
        directory = Path(tables_dir).resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"CSV directory not found: {directory}")
        mdict = metrics or load_metric_dictionary("saas_ops")
        tables: dict[str, list[dict[str, Any]]] = {}
        for table_name, spec in mdict.tables.items():
            csv_path = directory / spec.filename
            if csv_path.is_file():
                tables[table_name] = cls._load_csv(csv_path)
        return cls(
            source_kind="csv_dir",
            source_label=f"CSVDir({directory.name})",
            metrics=mdict,
            tables=tables,
        )

    @classmethod
    def from_file_paths(
        cls,
        file_paths: Sequence[Path | str],
        metrics: MetricDictionary | None = None,
    ) -> EnterpriseDataStore:
        """Load from an arbitrary uploaded file list (auto-detecting .db or standard CSVs)."""
        mdict = metrics or load_metric_dictionary("saas_ops")
        resolved = [Path(p).resolve() for p in file_paths if Path(p).is_file()]

        # Prefer read-only SQLite database if supplied directly
        for p in resolved:
            if p.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
                return cls.from_sqlite(p, metrics=mdict)

        by_filename = {spec.filename.lower(): name for name, spec in mdict.tables.items()}
        tables: dict[str, list[dict[str, Any]]] = {}
        for p in resolved:
            if p.suffix.lower() != ".csv":
                continue
            fname = p.name.lower()
            matched_name = by_filename.get(fname)
            rows = cls._load_csv(p)
            if matched_name is None and rows:
                # Fallback: match by required-column signature
                cols = set(rows[0].keys())
                for cand_name, spec in mdict.tables.items():
                    if set(spec.required_columns).issubset(cols):
                        matched_name = cand_name
                        break
            if matched_name is not None:
                tables[matched_name] = rows

        return cls(
            source_kind="file_list",
            source_label=f"UploadedFiles({len(tables)} tables)",
            metrics=mdict,
            tables=tables,
        )

    @staticmethod
    def _load_csv(path: Path) -> list[dict[str, Any]]:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            return [_coerce_row(dict(row)) for row in reader]

    def available_tables(self) -> set[str]:
        return set(self._tables.keys())

    def has_table(self, table_name: str) -> bool:
        return table_name in self._tables and len(self._tables[table_name]) > 0

    def get_table(self, table_name: str) -> list[dict[str, Any]]:
        return self._tables.get(table_name, [])

    def row_counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self._tables.items()}

    def execute_readonly_sql(
        self,
        sql: str,
        params: Sequence[Any] = (),
        max_rows: int = 500,
    ) -> list[dict[str, Any]]:
        """Execute a validated read-only SELECT query against the SQLite data source."""
        if self.sqlite_path is None:
            raise RuntimeError("Read-only SQL queries require a SQLite data source")
        safe_sql = _validate_readonly_sql(sql)
        uri = f"file:{self.sqlite_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA query_only = ON;")
            cur = conn.execute(safe_sql, tuple(params))
            rows = cur.fetchmany(max_rows)
            return [dict(r) for r in rows]
        finally:
            conn.close()
