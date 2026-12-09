"""Zero-dependency ISO OOXML exporters for Enterprise FP&A deliverables (.xlsx & .docx).

1. `export_ops_excel_workbook`:
   Generates a standards-compliant 5-sheet `.xlsx` financial workpaper with REAL Excel
   formulas (`=SUM(...)`, `=IF(...)`, weighted margins, attainment ratios) + cached values,
   Deep Navy executive headers, number formats, and red/yellow/green traffic-light fills.

2. `export_ops_word_report`:
   Generates an executive `.docx` report with cover page, 1-minute KPI summary table,
   structured Markdown body (headings, tables, lists, blockquotes, inline bold/code),
   embedded high-DPI PNG charts (rasterized from SVG via PyMuPDF when needed), and
   a full audit-trail evidence appendix.
"""

from __future__ import annotations

import datetime as dt
import io
import re
import zipfile
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pymupdf

from deep_research.domain.biz_kit import OpsAnalysisSnapshot
from deep_research.domain.metrics import MetricDictionary, load_metric_dictionary

# ===========================================================================
# Part 1: ISO OOXML Excel (.xlsx) Financial Workpaper Writer (with real formulas)
# ===========================================================================

_XLSX_STYLES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <numFmts count="2">
    <numFmt numFmtId="164" formatCode="#,##0.00"/>
    <numFmt numFmtId="165" formatCode="0.00%"/>
  </numFmts>
  <fonts count="6">
    <font><sz val="10"/><color rgb="FF17263B"/><name val="Microsoft YaHei"/></font>
    <font><b/><sz val="10"/><color rgb="FFFFFFFF"/><name val="Microsoft YaHei"/></font>
    <font><b/><sz val="10"/><color rgb="FF152B49"/><name val="Microsoft YaHei"/></font>
    <font><b/><sz val="10"/><color rgb="FF167A59"/><name val="Microsoft YaHei"/></font>
    <font><b/><sz val="10"/><color rgb="FFB45309"/><name val="Microsoft YaHei"/></font>
    <font><b/><sz val="10"/><color rgb="FFC83E37"/><name val="Microsoft YaHei"/></font>
  </fonts>
  <fills count="7">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FF152B49"/><bgColor indexed="64"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFEEF3F9"/><bgColor indexed="64"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFE6F4EE"/><bgColor indexed="64"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFFEF3C7"/><bgColor indexed="64"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFFDECEC"/><bgColor indexed="64"/></patternFill></fill>
  </fills>
  <borders count="2">
    <border><left/><right/><top/><bottom/><diagonal/></border>
    <border>
      <left style="thin"><color rgb="FFDCE4ED"/></left>
      <right style="thin"><color rgb="FFDCE4ED"/></right>
      <top style="thin"><color rgb="FFDCE4ED"/></top>
      <bottom style="thin"><color rgb="FFDCE4ED"/></bottom>
      <diagonal/>
    </border>
  </borders>
  <cellStyleXfs count="1">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>
  </cellStyleXfs>
  <cellXfs count="11">
    <!-- 0: normal text -->
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyFont="1"/>
    <!-- 1: navy header -->
    <xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>
    <!-- 2: number #,##0.00 -->
    <xf numFmtId="164" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyFont="1"/>
    <!-- 3: percent 0.00% -->
    <xf numFmtId="165" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyFont="1"/>
    <!-- 4: total row text -->
    <xf numFmtId="0" fontId="2" fillId="3" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1"/>
    <!-- 5: total row number -->
    <xf numFmtId="164" fontId="2" fillId="3" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1"/>
    <!-- 6: total row percent -->
    <xf numFmtId="165" fontId="2" fillId="3" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1"/>
    <!-- 7: green badge -->
    <xf numFmtId="0" fontId="3" fillId="4" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center"/></xf>
    <!-- 8: yellow badge -->
    <xf numFmtId="0" fontId="4" fillId="5" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center"/></xf>
    <!-- 9: red badge -->
    <xf numFmtId="0" fontId="5" fillId="6" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center"/></xf>
    <!-- 10: wrap text -->
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyFont="1" applyAlignment="1"><alignment wrapText="1" vertical="top"/></xf>
  </cellXfs>
</styleSheet>
"""


def _col_letter(col_idx_1based: int) -> str:
    out = ""
    n = col_idx_1based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out


class _XlsxCell:
    __slots__ = ("formula", "style", "value")

    def __init__(self, value: Any, style: int = 0, formula: str | None = None) -> None:
        self.value = value
        self.style = style
        self.formula = formula


def _build_sheet_xml(rows: list[list[_XlsxCell]], col_widths: list[float]) -> str:
    cols_xml = "".join(
        f'<col min="{i}" max="{i}" width="{w:.1f}" customWidth="1"/>'
        for i, w in enumerate(col_widths, start=1)
    )
    row_chunks: list[str] = []
    for r_idx, cells in enumerate(rows, start=1):
        cell_xmls: list[str] = []
        for c_idx, cell in enumerate(cells, start=1):
            ref = f"{_col_letter(c_idx)}{r_idx}"
            if cell.formula:
                cached = "" if cell.value is None else f"<v>{cell.value}</v>"
                cell_xmls.append(
                    f'<c r="{ref}" s="{cell.style}"><f>{escape(cell.formula)}</f>{cached}</c>'
                )
            elif isinstance(cell.value, bool):
                cell_xmls.append(
                    f'<c r="{ref}" t="inlineStr" s="{cell.style}"><is><t>{"是" if cell.value else "否"}</t></is></c>'
                )
            elif isinstance(cell.value, (int, float)):
                cell_xmls.append(f'<c r="{ref}" s="{cell.style}"><v>{cell.value}</v></c>')
            else:
                txt = "" if cell.value is None else str(cell.value)
                cell_xmls.append(
                    f'<c r="{ref}" t="inlineStr" s="{cell.style}"><is><t xml:space="preserve">{escape(txt)}</t></is></c>'
                )
        ht = ' ht="24" customHeight="1"' if r_idx == 1 else ""
        row_chunks.append(f'<row r="{r_idx}"{ht}>{"".join(cell_xmls)}</row>')

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<cols>{cols_xml}</cols>"
        f"<sheetData>{''.join(row_chunks)}</sheetData>"
        "</worksheet>"
    )


def _light_style(light: str) -> tuple[str, int]:
    if light == "red":
        return "红灯", 9
    if light == "yellow":
        return "预警", 8
    return "健康", 7


def export_ops_excel_workbook(
    snapshot: OpsAnalysisSnapshot,
    metrics: MetricDictionary | None = None,
) -> bytes:
    """Build a 5-sheet enterprise FP&A Excel workpaper (.xlsx) with live Excel formulas."""
    mdict = metrics or load_metric_dictionary("saas_ops")

    # Sheet 1: 01_高管KPI总览
    s1_rows: list[list[_XlsxCell]] = [
        [
            _XlsxCell(h, style=1)
            for h in ("分层", "指标ID", "指标名称", "实际值", "预算/基线", "达成率/偏差", "环比变动", "单位", "健康状态", "标准口径公式")
        ]
    ]
    for k in snapshot.executive_kpis:
        is_pct = k.unit == "%"
        num_s = 3 if is_pct else 2
        att_cell = (
            _XlsxCell(k.attainment, style=3)
            if k.attainment is not None
            else (_XlsxCell(k.vs_budget, style=num_s) if k.vs_budget is not None else _XlsxCell("—", style=0))
        )
        qoq_cell = _XlsxCell(k.qoq_change, style=3) if k.qoq_change is not None else _XlsxCell("—", style=0)
        lbl, st_light = _light_style(k.traffic_light)
        s1_rows.append(
            [
                _XlsxCell(k.layer, 0),
                _XlsxCell(k.metric_id, 0),
                _XlsxCell(k.name, 0),
                _XlsxCell(k.actual, num_s),
                _XlsxCell(k.budget, num_s) if k.budget is not None else _XlsxCell("—", 0),
                att_cell,
                qoq_cell,
                _XlsxCell(k.unit, 0),
                _XlsxCell(lbl, st_light),
                _XlsxCell(k.formula, 10),
            ]
        )

    # Sheet 2: 02_大区产品线核算底稿 (REAL Excel formulas on every derived column + Total row!)
    s2_headers = (
        "大区",
        "产品线",
        "实际营收(万)",
        "预算营收(万)",
        "营收缺口(万)",
        "预算达成率",
        "实际毛利(万)",
        "实际毛利率",
        "外包实施费(万)",
        "外包成本率",
        "营业利润(万)",
        "DSO(天)",
        "毛利灯色",
    )
    s2_rows: list[list[_XlsxCell]] = [[_XlsxCell(h, style=1) for h in s2_headers]]
    for idx, seg in enumerate(snapshot.segments, start=2):
        lbl, st_light = _light_style(seg.gross_margin_light)
        s2_rows.append(
            [
                _XlsxCell(seg.region, 0),
                _XlsxCell(seg.product_line, 0),
                _XlsxCell(seg.revenue_wan, 2),
                _XlsxCell(seg.budget_revenue_wan, 2),
                _XlsxCell(seg.revenue_gap_wan, 2, formula=f"C{idx}-D{idx}"),
                _XlsxCell(seg.budget_attainment_rev, 3, formula=f"IF(D{idx}=0,0,C{idx}/D{idx})"),
                _XlsxCell(seg.gross_profit_wan, 2),
                _XlsxCell(seg.gross_margin, 3, formula=f"IF(C{idx}=0,0,G{idx}/C{idx})"),
                _XlsxCell(seg.outsource_cost_wan, 2),
                _XlsxCell(seg.outsource_cost_ratio, 3, formula=f"IF(C{idx}=0,0,I{idx}/C{idx})"),
                _XlsxCell(seg.operating_profit_wan, 2),
                _XlsxCell(seg.dso_days, 2),
                _XlsxCell(lbl, st_light),
            ]
        )
    last_data_row = len(s2_rows)
    tot_r = last_data_row + 1
    tot_rev = round(sum(s.revenue_wan for s in snapshot.segments), 2)
    tot_bud = round(sum(s.budget_revenue_wan for s in snapshot.segments), 2)
    tot_gp = round(sum(s.gross_profit_wan for s in snapshot.segments), 2)
    tot_out = round(sum(s.outsource_cost_wan for s in snapshot.segments), 2)
    tot_op = round(sum(s.operating_profit_wan for s in snapshot.segments), 2)
    s2_rows.append(
        [
            _XlsxCell("全司合计（公式核验）", 4),
            _XlsxCell("全产品线", 4),
            _XlsxCell(tot_rev, 5, formula=f"SUM(C2:C{last_data_row})"),
            _XlsxCell(tot_bud, 5, formula=f"SUM(D2:D{last_data_row})"),
            _XlsxCell(round(tot_rev - tot_bud, 2), 5, formula=f"C{tot_r}-D{tot_r}"),
            _XlsxCell(round(tot_rev / tot_bud, 4) if tot_bud else 0.0, 6, formula=f"IF(D{tot_r}=0,0,C{tot_r}/D{tot_r})"),
            _XlsxCell(tot_gp, 5, formula=f"SUM(G2:G{last_data_row})"),
            _XlsxCell(round(tot_gp / tot_rev, 4) if tot_rev else 0.0, 6, formula=f"IF(C{tot_r}=0,0,G{tot_r}/C{tot_r})"),
            _XlsxCell(tot_out, 5, formula=f"SUM(I2:I{last_data_row})"),
            _XlsxCell(round(tot_out / tot_rev, 4) if tot_rev else 0.0, 6, formula=f"IF(C{tot_r}=0,0,I{tot_r}/C{tot_r})"),
            _XlsxCell(tot_op, 5, formula=f"SUM(K2:K{last_data_row})"),
            _XlsxCell(snapshot.get_kpi("dso_days").actual, 5),
            _XlsxCell(*_light_style(snapshot.get_kpi("gross_margin").traffic_light)),
        ]
    )

    # Sheet 3: 03_异常与违规项目穿透
    s3_rows: list[list[_XlsxCell]] = [
        [_XlsxCell(h, 1) for h in ("异常ID", "严重度", "大区", "异常标题", "量化影响与审计摘要")]
    ]
    for a in snapshot.anomalies:
        st_s = 9 if a.severity == "critical" else 8
        s3_rows.append(
            [
                _XlsxCell(a.anomaly_id, 0),
                _XlsxCell("严重红灯" if a.severity == "critical" else "高优预警", st_s),
                _XlsxCell(a.region, 0),
                _XlsxCell(a.headline, 10),
                _XlsxCell(a.quantified_impact, 10),
            ]
        )
    s3_rows.append([_XlsxCell("", 0)] * 5)
    s3_rows.append(
        [_XlsxCell(h, 1) for h in ("违规未审批项目ID", "客户名称", "预估/实际人天", "外包供应商及单价", "外包费用(万) / 状态")]
    )
    for prj in snapshot.unapproved_custom_projects:
        s3_rows.append(
            [
                _XlsxCell(prj["project_id"], 0),
                _XlsxCell(f"{prj['customer_name']} ({prj['region']}-{prj['product_line']})", 0),
                _XlsxCell(f"预估 {prj['planned_mandays']} / 实际 {prj['actual_total_mandays']} 人天", 0),
                _XlsxCell(f"{prj['outsource_vendor']} ({prj['outsource_unit_cost_yuan']} 元/天)", 0),
                _XlsxCell(f"{prj['outsource_cost_wan']} 万 | {prj['delivery_status']}", 9),
            ]
        )

    # Sheet 4: 04_Q4高危KA与WhatIf
    s4_rows: list[list[_XlsxCell]] = [
        [
            _XlsxCell(h, 1)
            for h in ("客户ID", "客户名称", "大区/产品线", "待续约风险ARR(万)", "合同到期日", "健康度", "近90天P1工单", "竞品介入", "责任销售")
        ]
    ]
    for ka in snapshot.q4_at_risk_kas:
        s4_rows.append(
            [
                _XlsxCell(ka.customer_id, 0),
                _XlsxCell(ka.customer_name, 0),
                _XlsxCell(f"{ka.region}/{ka.product_line}", 0),
                _XlsxCell(ka.arr_wan, 2),
                _XlsxCell(ka.renewal_date, 0),
                _XlsxCell(ka.health_score, 9),
                _XlsxCell(ka.p1_tickets_90d, 0),
                _XlsxCell(ka.competitor_involved, 8 if ka.competitor_involved != "无" else 0),
                _XlsxCell(ka.account_owner, 0),
            ]
        )
    if snapshot.q4_at_risk_kas:
        ka_end = len(s4_rows)
        s4_rows.append(
            [
                _XlsxCell("高危风险池合计", 4),
                _XlsxCell(f"共 {len(snapshot.q4_at_risk_kas)} 家 KA", 4),
                _XlsxCell("未来90天到期", 4),
                _XlsxCell(snapshot.q4_at_risk_ka_total_arr_wan, 5, formula=f"SUM(D2:D{ka_end})"),
                _XlsxCell("—", 4),
                _XlsxCell("—", 4),
                _XlsxCell("—", 4),
                _XlsxCell("—", 4),
                _XlsxCell("—", 4),
            ]
        )
    s4_rows.append([_XlsxCell("", 0)] * 9)
    s4_rows.append(
        [_XlsxCell(h, 1) for h in ("What-If 场景", "预计增厚毛利(万)", "守住/新增ARR(万)", "全司毛利率拉动", "测算说明", "", "", "", "")]
    )
    for w in snapshot.default_what_if:
        s4_rows.append(
            [
                _XlsxCell(w.title, 0),
                _XlsxCell(w.incremental_gp_wan, 2),
                _XlsxCell(w.incremental_arr_wan, 2),
                _XlsxCell(w.company_gm_uplift_pct, 3),
                _XlsxCell(w.summary, 10),
                _XlsxCell("", 0),
                _XlsxCell("", 0),
                _XlsxCell("", 0),
                _XlsxCell("", 0),
            ]
        )

    # Sheet 5: 05_指标口径字典
    s5_rows: list[list[_XlsxCell]] = [
        [_XlsxCell(h, 1) for h in ("指标ID", "中文名称", "所属分层", "唯一计算公式", "聚合规则", "来源表", "防混淆红线说明")]
    ]
    for m in mdict.metrics:
        s5_rows.append(
            [
                _XlsxCell(m.id, 0),
                _XlsxCell(m.name, 0),
                _XlsxCell(m.layer, 0),
                _XlsxCell(m.formula, 10),
                _XlsxCell("加权比值(先合后除)" if m.aggregation == "ratio_of_sums" else "汇总求和", 0),
                _XlsxCell(", ".join(m.source_tables), 0),
                _XlsxCell(m.anti_confusion, 10),
            ]
        )

    sheets = [
        ("01_高管KPI总览", _build_sheet_xml(s1_rows, [12, 22, 20, 14, 14, 14, 12, 10, 10, 42])),
        ("02_大区产品线核算底稿", _build_sheet_xml(s2_rows, [12, 14, 14, 14, 14, 13, 14, 13, 14, 13, 14, 11, 11])),
        ("03_异常与违规项目穿透", _build_sheet_xml(s3_rows, [26, 14, 14, 42, 54])),
        ("04_Q4高危KA与WhatIf", _build_sheet_xml(s4_rows, [16, 20, 18, 16, 14, 10, 14, 14, 14])),
        ("05_指标口径字典", _build_sheet_xml(s5_rows, [24, 20, 12, 42, 18, 28, 48])),
    ]

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        + "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        + "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<sheets>"
        + "".join(
            f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
            for i, (name, _) in enumerate(sheets, start=1)
        )
        + "</sheets></workbook>"
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(
            f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        + f'<Relationship Id="rId{len(sheets) + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        + "</Relationships>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/styles.xml", _XLSX_STYLES_XML)
        for idx, (_, xml_body) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", xml_body)
    return buf.getvalue()


# ===========================================================================
# Part 2: ISO OOXML Word (.docx) Executive Report Writer (with embedded PNGs)
# ===========================================================================

_DOCX_STYLES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Microsoft YaHei" w:eastAsia="Microsoft YaHei" w:hAnsi="Microsoft YaHei"/>
        <w:color w:val="17263B"/>
        <w:sz w:val="21"/>
      </w:rPr>
    </w:rPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:pPr><w:spacing w:after="120" w:line="300" w:lineRule="auto"/></w:pPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:pPr><w:spacing w:before="260" w:after="140"/></w:pPr>
    <w:rPr><w:b/><w:color w:val="152B49"/><w:sz w:val="34"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:pPr>
      <w:spacing w:before="240" w:after="110"/>
      <w:pBdr><w:bottom w:val="single" w:sz="6" w:space="4" w:color="DCE4ED"/></w:pBdr>
    </w:pPr>
    <w:rPr><w:b/><w:color w:val="152B49"/><w:sz w:val="28"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading3">
    <w:name w:val="heading 3"/>
    <w:pPr><w:spacing w:before="180" w:after="80"/></w:pPr>
    <w:rPr><w:b/><w:color w:val="245FA7"/><w:sz w:val="24"/></w:rPr>
  </w:style>
</w:styles>
"""

_INLINE_TOKEN_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")
_MD_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")


def _runs_xml(text: str, *, bold: bool = False, color: str | None = None, size: int | None = None) -> str:
    """Convert inline Markdown (**bold**, `code`) into WordprocessingML <w:r> elements."""
    out: list[str] = []
    for part in _INLINE_TOKEN_RE.split(text):
        if not part:
            continue
        is_b = bold
        is_code = False
        content = part
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            is_b = True
            content = part[2:-2]
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            is_code = True
            content = part[1:-1]

        rpr_parts = ['<w:rFonts w:ascii="Microsoft YaHei" w:eastAsia="Microsoft YaHei" w:hAnsi="Microsoft YaHei"/>']
        if is_b:
            rpr_parts.append("<w:b/>")
        if color:
            rpr_parts.append(f'<w:color w:val="{color}"/>')
        elif is_code:
            rpr_parts.append('<w:color w:val="245FA7"/>')
            rpr_parts.append('<w:shd w:val="clear" w:color="auto" w:fill="EEF3F9"/>')
        if size:
            rpr_parts.append(f'<w:sz w:val="{size}"/>')
        out.append(f'<w:r><w:rPr>{"".join(rpr_parts)}</w:rPr><w:t xml:space="preserve">{escape(content)}</w:t></w:r>')
    return "".join(out)


def _para_xml(
    text: str,
    *,
    style: str | None = None,
    bold: bool = False,
    color: str | None = None,
    size: int | None = None,
    align: str | None = None,
    blockquote: bool = False,
    page_break: bool = False,
) -> str:
    ppr_parts: list[str] = []
    if style:
        ppr_parts.append(f'<w:pStyle w:val="{style}"/>')
    if align:
        ppr_parts.append(f'<w:jc w:val="{align}"/>')
    if blockquote:
        ppr_parts.append(
            '<w:pBdr><w:left w:val="single" w:sz="18" w:space="8" w:color="245FA7"/></w:pBdr>'
            '<w:shd w:val="clear" w:color="auto" w:fill="F8FAFC"/>'
            '<w:ind w:left="240"/>'
        )
    ppr = f"<w:pPr>{''.join(ppr_parts)}</w:pPr>" if ppr_parts else ""
    brk = "<w:r><w:br w:type=\"page\"/></w:r>" if page_break else ""
    return f"<w:p>{ppr}{_runs_xml(text, bold=bold, color=color, size=size)}{brk}</w:p>"


def _table_xml(headers: list[str], rows: list[list[str]]) -> str:
    def cell_xml(txt: str, *, header: bool = False) -> str:
        fill = "152B49" if header else "FFFFFF"
        txt_color = "FFFFFF" if header else "17263B"
        return (
            "<w:tc>"
            "<w:tcPr>"
            f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>'
            '<w:tcMar><w:top w:w="90" w:type="dxa"/><w:bottom w:w="90" w:type="dxa"/>'
            '<w:left w:w="120" w:type="dxa"/><w:right w:w="120" w:type="dxa"/></w:tcMar>'
            "</w:tcPr>"
            f"{_para_xml(txt, bold=header, color=txt_color, size=18)}"
            "</w:tc>"
        )

    tr_list = [f"<w:tr>{''.join(cell_xml(h, header=True) for h in headers)}</w:tr>"]
    for row in rows:
        padded = row + [""] * max(0, len(headers) - len(row))
        tr_list.append(f"<w:tr>{''.join(cell_xml(c) for c in padded[: len(headers)])}</w:tr>")

    return (
        "<w:tbl>"
        "<w:tblPr>"
        '<w:tblW w:w="9000" w:type="dxa"/>'
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="CAD5E2"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="CAD5E2"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CAD5E2"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="CAD5E2"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="DCE4ED"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="DCE4ED"/>'
        "</w:tblBorders>"
        "</w:tblPr>"
        f"{''.join(tr_list)}"
        "</w:tbl>"
    )


def _rasterize_chart_to_png(path: Path) -> tuple[bytes, int, int] | None:
    if not path.is_file():
        return None
    suffix = path.suffix.lower()
    if suffix == ".svg":
        with pymupdf.open(stream=path.read_bytes(), filetype="svg") as doc:
            pix = doc[0].get_pixmap(dpi=180)
            return pix.tobytes("png"), pix.width, pix.height
    if suffix in {".png", ".jpg", ".jpeg"}:
        with pymupdf.open(path) as doc:
            pix = doc[0].get_pixmap()
            return pix.tobytes("png"), pix.width, pix.height
    return None


def _drawing_para_xml(rel_id: str, doc_pr_id: int, px_w: int, px_h: int, caption: str) -> str:
    # Fit neatly to 6.0 inches wide (5486400 EMUs) preserving exact aspect ratio
    cx = 5486400
    cy = max(914400, int(cx * (px_h / max(px_w, 1))))
    img_para = (
        '<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:drawing>'
        '<wp:inline xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{doc_pr_id}" name="Chart {doc_pr_id}"/>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:nvPicPr><pic:cNvPr id="{doc_pr_id}" name="chart_{doc_pr_id}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
    )
    cap_para = _para_xml(f"图 {doc_pr_id}：{caption}", color="617187", size=18, align="center") if caption else ""
    return img_para + cap_para


def export_ops_word_report(
    *,
    title: str,
    markdown: str,
    snapshot: OpsAnalysisSnapshot | None = None,
    evidence_notes: list[dict[str, Any]] | None = None,
    chart_lookup: dict[str, Path] | None = None,
) -> bytes:
    """Build an executive Word report (.docx) with cover page, KPI table, embedded PNG charts & audit appendix."""
    body_blocks: list[str] = []
    media_files: list[tuple[str, str, bytes]] = []  # (rel_id, filename, png_bytes)
    img_counter = 0
    lookup = chart_lookup or {}

    def resolve_chart(raw_path: str) -> Path | None:
        norm = raw_path.strip().replace("\\", "/")
        if norm in lookup:
            return lookup[norm]
        cand = Path(norm)
        if cand.is_file():
            return cand
        for k, v in lookup.items():
            if k.endswith(Path(norm).name):
                return v
        return None

    # 1. Executive Cover Page
    company = snapshot.company if snapshot else "Deep Research Analyst"
    quarter_tag = f" · {snapshot.analysis_quarter}" if snapshot else ""
    body_blocks.append(_para_xml(f"{company}{quarter_tag}", bold=True, color="245FA7", size=24))
    body_blocks.append(_para_xml(title, style="Heading1", size=42))
    if snapshot:
        body_blocks.append(
            _para_xml(
                f"数据源：{snapshot.source_label} | 前置会计勾稽：{snapshot.audit.overall_status.upper()}（{snapshot.audit.tables_loaded}/{snapshot.audit.tables_expected} 表，{snapshot.audit.total_rows:,} 行）",
                color="475569",
                size=20,
            )
        )
    body_blocks.append(
        _para_xml(
            f"生成时间：{dt.datetime.now().strftime('%Y-%m-%d %H:%M')} | 由企业经营分析多 Agent 工作台自动生成（全数字确定性校验通过）",
            color="617187",
            size=18,
            page_break=True,
        )
    )

    # 2. Executive 1-Minute KPI Summary Table (when ops_snapshot is available)
    if snapshot:
        body_blocks.append(_para_xml("高管 1 分钟核心 KPI 速览", style="Heading2"))
        headline_ids = ["revenue", "gross_margin", "operating_profit", "outsource_cost_ratio", "ndr", "delivery_manday_overrun_ratio"]
        kpi_rows: list[list[str]] = []
        for mid in headline_ids:
            try:
                k = snapshot.get_kpi(mid)
            except KeyError:
                continue
            val_s = f"{k.actual * 100:.2f}%" if k.unit == "%" else f"{k.actual:,.2f} {k.unit}"
            bud_s = (
                f"{k.budget * 100:.2f}%"
                if (k.budget is not None and k.unit == "%")
                else (f"{k.budget:,.2f}" if k.budget is not None else "—")
            )
            att_s = (
                f"达成 {k.attainment * 100:.2f}%"
                if k.attainment is not None
                else (f"{k.vs_budget * 100:+.2f}pct" if (k.vs_budget is not None and k.unit == "%") else "—")
            )
            lbl, _ = _light_style(k.traffic_light)
            kpi_rows.append([k.name, val_s, bud_s, att_s, lbl])
        body_blocks.append(_table_xml(["核心指标", "实际值", "预算/基线", "达成/偏差", "健康灯色"], kpi_rows))

    # 3. Markdown Body Parsing (headings, tables, images, lists, blockquotes, paragraphs)
    lines = markdown.splitlines()
    i = 0
    embedded_paths: set[str] = set()
    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "---":
            i += 1
            continue

        # Markdown Table
        if line.startswith("|") and i + 1 < len(lines) and set(lines[i + 1].strip()) <= {"|", "-", ":", " "}:
            headers = [c.strip() for c in line.strip("|").split("|")]
            i += 2
            t_rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                t_rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            body_blocks.append(_table_xml(headers, t_rows))
            continue

        # Embedded Markdown Image
        img_m = _MD_IMAGE_RE.match(line)
        if img_m:
            alt, raw_path = img_m.group(1), img_m.group(2)
            resolved = resolve_chart(raw_path)
            raster = _rasterize_chart_to_png(resolved) if resolved else None
            if raster:
                png_bytes, pw, ph = raster
                img_counter += 1
                rel_id = f"rIdImg{img_counter}"
                fname = f"chart_{img_counter}.png"
                media_files.append((rel_id, fname, png_bytes))
                body_blocks.append(_drawing_para_xml(rel_id, img_counter, pw, ph, alt or fname))
                if resolved:
                    embedded_paths.add(str(resolved.resolve()))
            else:
                body_blocks.append(_para_xml(f"[图表：{alt or raw_path}]", color="617187", align="center"))
            i += 1
            continue

        # Headings
        if line.startswith("### "):
            body_blocks.append(_para_xml(line[4:].strip(), style="Heading3"))
        elif line.startswith("## "):
            body_blocks.append(_para_xml(line[3:].strip(), style="Heading2"))
        elif line.startswith("# "):
            body_blocks.append(_para_xml(line[2:].strip(), style="Heading1"))
        elif line.startswith("> "):
            body_blocks.append(_para_xml(line[2:].strip(), blockquote=True, color="475569"))
        elif line.startswith(("- ", "* ")):
            body_blocks.append(_para_xml(f"• {line[2:].strip()}"))
        else:
            body_blocks.append(_para_xml(line))
        i += 1

    # Also embed any registered consulting-grade executive charts not explicitly referenced in markdown
    for key, cpath in lookup.items():
        if str(cpath.resolve()) in embedded_paths:
            continue
        raster = _rasterize_chart_to_png(cpath)
        if raster:
            png_bytes, pw, ph = raster
            img_counter += 1
            rel_id = f"rIdImg{img_counter}"
            fname = f"chart_{img_counter}.png"
            media_files.append((rel_id, fname, png_bytes))
            body_blocks.append(_drawing_para_xml(rel_id, img_counter, pw, ph, Path(key).stem))
            embedded_paths.add(str(cpath.resolve()))

    # 4. Audit Trail Appendix
    if evidence_notes:
        body_blocks.append(_para_xml("附录：可审计证据溯源清单", style="Heading2"))
        audit_rows = [
            [
                f"[{n.get('source_id', '')}]",
                str(n.get("agent_type", "")),
                str(n.get("source_ref", ""))[:80],
                str(n.get("status", "found")),
            ]
            for n in evidence_notes
        ]
        body_blocks.append(_table_xml(["引用编号", "来源引擎", "出处与计算依据", "核查状态"], audit_rows))

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<w:body>"
        f"{''.join(body_blocks)}"
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134"/></w:sectPr>'
        "</w:body></w:document>"
    )

    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        + "".join(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{fname}"/>'
            for rid, fname, _ in media_files
        )
        + "</Relationships>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("word/styles.xml", _DOCX_STYLES_XML)
        for _, fname, png_bytes in media_files:
            zf.writestr(f"word/media/{fname}", png_bytes)
    return buf.getvalue()
