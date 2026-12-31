"""Build the course paper DOCX from the school template and frozen results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import content  # noqa: E402
import omml as om  # noqa: E402


TEMPLATE = Path(r"C:\Users\Administrator\Downloads\2 期末课程论文模版.docx")
MEDIA = HERE / "figures"


def set_run_font(run, size=10.5, east="宋体", ascii_font="Times New Roman", bold=False, italic=False, color=None):
    run.font.name = ascii_font
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def add_rich(paragraph, text, size=10.5, east="宋体", ascii_font="Times New Roman", color=None):
    text = om.apply_inline_markup(text)
    parts = re.split(r"(\*\*.*?\*\*|⟦[A-Za-z0-9_]+⟧)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("⟦") and part.endswith("⟧"):
            tag = part[1:-1]
            paragraph._p.append(om.omath(om.inline_math(tag), display=False))
        else:
            bold = part.startswith("**") and part.endswith("**")
            value = part[2:-2] if bold else part
            run = paragraph.add_run(value)
            set_run_font(run, size=size, east=east, ascii_font=ascii_font, bold=bold, color=color)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def set_cell_margins(cell, top=40, start=70, bottom=40, end=70):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcMar = tcPr.first_child_found_in("w:tcMar")
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tcMar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tcMar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color="A6B4C4", size="4"):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)
        borders.append(element)
    tblPr.append(borders)


def add_table(doc, headers, rows, widths=None, font_size=8.6, highlight_last=False):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False if widths else True
    set_table_borders(table)
    for ic, head in enumerate(headers):
        cell = table.rows[0].cells[ic]
        cell.text = ""
        par = cell.paragraphs[0]
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_before = Pt(0)
        par.paragraph_format.space_after = Pt(0)
        run = par.add_run(head)
        set_run_font(run, size=font_size, east="黑体", bold=True)
        shade(cell, "DCE6F1")
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell)
    for ir, row in enumerate(rows):
        cells = table.add_row().cells
        for ic, value in enumerate(row):
            cell = cells[ic]
            cell.text = ""
            par = cell.paragraphs[0]
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER if ic > 0 or len(headers) <= 2 else WD_ALIGN_PARAGRAPH.LEFT
            par.paragraph_format.space_before = Pt(0)
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            add_rich(par, str(value), size=font_size, east="宋体")
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            if highlight_last and ir == len(rows) - 1:
                shade(cell, "FBEDEC")
    if widths:
        for row in table.rows:
            for idx, width in enumerate(widths):
                row.cells[idx].width = Cm(width)
    for row in table.rows:
        trPr = row._tr.get_or_add_trPr()
        cantSplit = OxmlElement("w:cantSplit")
        trPr.append(cantSplit)
    # Ask Word/LibreOffice to repeat the header row across page breaks.
    trPr = table.rows[0]._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)
    return table


def add_page_field(paragraph):
    run = paragraph.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = " PAGE "
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    textNode = OxmlElement("w:t")
    textNode.text = "2"
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(textNode)
    run._r.append(fldChar3)
    set_run_font(run, size=9, east="宋体", ascii_font="Times New Roman", color="667085")


def replace_text(paragraph, text):
    for r in paragraph.runs:
        r.text = ""
    if paragraph.runs:
        paragraph.runs[0].text = text
    else:
        paragraph.add_run(text)


def rebuild_cover_field(paragraph, label, value, value_size=15):
    for r in list(paragraph.runs):
        r._r.getparent().remove(r._r)
    r1 = paragraph.add_run(label)
    set_run_font(r1, size=15, east="宋体", bold=True)
    r2 = paragraph.add_run("  " + value + "  ")
    set_run_font(r2, size=value_size, east="宋体", bold=False)
    r2.underline = True


def edit_cover(doc, args):
    p = doc.paragraphs
    replace_text(p[3], content.COVER_TITLE_1)
    set_run_font(p[3].runs[0], size=23, east="黑体", bold=True, color="000000")
    replace_text(p[4], content.COVER_TITLE_2)
    set_run_font(p[4].runs[0], size=18, east="黑体", bold=True, color="000000")
    p[3].paragraph_format.line_spacing = 1.15
    p[4].paragraph_format.line_spacing = 1.15
    rebuild_cover_field(p[9], "专    业：", args.major)
    rebuild_cover_field(p[10], "姓    名：", args.name)
    rebuild_cover_field(p[11], "学    号：", args.student_id)
    rebuild_cover_field(p[13], "GitHub网址：", args.github, value_size=11.5)
    rebuild_cover_field(p[14], "拟投期刊：", "无（按课程模板排版）")
    rebuild_cover_field(p[15], "提交日期：", args.date)
    for idx in (9, 10, 11, 13, 14, 15):
        p[idx].paragraph_format.line_spacing = Pt(32)
    # Remove the sample note and the whole sample body; keep the cover and logo.
    for para in list(doc.paragraphs[16:]):
        para._element.getparent().remove(para._element)


def table_specs(report):
    def pct(x):
        return f"{x * 100:.2f}"

    over = report["overall"]
    per = report["per_hop"]
    dataset = {
        "caption": "表 1  MetaQA 数据规模与可执行候选空间",
        "headers": ["跳数", "训练题数", "开发题数", "测试题数", "测试集平均候选数", "测试集候选数范围"],
        "rows": [
            ["1-hop", "96,106", "9,992", "9,947", "4.16", "1–7"],
            ["2-hop", "118,980", "14,872", "14,872", "8.29", "3–24"],
            ["3-hop", "114,196", "14,274", "14,274", "58.66", "9–116"],
            ["合计", "329,282", "39,138", "39,093", "23.70", "1–116"],
        ],
        "widths": [1.6, 2.0, 2.0, 2.0, 3.3, 3.0],
    }
    hyper = {
        "caption": "表 2  TrustPath-KGQA 的主要超参数与冻结设置",
        "headers": ["模块", "关键设置"],
        "rows": [
            ["示例记忆", "257 题（1/2/3 跳分别为 82/83/92）；每跳从 1,000 道训练题中分层选例"],
            ["字面检索", "字符 4-gram TF-IDF，次线性词频；同一骨架取 Top-3 正例均值"],
            ["稠密检索", "all-MiniLM-L6-v2，384 维均值池化＋L2 归一化；Top-3 均值"],
            ["检索融合", "S_α = 0.9·字面分 + 0.1·题内 min–max 归一化稠密分"],
            ["大模型裁判", "Qwen2.5-1.5B-Instruct，bfloat16，贪心；最多生成 8 token；至多 6 候选"],
            ["A*", "效用上界最佳优先；返回前 2 条；用于混合池与单独对比"],
            ["遗传算法", "种群 24，迭代 18 代，精英 4，二元锦标赛，单点交叉 0.9，位置变异 0.25"],
            ["MCTS", "96 次模拟，UCB1 常数 C=1.25；rollout 温度 0.08；返回前 2 条"],
            ["混合候选池", "融合检索 Top-4，再并入 A*/GA/MCTS 各至多 2 条不同候选，截断至 6"],
            ["置信校准", "12 维特征；L2 逻辑回归 C=0.3；300 道校准题；分析阈值 τ=0.9"],
        ],
        "widths": [2.5, 11.8],
        "font_size": 8.4,
    }
    main = {
        "caption": "表 3  MetaQA 测试集（每跳 300 题，共 900 题）上的 Hit@1（%）",
        "headers": ["方法", "1-hop", "2-hop", "3-hop", "总体"],
        "rows": [
            ["稠密检索（Dense）", pct(per["1"]["dense_top1"]), pct(per["2"]["dense_top1"]), pct(per["3"]["dense_top1"]), pct(over["dense_top1"])],
            ["字面检索（Lexical）", pct(per["1"]["lexical_top1"]), pct(per["2"]["lexical_top1"]), pct(per["3"]["lexical_top1"]), pct(over["lexical_top1"])],
            ["融合检索（Fused）", pct(per["1"]["fused_top1"]), pct(per["2"]["fused_top1"]), pct(per["3"]["fused_top1"]), pct(over["fused_top1"])],
            ["A*（可采纳上界）", pct(per["1"]["astar_top1"]), pct(per["2"]["astar_top1"]), pct(per["3"]["astar_top1"]), pct(over["astar_top1"])],
            ["GA（适应度＝融合效用）", pct(per["1"]["ga_top1"]), pct(per["2"]["ga_top1"]), pct(per["3"]["ga_top1"]), pct(over["ga_top1"])],
            ["MCTS（访问计数排序）", pct(per["1"]["mcts_top1"]), pct(per["2"]["mcts_top1"]), pct(per["3"]["mcts_top1"]), pct(over["mcts_top1"])],
            ["LLM 无检索（随机候选）", pct(per["1"]["llm_random_shortlist_accuracy"]), pct(per["2"]["llm_random_shortlist_accuracy"]), pct(per["3"]["llm_random_shortlist_accuracy"]), pct(over["llm_random_shortlist_accuracy"])],
            ["**TrustPath（本文完整系统）**", f"**{pct(per['1']['trustpath_accuracy'])}**", f"**{pct(per['2']['trustpath_accuracy'])}**", f"**{pct(per['3']['trustpath_accuracy'])}**", f"**{pct(over['trustpath_accuracy'])}**"],
        ],
        "widths": [5.0, 2.3, 2.3, 2.3, 2.3],
        "highlight_last": True,
    }
    cal = {
        "caption": "表 4  测试集置信度质量：校准前与校准后",
        "headers": ["指标", "校准前（LLM 原始票选概率）", "校准后（12 维逻辑回归）"],
        "rows": [
            ["准确率 / %", pct(report["confidence_raw"]["accuracy"]), pct(report["confidence_calibrated"]["accuracy"])],
            ["平均置信度 / %", pct(report["confidence_raw"]["mean_confidence"]), pct(report["confidence_calibrated"]["mean_confidence"])],
            ["ECE（10 桶）↓", f"{report['confidence_raw']['ece_10']:.4f}", f"{report['confidence_calibrated']['ece_10']:.4f}"],
            ["Brier 分数↓", f"{report['confidence_raw']['brier']:.4f}", f"{report['confidence_calibrated']['brier']:.4f}"],
            ["NLL↓", f"{report['confidence_raw']['nll']:.4f}", f"{report['confidence_calibrated']['nll']:.4f}"],
        ],
        "widths": [3.8, 5.2, 5.2],
    }
    raw_th = {r["threshold"]: r for r in report["selective_raw"]}
    cal_th = {r["threshold"]: r for r in report["selective_calibrated"]}
    sel = {
        "caption": "表 5  置信阈值 τ 下的覆盖率与被接受样本准确率",
        "headers": ["阈值 τ", "校准前覆盖率/%", "校准前选择性准确率/%", "校准后覆盖率/%", "校准后选择性准确率/%"],
        "rows": [
            [f"{t:.2f}", pct(raw_th[t]["coverage"]), pct(raw_th[t]["selective_accuracy"]), pct(cal_th[t]["coverage"]), pct(cal_th[t]["selective_accuracy"])]
            for t in (0.8, 0.9, 0.95)
        ],
        "widths": [1.8, 2.8, 3.4, 2.8, 3.4],
    }
    errors = {
        "caption": "表 6  测试集剩余错误的来源分解",
        "headers": ["跳数", "错误数", "候选池未覆盖", "候选池覆盖但 LLM 选错", "τ=0.9 仍被接受"],
        "rows": [
            ["1-hop", "8", "0", "8", "1"],
            ["2-hop", "13", "2", "11", "4"],
            ["3-hop", "38", "13", "25", "9"],
            ["合计", "59", "15", "44", "14"],
        ],
        "widths": [2.0, 2.0, 3.0, 4.2, 3.0],
    }
    return {"dataset": dataset, "hyperparams": hyper, "main_results": main, "calibration": cal, "selective": sel, "errors": errors}


def add_caption(doc, caption, before=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(7 if before else 2)
    p.paragraph_format.space_after = Pt(3 if before else 7)
    p.paragraph_format.keep_with_next = before
    run = p.add_run(caption)
    set_run_font(run, size=9.2, east="宋体", ascii_font="Times New Roman", bold=True, color="000000")
    return p


def build(args):
    report = json.loads((ROOT / "results" / "test_report.json").read_text(encoding="utf-8"))
    tables = table_specs(report)
    doc = Document(TEMPLATE)
    doc.core_properties.title = content.TITLE
    doc.core_properties.author = args.name
    doc.core_properties.subject = "《人工智能》期末课程论文"
    doc.core_properties.keywords = content.KEYWORDS
    edit_cover(doc, args)

    section = doc.sections[0]
    section.different_first_page_header_footer = True
    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_field(footer_p)

    first = True
    for block in content.BLOCKS:
        kind = block[0]
        if kind == "h1":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.line_spacing = 1.15
            if first:
                p.paragraph_format.page_break_before = True
                first = False
            run = p.add_run(block[1])
            set_run_font(run, size=13.2, east="黑体", ascii_font="Times New Roman", bold=True, color="000000")
        elif kind == "h2":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.line_spacing = 1.15
            run = p.add_run(block[1])
            set_run_font(run, size=11.3, east="黑体", ascii_font="Times New Roman", bold=True, color="000000")
        elif kind == "p":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Pt(21)
            p.paragraph_format.line_spacing = 1.34
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            add_rich(p, block[1], size=10.5)
        elif kind == "bullet":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Pt(21)
            p.paragraph_format.first_line_indent = Pt(-21)
            p.paragraph_format.line_spacing = 1.34
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(1)
            add_rich(p, block[1], size=10.5)
        elif kind == "eq":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(4)
            builders = {
                "exec": om.equation_exec,
                "lexical": om.equation_lexical,
                "dense": om.equation_dense,
                "score": om.equation_score,
                "calibrator": om.equation_calibrator,
            }
            p._p.append(om.omath(builders[block[1]](), display=True))
        elif kind == "figure":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.keep_with_next = True
            run = p.add_run()
            run.add_picture(str(MEDIA / block[1]), width=Cm(block[3]))
            add_caption(doc, block[2])
        elif kind == "table":
            spec = tables[block[1]]
            add_caption(doc, spec["caption"], before=True)
            add_table(
                doc,
                spec["headers"],
                spec["rows"],
                widths=spec["widths"],
                font_size=spec.get("font_size", 8.6),
                highlight_last=spec.get("highlight_last", False),
            )
            # A tiny spacer after each table.
            gap = doc.add_paragraph()
            gap.paragraph_format.space_before = Pt(0)
            gap.paragraph_format.space_after = Pt(0)
            gap.paragraph_format.line_spacing = Pt(3)
            gap.add_run("")
        else:
            raise ValueError(f"Unknown block type: {kind}")

    for ref_index, ref in enumerate(content.REFERENCES, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Pt(21)
        p.paragraph_format.first_line_indent = Pt(-21)
        p.paragraph_format.line_spacing = 1.08
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1.5)
        run = p.add_run(f"[{ref_index}] {ref}")
        set_run_font(run, size=8.8, east="宋体", ascii_font="Times New Roman")

    # Insert the title/front matter after the cover; python-docx cannot insert
    # before elements, so build them separately and move the XML nodes to the
    # front of the freshly appended body (i.e. directly after the cover).
    body_marker = doc.paragraphs[-1]._p if doc.paragraphs else None
    front_elements = []

    def new_front_paragraph(align=WD_ALIGN_PARAGRAPH.CENTER):
        p = doc.add_paragraph()
        p.alignment = align
        front_elements.append(p._p)
        return p

    p = new_front_paragraph()
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.13
    run = p.add_run(content.TITLE)
    set_run_font(run, size=18.2, east="黑体", ascii_font="Times New Roman", bold=True, color="000000")
    p = new_front_paragraph()
    p.paragraph_format.space_after = Pt(1)
    run = p.add_run(args.name)
    set_run_font(run, size=11.5, east="楷体", ascii_font="Times New Roman")
    p = new_front_paragraph()
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run(content.AFFILIATION)
    set_run_font(run, size=9.0, east="宋体")
    p = new_front_paragraph()
    p.paragraph_format.space_after = Pt(7)
    run = p.add_run(content.ADVISOR)
    set_run_font(run, size=9.0, east="宋体")
    # Abstract with a bold lead-in, justified, slightly indented.
    p = new_front_paragraph(WD_ALIGN_PARAGRAPH.JUSTIFY)
    p.paragraph_format.left_indent = Cm(0.18)
    p.paragraph_format.right_indent = Cm(0.18)
    p.paragraph_format.line_spacing = 1.22
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("摘  要：")
    set_run_font(r, size=9.6, east="黑体", bold=True, color="000000")
    add_rich(p, content.ABSTRACT, size=9.6)
    p = new_front_paragraph(WD_ALIGN_PARAGRAPH.JUSTIFY)
    p.paragraph_format.left_indent = Cm(0.18)
    p.paragraph_format.right_indent = Cm(0.18)
    p.paragraph_format.line_spacing = 1.18
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run("关键词：")
    set_run_font(r, size=9.6, east="黑体", bold=True)
    r = p.add_run(content.KEYWORDS)
    set_run_font(r, size=9.6, east="宋体")
    p = new_front_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(content.EN_TITLE)
    set_run_font(r, size=10.2, east="Times New Roman", bold=True, color="000000")
    p = new_front_paragraph(WD_ALIGN_PARAGRAPH.JUSTIFY)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("Abstract: ")
    set_run_font(r, size=8.2, east="Times New Roman", bold=True)
    r = p.add_run(content.EN_ABSTRACT)
    set_run_font(r, size=8.2, east="Times New Roman")
    p = new_front_paragraph(WD_ALIGN_PARAGRAPH.JUSTIFY)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_after = Pt(7)
    r = p.add_run("Key words: ")
    set_run_font(r, size=7.8, east="Times New Roman", bold=True)
    r = p.add_run(content.EN_KEYWORDS)
    set_run_font(r, size=7.8, east="Times New Roman")

    # Locate the first body heading (the one carrying the cover page break) and
    # move the newly created front elements directly before it.
    first_heading = None
    for paragraph in doc.paragraphs:
        if paragraph.text == "一、引言":
            first_heading = paragraph._p
            break
    if first_heading is None:
        raise RuntimeError("First heading not found")
    # Front elements were appended at the end; move them in original order.
    for el in front_elements:
        el.getparent().remove(el)
        first_heading.addprevious(el)
    # Remove page_break_before from the first body heading: the title now owns
    # the page break at the start of the manuscript body.
    for paragraph in doc.paragraphs:
        if paragraph.text == "一、引言":
            paragraph.paragraph_format.page_break_before = False
            break

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    print("saved", output)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "paper" / "TrustPath_KGQA_课程论文.docx"))
    ap.add_argument("--name", default="张佳辉")
    ap.add_argument("--student-id", default="202414720126")
    ap.add_argument("--major", default="计算机科学与技术")
    ap.add_argument("--github", default="https://github.com/lyxybyql/TrustPath-KGQA")
    ap.add_argument("--date", default="2026 年 12 月 31 日")
    args = ap.parse_args()
    build(args)


if __name__ == "__main__":
    main()
