# -*- coding: utf-8 -*-
"""
07_compile_docx_pdf.py
----------------------
Compiles paper/manuscript.md into school-template-compliant paper/manuscript.docx
and paper/manuscript.pdf following 论文模板.docx (SWUFE undergraduate thesis specification):
  - Paper: A4 (21.0 x 29.7 cm), Margins: 3.0 cm top/bottom/left/right (15.0 cm text width)
  - 5 Sections with independent per-section page numbering:
      Sec 1: Cover page (no page number)
      Sec 2: Chinese Abstract & Keywords (centered 9pt Arabic starting at 1)
      Sec 3: English Title, Abstract & Keywords (centered 9pt Arabic starting at 1)
      Sec 4: Table of Contents (native Word TOC field, no page number)
      Sec 5: Body + References (native OMML equations via Pandoc, three-line tables,
             600-DPI Nature-style figures, centered 9pt Arabic starting at 1)
  - Strict typography:
      H1: 二号(22pt) 华文中宋加粗, 居中, 段前3行/段后2行, 1.5倍行距
      H2: 小三号(15pt) 黑体加粗, 左对齐无缩进, 段前1行/段后1行, 1.5倍行距
      H3: 小四号(12pt) 黑体加粗, 左对齐无缩进, 段前1行/段后1行, 1.5倍行距
      Body: 小四号(12pt) 宋体 + Times New Roman, 1.5倍行距, 首行缩进2字符(24pt), 两端对齐
      Tables: 三线表 (1.5pt top/bottom, 0.75pt header bottom, no vertical/inner borders),
              五号(10.5pt) or 小五号(9pt) for wide tables, 单倍行距, 表题黑体加粗居中在表上方
      Figures: 600-DPI PNG scaled to 14.8 cm width, 图题黑体加粗居中在图下方
  - Optionally invokes Word COM to update TOC page numbers and export paper/manuscript.pdf.
"""

import copy
import os
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
from docx.shared import Cm, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parent.parent
COVER_DOCX = BASE_DIR / "课程论文封面模板.docx"
PAPER_DIR = BASE_DIR / "paper"
MD_PATH = PAPER_DIR / "manuscript.md"
TEMP_BODY_MD = PAPER_DIR / "_tmp_body.md"
TEMP_BODY_DOCX = PAPER_DIR / "_tmp_body.docx"
OUT_DOCX = PAPER_DIR / "manuscript.docx"
OUT_PDF = PAPER_DIR / "manuscript.pdf"

BLACK = RGBColor(0, 0, 0)


def set_run_font(run, zh_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=None, italic=None, color=BLACK):
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)
    rFonts.set(qn("w:cs"), en_font)
    rFonts.set(qn("w:eastAsia"), zh_font)


def set_section_a4_3cm(section):
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(3.0)
    section.bottom_margin = Cm(3.0)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(3.0)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.75)


def clear_header_footer(section):
    section.header.is_linked_to_previous = False
    section.footer.is_linked_to_previous = False
    for p in list(section.header.paragraphs):
        p.text = ""
    for p in list(section.footer.paragraphs):
        p.text = ""


def add_page_number_footer(section, start_at=1):
    clear_header_footer(section)
    sectPr = section._sectPr
    for old in sectPr.findall(qn("w:pgNumType")):
        sectPr.remove(old)
    pgNumType = OxmlElement("w:pgNumType")
    pgNumType.set(qn("w:fmt"), "decimal")
    pgNumType.set(qn("w:start"), str(start_at))
    sectPr.append(pgNumType)

    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    r_begin = p.add_run()
    set_run_font(r_begin, zh_font="宋体", en_font="Times New Roman", size_pt=9.0)
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld1)

    r_instr = p.add_run()
    set_run_font(r_instr, zh_font="宋体", en_font="Times New Roman", size_pt=9.0)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    r_instr._r.append(instr)

    r_sep = p.add_run()
    set_run_font(r_sep, zh_font="宋体", en_font="Times New Roman", size_pt=9.0)
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld2)

    r_val = p.add_run(str(start_at))
    set_run_font(r_val, zh_font="宋体", en_font="Times New Roman", size_pt=9.0)

    r_end = p.add_run()
    set_run_font(r_end, zh_font="宋体", en_font="Times New Roman", size_pt=9.0)
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld3)


def set_outline_level(paragraph, level):
    pPr = paragraph._p.get_or_add_pPr()
    for old in pPr.findall(qn("w:outlineLvl")):
        pPr.remove(old)
    lvl = OxmlElement("w:outlineLvl")
    lvl.set(qn("w:val"), str(level))
    pPr.append(lvl)


def set_paragraph_borders_none(p):
    pPr = p._p.get_or_add_pPr()
    for old in pPr.findall(qn("w:pBdr")):
        pPr.remove(old)


def set_cell_margins(cell, top=40, bottom=40, left=65, right=65):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcMar")):
        tcPr.remove(old)
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_borders(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcBorders")):
        tcPr.remove(old)
    tcBorders = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{side}")
        if side == "top" and top is not None:
            b.set(qn("w:val"), "single")
            b.set(qn("w:sz"), str(top))
            b.set(qn("w:space"), "0")
            b.set(qn("w:color"), "000000")
        elif side == "bottom" and bottom is not None:
            b.set(qn("w:val"), "single")
            b.set(qn("w:sz"), str(bottom))
            b.set(qn("w:space"), "0")
            b.set(qn("w:color"), "000000")
        else:
            b.set(qn("w:val"), "none")
        tcBorders.append(b)
    tcPr.append(tcBorders)


def format_three_line_table(table):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    tblPr = table._tbl.tblPr
    # Remove any Pandoc default table style shading/borders
    for tag in ("w:tblBorders", "w:shd", "w:tblStyle"):
        for old in tblPr.findall(qn(tag)):
            tblPr.remove(old)

    # Full text width 15.0 cm = 8504 dxa, autofit so Word optimizes header/content columns cleanly
    for old in tblPr.findall(qn("w:tblW")):
        tblPr.remove(old)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), "8504")
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)

    for old in tblPr.findall(qn("w:tblLayout")):
        tblPr.remove(old)
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "autofit")
    tblPr.append(tblLayout)

    # Clear rigid Pandoc grid/cell widths so Word autofits without 1-char header wraps
    tblGrid = table._tbl.find(qn("w:tblGrid"))
    if tblGrid is not None:
        for gc in tblGrid.findall(qn("w:gridCol")):
            if qn("w:w") in gc.attrib:
                del gc.attrib[qn("w:w")]
    for row in table.rows:
        for cell in row.cells:
            tcPr_c = cell._tc.get_or_add_tcPr()
            for old_w in tcPr_c.findall(qn("w:tcW")):
                tcPr_c.remove(old_w)
            tcW = OxmlElement("w:tcW")
            tcW.set(qn("w:w"), "0")
            tcW.set(qn("w:type"), "auto")
            tcPr_c.append(tcW)

    # Table-level outer top/bottom 1.5pt (sz=12), no vertical/insideH
    nrows = len(table.rows)
    ncols = len(table.columns) if nrows > 0 else 1
    is_table_3_2 = (
        nrows > 0
        and ncols == 7
        and "固定效应" in table.rows[0].cells[5].text
    )
    if is_table_3_2:
        col_widths_t32 = [2004, 1100, 1100, 1100, 1050, 1000, 1150]
        for old in tblPr.findall(qn("w:tblLayout")):
            tblPr.remove(old)
        tblLayout = OxmlElement("w:tblLayout")
        tblLayout.set(qn("w:type"), "fixed")
        tblPr.append(tblLayout)
        tblGrid = table._tbl.find(qn("w:tblGrid"))
        if tblGrid is not None:
            for gc, cw in zip(tblGrid.findall(qn("w:gridCol")), col_widths_t32):
                gc.set(qn("w:w"), str(cw))
        for row in table.rows:
            for cell, cw in zip(row.cells, col_widths_t32):
                tcPr_c = cell._tc.get_or_add_tcPr()
                for old_w in tcPr_c.findall(qn("w:tcW")):
                    tcPr_c.remove(old_w)
                tcW = OxmlElement("w:tcW")
                tcW.set(qn("w:w"), str(cw))
                tcW.set(qn("w:type"), "dxa")
                tcPr_c.append(tcW)

    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="none"/>'
        '<w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(tblBorders)

    # Use 五号 (10.5pt) for compact tables (<=5 cols), 小五号 (9.0pt) or 8.5pt for wide tables
    if ncols >= 9:
        font_pt = 8.0
        pad_lr = 35
    elif ncols >= 6:
        font_pt = 8.5
        pad_lr = 45
    else:
        font_pt = 9.5
        pad_lr = 60

    for r_idx, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        # Prevent row splitting across pages
        if trPr.find(qn("w:cantSplit")) is None:
            trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0 and trPr.find(qn("w:tblHeader")) is None:
            trPr.append(OxmlElement("w:tblHeader"))

        is_subpanel_row = bool(re.match(r"^（[一二三四五六]）", row.cells[0].text.strip()))
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            tcPr = cell._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:shd")):
                tcPr.remove(old)
            set_cell_margins(cell, top=42, bottom=42, left=pad_lr, right=pad_lr)
            top_b = 12 if r_idx == 0 else None
            bot_b = 6 if r_idx == 0 else (12 if r_idx == nrows - 1 else None)
            set_cell_borders(cell, top=top_b, bottom=bot_b)

            for p in cell.paragraphs:
                p.paragraph_format.line_spacing = 1.05
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.first_line_indent = Pt(0)
                if r_idx == 0 or is_subpanel_row:
                    p.paragraph_format.keep_with_next = True
                if r_idx == 0:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                elif c_idx == 0:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                else:
                    # Keep center or right for numeric/symbol columns
                    txt = p.text.strip()
                    if re.match(r"^[+\-0-9.,*\[\]()% ]+$", txt):
                        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                    else:
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if len(txt) <= 14 else WD_ALIGN_PARAGRAPH.LEFT
                for run in p.runs:
                    set_run_font(
                        run,
                        zh_font="宋体",
                        en_font="Times New Roman",
                        size_pt=font_pt,
                        bold=(True if r_idx == 0 else run.bold),
                    )
                # Also normalize OMML math runs inside table cells
                for mr in p._p.findall(".//" + qn("m:r")):
                    rPr = mr.find(qn("w:rPr"))
                    if rPr is None:
                        rPr = OxmlElement("w:rPr")
                        mr.insert(0, rPr)
                    for sz_tag in ("w:sz", "w:szCs"):
                        for old in rPr.findall(qn(sz_tag)):
                            rPr.remove(old)
                        el = OxmlElement(sz_tag)
                        el.set(qn("w:val"), str(int(font_pt * 2)))
                        rPr.append(el)


def parse_manuscript(md_text):
    lines = md_text.splitlines()
    # Line 0: Chinese title
    zh_title_line = lines[0].lstrip("#").strip()
    if "——" in zh_title_line:
        zh_main, zh_sub = zh_title_line.split("——", 1)
        zh_sub = "——" + zh_sub
    else:
        zh_main, zh_sub = zh_title_line, ""

    m_zh_abs = re.search(r"\*\*摘要\*\*：(.*?)\n\n\*\*关键词\*\*：(.*?)\n", md_text, re.S)
    zh_abs = m_zh_abs.group(1).strip()
    zh_kw = m_zh_abs.group(2).strip()

    # Body starts at ## 1．引言
    idx_body = md_text.index("## 1．引言")
    body_md = md_text[idx_body:].strip()
    # Remove standalone horizontal rules '---' so they don't render stray lines
    body_md = re.sub(r"\n---\n", "\n\n", body_md)
    # Convert HTML <sup>[1]</sup> / <sup>[2,3]</sup> citation tags to Pandoc native superscript syntax
    # so DOCX emits real <w:vertAlign w:val="superscript"/> runs instead of stripping raw HTML tags
    body_md = re.sub(r"<sup>\[([^\]]+)\]</sup>", r"^\\[\1\\]^", body_md)
    # Upgrade heading levels in body_md so Pandoc maps ## -> H1, ### -> H2, #### -> H3 cleanly
    body_md = re.sub(r"^## ", "# ", body_md, flags=re.M)
    body_md = re.sub(r"^### ", "## ", body_md, flags=re.M)
    body_md = re.sub(r"^#### ", "### ", body_md, flags=re.M)
    return {
        "zh_full_title": zh_title_line,
        "zh_main": zh_main,
        "zh_sub": zh_sub,
        "zh_abs": zh_abs,
        "zh_kw": zh_kw,
        "body_md": body_md,
    }


def add_inline_math_or_text(p, text, zh_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=False):
    """Render plain text with simple inline $p=0.0112$ italics cleanly for abstracts."""
    parts = re.split(r"(\$[^$]+\$)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("$") and part.endswith("$"):
            inner = part[1:-1]
            # Handle simple p=0.0112 style math in abstract
            for sub in re.split(r"([=<>])", inner):
                r = p.add_run(sub)
                is_var = bool(re.fullmatch(r"[A-Za-z]+", sub.strip()))
                set_run_font(r, zh_font=zh_font, en_font=en_font, size_pt=size_pt, bold=bold, italic=is_var)
        else:
            r = p.add_run(part)
            set_run_font(r, zh_font=zh_font, en_font=en_font, size_pt=size_pt, bold=bold)


def fill_course_cover_title(doc, parts):
    """Preserve user's uploaded course paper cover & SWUFE 校徽; remove conflicting floating line shapes in P05-P11 and fill all 7 fields cleanly."""
    # 1. Fix broken external r:link on SWUFE 校徽 so Word renders the embedded media/image1.jpeg watermark cleanly
    for blip in doc.element.body.findall(".//" + qn("a:blip")):
        if qn("r:link") in blip.attrib and qn("r:embed") in blip.attrib:
            del blip.attrib[qn("r:link")]

    # Helper to strip floating line shapes ONLY from form-field paragraphs (never touch P00 SWUFE logo!)
    def _clear_para_content_and_shapes(p):
        pPr = p._p.find(qn("w:pPr"))
        for child in list(p._p):
            if child is not pPr:
                p._p.remove(child)

    def _set_single_line_field(p, label, value, right_tab_pos=7600, left_ind=1060):
        _clear_para_content_and_shapes(p)
        pPr = p._p.get_or_add_pPr()
        for tag in ("w:ind", "w:tabs"):
            for old in pPr.findall(qn(tag)):
                pPr.remove(old)
        ind = OxmlElement("w:ind")
        ind.set(qn("w:left"), str(left_ind))
        ind.set(qn("w:firstLine"), "0")
        pPr.append(ind)
        tabs = OxmlElement("w:tabs")
        tab = OxmlElement("w:tab")
        tab.set(qn("w:val"), "right")
        tab.set(qn("w:leader"), "underscore")
        tab.set(qn("w:pos"), str(right_tab_pos))
        tabs.append(tab)
        pPr.append(tabs)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.25

        rl = p.add_run(label)
        set_run_font(rl, zh_font="黑体", en_font="Times New Roman", size_pt=16.0, bold=True)
        rs = p.add_run(" ")
        set_run_font(rs, zh_font="黑体", en_font="Times New Roman", size_pt=15.0, bold=False)
        rs.underline = True
        rv = p.add_run(value)
        set_run_font(rv, zh_font="黑体", en_font="Times New Roman", size_pt=15.0, bold=False)
        rv.underline = True
        rt = p.add_run("\t")
        set_run_font(rt, zh_font="黑体", en_font="Times New Roman", size_pt=15.0, bold=False)
        rt.underline = True

    single_fields = [
        ("学年学期：", "2026-2027学年度第一学期"),
        ("课程名称：", "本科学术论文研究与写作"),
        ("学生学号：", "42421008"),
        ("学生姓名：", "蒋鼎宣"),
        ("学    院：", "金融学院"),
        ("年级专业：", "2024级金融科技"),
    ]

    # 2. Fill all 7 fields cleanly on the cover page
    for p in doc.paragraphs:
        t_strip = p.text.strip()
        if p.text.startswith("论文题目："):
            _clear_para_content_and_shapes(p)
            pPr = p._p.get_or_add_pPr()
            for old_ind in pPr.findall(qn("w:ind")):
                pPr.remove(old_ind)
            # 1060 dxa (53pt) left edge + 1600 dxa (80pt) hanging indent for 5-char '论文题目：'
            ind = OxmlElement("w:ind")
            ind.set(qn("w:left"), "2660")
            ind.set(qn("w:hanging"), "1600")
            pPr.append(ind)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.25
            rt1 = p.add_run("论文题目：")
            set_run_font(rt1, zh_font="黑体", en_font="Times New Roman", size_pt=16.0, bold=True)
            rt2 = p.add_run(parts["zh_full_title"])
            set_run_font(rt2, zh_font="黑体", en_font="Times New Roman", size_pt=13.5, bold=True)
            rt2.underline = True
        else:
            for lbl, val in single_fields:
                key = lbl.replace(" ", "")
                if t_strip.replace(" ", "").startswith(key):
                    _set_single_line_field(p, lbl, val)
                    break

    # 3. Trim 2 excess blank lines inside Table 0 ('评语：') so the entire cover + 得分 box stays cleanly on Page 1
    if doc.tables:
        cell = doc.tables[0].cell(0, 0)
        blanks = [p for p in cell.paragraphs if p.text.strip() == ""]
        for bp in blanks[:2]:
            bp._element.getparent().remove(bp._element)

    # Remove trailing empty paragraph after Table 0 so cover ends cleanly before section break
    if doc.paragraphs and doc.paragraphs[-1].text.strip() == "":
        last_p = doc.paragraphs[-1]._p
        if last_p.getprevious() is not None and last_p.getprevious().tag == qn("w:tbl"):
            last_p.getparent().remove(last_p)


def build_front_matter(doc, parts):
    # --- Section 1: User's Official Course Paper Cover (format & SWUFE 校徽 untouched) ---
    sec1 = doc.sections[0]
    clear_header_footer(sec1)
    fill_course_cover_title(doc, parts)

    # --- Section 2: Chinese Abstract & Keywords (single page, page number starts at 1, left-aligned) ---
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    set_section_a4_3cm(sec2)
    add_page_number_footer(sec2, start_at=1)

    p_h = doc.add_paragraph()
    p_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_h.paragraph_format.space_before = Pt(18)
    p_h.paragraph_format.space_after = Pt(14)
    p_h.paragraph_format.line_spacing = 1.4
    rh = p_h.add_run("摘  要")
    set_run_font(rh, zh_font="华文中宋", en_font="Times New Roman", size_pt=22.0, bold=True)

    p_ab = doc.add_paragraph()
    p_ab.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_ab.paragraph_format.line_spacing = 1.45
    p_ab.paragraph_format.first_line_indent = Pt(24)
    p_ab.paragraph_format.space_before = Pt(0)
    p_ab.paragraph_format.space_after = Pt(8)
    add_inline_math_or_text(p_ab, parts["zh_abs"], zh_font="宋体", en_font="Times New Roman", size_pt=12.0)

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_kw.paragraph_format.line_spacing = 1.45
    p_kw.paragraph_format.first_line_indent = Pt(0)
    p_kw.paragraph_format.space_before = Pt(4)
    p_kw.paragraph_format.space_after = Pt(0)
    rk1 = p_kw.add_run("关键词：")
    set_run_font(rk1, zh_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=True)
    rk2 = p_kw.add_run(parts["zh_kw"])
    set_run_font(rk2, zh_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=False)
    # Slightly tighten character spacing (-0.3pt) so all 5 keywords stay cleanly on one single line
    for rk in (rk1, rk2):
        rPr_k = rk._r.get_or_add_rPr()
        sp = OxmlElement("w:spacing")
        sp.set(qn("w:val"), "-6")
        rPr_k.append(sp)

    # --- Section 3: Table of Contents (no page number; English Abstract omitted for course paper) ---
    sec3 = doc.add_section(WD_SECTION.NEW_PAGE)
    set_section_a4_3cm(sec3)
    clear_header_footer(sec3)

    p_th = doc.add_paragraph()
    p_th.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_th.paragraph_format.space_before = Pt(14)
    p_th.paragraph_format.space_after = Pt(12)
    p_th.paragraph_format.line_spacing = 1.3
    rth = p_th.add_run("目  录")
    set_run_font(rth, zh_font="华文中宋", en_font="Times New Roman", size_pt=22.0, bold=True)

    # Native Word TOC field
    p_toc = doc.add_paragraph()
    p_toc.paragraph_format.line_spacing = 1.5
    r_b = p_toc.add_run()
    fld_b = OxmlElement("w:fldChar")
    fld_b.set(qn("w:fldCharType"), "begin")
    fld_b.set(qn("w:dirty"), "true")
    r_b._r.append(fld_b)
    r_i = p_toc.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-3" \\h \\z \\u '
    r_i._r.append(instr)
    r_s = p_toc.add_run()
    fld_s = OxmlElement("w:fldChar")
    fld_s.set(qn("w:fldCharType"), "separate")
    r_s._r.append(fld_s)
    r_p = p_toc.add_run("（在 Word 中自动更新目录）")
    set_run_font(r_p, zh_font="宋体", en_font="Times New Roman", size_pt=12.0)
    r_e = p_toc.add_run()
    fld_e = OxmlElement("w:fldChar")
    fld_e.set(qn("w:fldCharType"), "end")
    r_e._r.append(fld_e)


def configure_styles(doc):
    # Ensure updateFields is enabled when opening in Word
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings.append(uf)

    # Ensure Heading 1/2/3 exist in base cover document with proper outline levels for Word TOC
    for h_idx, (hname, zh_f, sz_pt) in enumerate([
        ("Heading 1", "华文中宋", 22.0),
        ("Heading 2", "黑体", 15.0),
        ("Heading 3", "黑体", 12.0),
    ]):
        if hname not in doc.styles:
            st = doc.styles.add_style(hname, WD_STYLE_TYPE.PARAGRAPH)
        else:
            st = doc.styles[hname]
        st.font.name = "Times New Roman"
        st.font.size = Pt(sz_pt)
        st.font.bold = True
        st.font.color.rgb = BLACK
        rPr = st.element.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.insert(0, rFonts)
        rFonts.set(qn("w:eastAsia"), zh_f)
        rFonts.set(qn("w:ascii"), "Times New Roman")
        rFonts.set(qn("w:hAnsi"), "Times New Roman")
        pPr = st.element.get_or_add_pPr()
        for old in pPr.findall(qn("w:outlineLvl")):
            pPr.remove(old)
        ol = OxmlElement("w:outlineLvl")
        ol.set(qn("w:val"), str(h_idx))
        pPr.append(ol)

    # Ensure TOC 1 / TOC 2 / TOC 3 styles exist and match SWUFE template
    for sname, is_bold, indent_pt in [("TOC 1", True, 0), ("TOC 2", False, 14), ("TOC 3", False, 28)]:
        if sname not in doc.styles:
            st = doc.styles.add_style(sname, WD_STYLE_TYPE.PARAGRAPH)
        else:
            st = doc.styles[sname]
        st.font.name = "Times New Roman"
        st.font.size = Pt(12.0)
        st.font.bold = is_bold
        st.font.color.rgb = BLACK
        rPr = st.element.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.insert(0, rFonts)
        rFonts.set(qn("w:eastAsia"), "宋体")
        rFonts.set(qn("w:ascii"), "Times New Roman")
        rFonts.set(qn("w:hAnsi"), "Times New Roman")
        st.paragraph_format.line_spacing = 1.25
        st.paragraph_format.space_before = Pt(0)
        st.paragraph_format.space_after = Pt(0)
        st.paragraph_format.left_indent = Pt(indent_pt)


def compile_body_with_pandoc(body_md):
    TEMP_BODY_MD.write_text(body_md, encoding="utf-8")
    cmd = [
        "pandoc",
        str(TEMP_BODY_MD),
        "-f", "markdown+tex_math_dollars+pipe_tables+superscript-smart-implicit_figures",
        "-t", "docx",
        "--resource-path", str(PAPER_DIR),
        "-o", str(TEMP_BODY_DOCX),
    ]
    proc = subprocess.run(cmd, cwd=str(PAPER_DIR), capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Pandoc failed:\n{proc.stderr}")
    return Document(str(TEMP_BODY_DOCX))


def append_body_preserving_media(main_doc, body_doc):
    """Append all body elements (paragraphs with native OMML, tables, images) into Section 5."""
    sec5 = main_doc.add_section(WD_SECTION.NEW_PAGE)
    set_section_a4_3cm(sec5)
    add_page_number_footer(sec5, start_at=1)

    # Copy image relationships from body_doc to main_doc and remap r:embed IDs
    rid_map = {}
    for rel_id, rel in body_doc.part.rels.items():
        if "image" in rel.reltype:
            img_part = rel.target_part
            # Add image part to main_doc package
            new_rid = main_doc.part.relate_to(img_part, rel.reltype)
            rid_map[rel_id] = new_rid

    body_elm = main_doc.element.body
    sectPr_end = body_elm.find(qn("w:sectPr"))

    # Copy every child element of body_doc (except its trailing sectPr)
    for child in list(body_doc.element.body):
        if child.tag == qn("w:sectPr"):
            continue
        cloned = copy.deepcopy(child)
        # Remap any embedded image rId attributes
        for blip in cloned.findall(".//" + qn("a:blip")):
            old_rid = blip.get(qn("r:embed"))
            if old_rid in rid_map:
                blip.set(qn("r:embed"), rid_map[old_rid])
        if sectPr_end is not None:
            sectPr_end.addprevious(cloned)
        else:
            body_elm.append(cloned)


def style_body_elements(doc):
    """Apply exact SWUFE template formatting to Section 5 paragraphs, OMML equations, figures, and three-line tables."""
    # Find index where Section 5 starts (first paragraph matching '1．引言')
    start_idx = None
    for i, p in enumerate(doc.paragraphs):
        if p.text.strip().startswith("1．引言"):
            start_idx = i
            break
    if start_idx is None:
        raise RuntimeError("Could not locate '1．引言' in merged document.")

    in_refs = False
    for p in doc.paragraphs[start_idx:]:
        txt = p.text.strip()
        style_name = p.style.name if p.style else ""
        has_drawing = len(p._p.findall(".//" + qn("w:drawing"))) > 0
        has_omath_para = len(p._p.findall(".//" + qn("m:oMathPara"))) > 0

        if txt == "参考文献":
            in_refs = True

        # Reset stray Pandoc borders
        set_paragraph_borders_none(p)

        # 1. Level-1 Heading (Heading 1: 1．引言, 2．研究设计, ..., 参考文献)
        if style_name == "Heading 1" or re.match(r"^[1-9]．", txt) or txt == "参考文献":
            p.style = doc.styles["Heading 1"]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_before = Pt(28)
            p.paragraph_format.space_after = Pt(18)
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.keep_with_next = True
            set_outline_level(p, 0)
            for run in p.runs:
                set_run_font(run, zh_font="华文中宋", en_font="Times New Roman", size_pt=22.0, bold=True)
            continue

        # 2. Level-2 Heading (Heading 2: 1.1 ...)
        if style_name == "Heading 2" or re.match(r"^[1-9]\.[1-9]\s", txt):
            p.style = doc.styles["Heading 2"]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.keep_with_next = True
            set_outline_level(p, 1)
            for run in p.runs:
                set_run_font(run, zh_font="黑体", en_font="Times New Roman", size_pt=15.0, bold=True)
            continue

        # 3. Level-3 Heading (Heading 3)
        if style_name == "Heading 3":
            p.style = doc.styles["Heading 3"]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.keep_with_next = True
            set_outline_level(p, 2)
            for run in p.runs:
                set_run_font(run, zh_font="黑体", en_font="Times New Roman", size_pt=12.0, bold=True)
            continue

        # 4. Figure paragraph (contains w:drawing)
        if has_drawing:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            # Resize drawing extent cleanly to 14.8 cm width preserving aspect ratio
            target_cx = int(14.8 * 360000)  # 1 cm = 360,000 EMU
            for extent in p._p.findall(".//" + qn("wp:extent")):
                cx = int(extent.get("cx", target_cx))
                cy = int(extent.get("cy", int(target_cx * 0.45)))
                if cx > 0:
                    new_cy = int(cy * (target_cx / cx))
                    extent.set("cx", str(target_cx))
                    extent.set("cy", str(new_cy))
            for ext in p._p.findall(".//" + qn("a:ext")):
                cx = int(ext.get("cx", target_cx))
                cy = int(ext.get("cy", int(target_cx * 0.45)))
                if cx > 100000:
                    new_cy = int(cy * (target_cx / cx))
                    ext.set("cx", str(target_cx))
                    ext.set(qn("cy") if False else "cy", str(new_cy))
            continue

        # 5. Display OMML equation paragraph
        if has_omath_para:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            continue

        # 6. Table title (表2-1 ..., 表3-1 ...) — strictly short caption without sentence period
        if re.match(r"^表\s*\d+-\d+", txt) and len(txt) <= 50 and "。" not in txt:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.2
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            for run in p.runs:
                set_run_font(run, zh_font="黑体", en_font="Times New Roman", size_pt=10.5, bold=True)
            continue

        # 7. Sub-table panel title (（一）..., （二）..., （三）...) — strictly short title without period
        if re.match(r"^（[一二三四五六]）", txt) and len(txt) <= 55 and "。" not in txt:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            for run in p.runs:
                set_run_font(run, zh_font="宋体", en_font="Times New Roman", size_pt=10.5, bold=True)
            continue

        # 8. Figure caption (图3-1 ...) — strictly short caption without sentence period
        if re.match(r"^图\s*\d+-\d+", txt) and len(txt) <= 65 and "。" not in txt:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.2
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(10)
            for run in p.runs:
                set_run_font(run, zh_font="黑体", en_font="Times New Roman", size_pt=10.5, bold=True)
            continue

        # 9. Table note (注：...) — left-aligned (no justified stretching)
        if txt.startswith("注："):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(8)
            for run in p.runs:
                set_run_font(run, zh_font="宋体", en_font="Times New Roman", size_pt=9.0, bold=run.bold)
            continue

        # 10. References entries ([1] ... [12]) — left-aligned hanging indent
        if in_refs and re.match(r"^\[\d+\]", txt):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.left_indent = Pt(21)
            p.paragraph_format.first_line_indent = Pt(-21)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            for run in p.runs:
                set_run_font(run, zh_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=False)
            continue

        # 11. Standard body paragraph (小四号宋体 + Times New Roman, 1.5倍行距, 首行缩进2字符, 两端对齐)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Pt(0)
        p.paragraph_format.right_indent = Pt(0)
        p.paragraph_format.first_line_indent = Pt(24)
        for run in p.runs:
            set_run_font(run, zh_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=run.bold, italic=run.italic)

    # Ensure unique wp:docPr IDs across cover logos + body figures
    for new_id, docPr in enumerate(doc.element.body.findall(".//" + qn("wp:docPr")), start=1):
        docPr.set("id", str(new_id))

    # Format ONLY body tables (skip doc.tables[0], which is the Cover Page '评语：' box!)
    for tbl in doc.tables[1:]:
        format_three_line_table(tbl)

    # Wrap display OMML equation paragraphs into borderless 3-column tables with right-aligned equation numbers （1）, （2）, ...
    eq_idx = 0
    for p in list(doc.paragraphs[start_idx:]):
        omath_paras = p._p.findall(qn("m:oMathPara"))
        if not omath_paras:
            continue
        eq_idx += 1
        eq_tbl = doc.add_table(rows=1, cols=3)
        eq_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tblPr = eq_tbl._tbl.tblPr
        for tag in ("w:tblBorders", "w:shd", "w:tblStyle", "w:tblW", "w:tblLayout"):
            for old in tblPr.findall(qn(tag)):
                tblPr.remove(old)
        tblW = OxmlElement("w:tblW")
        tblW.set(qn("w:w"), "8504")
        tblW.set(qn("w:type"), "dxa")
        tblPr.append(tblW)
        tblLayout = OxmlElement("w:tblLayout")
        tblLayout.set(qn("w:type"), "fixed")
        tblPr.append(tblLayout)
        tblPr.append(parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        ))
        col_widths = [900, 6704, 900]
        for ci, cw in enumerate(col_widths):
            cell = eq_tbl.cell(0, ci)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            tcPr = cell._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:tcW")):
                tcPr.remove(old)
            tcW = OxmlElement("w:tcW")
            tcW.set(qn("w:w"), str(cw))
            tcW.set(qn("w:type"), "dxa")
            tcPr.append(tcW)
            set_cell_margins(cell, top=40, bottom=40, left=0, right=0)

        # Move OMML math block into center cell
        mid_p = eq_tbl.cell(0, 1).paragraphs[0]
        mid_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        mid_p.paragraph_format.space_before = Pt(2)
        mid_p.paragraph_format.space_after = Pt(2)
        mid_p.paragraph_format.first_line_indent = Pt(0)
        for om in omath_paras:
            mid_p._p.append(copy.deepcopy(om))

        # Put right-aligned equation number （1）, （2） into right cell
        num_p = eq_tbl.cell(0, 2).paragraphs[0]
        num_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        num_p.paragraph_format.space_before = Pt(2)
        num_p.paragraph_format.space_after = Pt(2)
        num_p.paragraph_format.first_line_indent = Pt(0)
        r_num = num_p.add_run(f"（{eq_idx}）")
        set_run_font(r_num, zh_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=False)

        # Move eq_tbl XML right before original paragraph, then remove original paragraph
        p._p.addprevious(eq_tbl._tbl)
        p._p.getparent().remove(p._p)


def update_toc_and_export_pdf(docx_path, pdf_path):
    """Use Microsoft Word COM to update TOC page numbers, re-save DOCX, and export PDF."""
    import win32com.client as win32

    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    doc = None
    try:
        doc = word.Documents.Open(str(docx_path.resolve()))
        doc.Repaginate()
        for toc in doc.TablesOfContents:
            toc.Update()
        doc.Fields.Update()
        doc.Repaginate()
        for toc in doc.TablesOfContents:
            toc.UpdatePageNumbers()
        doc.Save()
        # 17 = wdFormatPDF
        doc.SaveAs(str(pdf_path.resolve()), FileFormat=17)
        print(f"  -> Word COM updated TOC & exported PDF: {pdf_path.name} ({doc.ComputeStatistics(2)} pages)")
    finally:
        if doc is not None:
            doc.Close(SaveChanges=False)
        word.Quit()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--all"
    if mode in ("--all", "--docx-only"):
        md_text = MD_PATH.read_text(encoding="utf-8")
        parts = parse_manuscript(md_text)

        print("[1/4] Converting Markdown body (with native OMML equations & images) via Pandoc...")
        body_doc = compile_body_with_pandoc(parts["body_md"])

        print("[2/4] Loading user's course paper cover & building ZH Abstract / TOC / Body...")
        main_doc = Document(str(COVER_DOCX))
        configure_styles(main_doc)
        build_front_matter(main_doc, parts)
        append_body_preserving_media(main_doc, body_doc)

        print("[3/4] Applying SWUFE typography, margins, per-section page numbers & three-line tables...")
        style_body_elements(main_doc)
        main_doc.save(str(OUT_DOCX))
        print(f"  -> Saved {OUT_DOCX.name} ({OUT_DOCX.stat().st_size / 1024:.1f} KB, {len(main_doc.tables)-1} three-line tables + 1 cover box)")

        # Cleanup temp files
        TEMP_BODY_MD.unlink(missing_ok=True)
        TEMP_BODY_DOCX.unlink(missing_ok=True)

    if mode in ("--all", "--pdf-only"):
        print("[4/4] Updating TOC fields and exporting PDF via Microsoft Word COM...")
        update_toc_and_export_pdf(OUT_DOCX, OUT_PDF)
        print("================ DOCX & PDF COMPILATION COMPLETE ================")


if __name__ == "__main__":
    main()
