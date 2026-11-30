"""Builds the Word (.docx) version of the report from the LaTeX source in ../chapters.
Run:  python build_docx.py [output.docx]
Format: A4, Times New Roman 12 pt justified, 1.5 spacing (1.0 for tables, captions, references), margins left 1.5 in and
others 1 in, chapter heads 16 pt bold caps centred, section 14 pt bold, subsection 12 pt bold, header = project title (10 pt, right),
footer = department (10 pt, left) + page number (centre), Roman then Arabic page numbers, black-and-white tables.
Document properties are cleared; only the author line 'Parth, Harshini and Dhruv' is kept."""
import re, sys, shutil, tempfile, zipfile, textwrap, datetime
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, Mm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUTFILE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Rice_Crop_Failure_Early_Warning_Report.docx"
TMP = Path(tempfile.mkdtemp())
TW = 5.77                      # text width in inches
AUTHORS = "Parth, Harshini and Dhruv"
FONT = "Times New Roman"

# ----------------------------------------------------------------------------------------- reading the LaTeX
def expand(p):
    t = p.read_text(encoding="utf8")
    t = re.sub(r"(?m)(?<!\\)%.*$", "", t)
    t = re.sub(r"\\addcontentsline\{[^}]*\}\{[^}]*\}\{[^}]*\}", "", t)
    return re.sub(r"\\input\{([^}]*)\}", lambda m: expand(ROOT / (m.group(1) + ".tex")), t)

main_tex = (ROOT / "main.tex").read_text(encoding="utf8")
MAC = {m.group(1): m.group(2) for m in re.finditer(r"(?m)^\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", main_tex)}

def macro(n):
    v = MAC[n]
    if "hspace" in v:
        return "_" * 22
    return v.replace("\\ ", " ").replace("\\_", "_")

def group(s, i):
    d, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            d += 1
        elif c == "}":
            d -= 1
            if d == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced group: " + s[i:i + 60])

ACCENT = {"'e": "é", "'i": "í", "'a": "á", "'o": "ó", "'u": "ú", "'E": "É"}
LABELS, CITES, HEAD_ENTRIES, FIG_ENTRIES, TAB_ENTRIES = {}, {}, [], [], []

def math(m):
    s = m
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "%").replace("\\le", "≤").replace("\\pm", "±").replace("\\times", "×").replace("\\ldots", "…")
    s = s.replace("^\\circ", "°").replace("^2", "²").replace("\\rho", "ρ").replace("\\sigma", "σ").replace("\\,", " ")
    s = re.sub(r"\\hat\s*(\w)", lambda m_: m_.group(1) + "\u0302", s)
    s = re.sub(r"(?<![\w.)])-(?=\d)", "−", s)
    s = re.sub(r"\s-\s", " − ", s)
    s = s.replace("\\", "").replace("{", "").replace("}", "")
    return s

def cite_text(keys):
    nums = sorted({CITES.get(k.strip(), 0) for k in keys.split(",")})
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append(f"[{nums[i]}]–[{nums[j]}]")
        else:
            parts += [f"[{n}]" for n in nums[i:j + 1]]
        i = j + 1
    return ", ".join(parts)

def parse_inline(s, b=False, it=False, mo=False):
    out, buf, i = [], "", 0
    def flush():
        nonlocal buf
        if buf:
            out.append((buf, b, it, mo))
            buf = ""
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([a-zA-Z]+)\*?", s[i:])
            if m:
                cmd, j = m.group(1), i + m.end()
                if cmd in ("textbf", "hd", "emph", "textit", "texttt", "underline", "url"):
                    while j < len(s) and s[j] == " ":
                        j += 1
                    if j < len(s) and s[j] == "{":
                        inner, k = group(s, j)
                        flush()
                        if cmd == "underline" and "hspace" in inner:
                            buf += "_" * 20
                        else:
                            out += parse_inline(inner, b or cmd in ("textbf", "hd"), it or cmd in ("emph", "textit"), mo or cmd == "texttt")
                        i = k
                        continue
                elif cmd == "cite":
                    inner, k = group(s, j)
                    buf += cite_text(inner)
                    i = k
                    continue
                elif cmd == "ref":
                    inner, k = group(s, j)
                    buf += LABELS.get(inner, "??")
                    i = k
                    continue
                elif cmd in ("label", "hspace", "vspace", "hfill"):
                    if j < len(s) and s[j] == "{":
                        _, k = group(s, j)
                        i = k
                        continue
                elif cmd in ("ldots", "dots"):
                    buf += "…"
                elif cmd in ("quad", "qquad"):
                    buf += " "
                elif cmd == "times":
                    buf += "×"
                # unknown commands are dropped together with one following space
                i = j + (1 if j < len(s) and s[j] == " " else 0)
                continue
            n = s[i + 1] if i + 1 < len(s) else ""
            if n in "%&_#${}":
                buf += n; i += 2
            elif n == " ":
                buf += " "; i += 2
            elif n == ",":
                buf += "\u2009"; i += 2
            elif n == "'":
                key = "'" + s[i + 2]
                buf += ACCENT.get(key, s[i + 2]); i += 3
            elif n == "\\":
                buf += "\n"; i += 2
            else:
                i += 2
        elif c == "$":
            j = s.index("$", i + 1)
            buf += math(s[i + 1:j]); i = j + 1
        elif c == "~":
            buf += "\u00a0"; i += 1
        elif c in "{}":
            i += 1
        elif s.startswith("---", i):
            buf += "—"; i += 3
        elif s.startswith("--", i):
            buf += "–"; i += 2
        elif s.startswith("``", i):
            buf += "“"; i += 2
        elif s.startswith("''", i):
            buf += "”"; i += 2
        elif c == "`":
            buf += "‘"; i += 1
        elif c == "'":
            buf += "’"; i += 1
        else:
            buf += c; i += 1
    flush()
    return out

def plain(s):
    return "".join(t for t, *_ in parse_inline(s)).replace("\n", " ").strip()

# ----------------------------------------------------------------------------------------- word helpers
def set_font(style, name=FONT, size=None, bold=None, italic=None, color=RGBColor(0, 0, 0)):
    f = style.font
    f.name = name
    if size: f.size = Pt(size)
    if bold is not None: f.bold = bold
    if italic is not None: f.italic = italic
    if color is not None: f.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        if rf.get(qn("w:" + a)) is not None:
            del rf.attrib[qn("w:" + a)]
    for a in ("ascii", "hAnsi", "eastAsia", "cs"):
        rf.set(qn("w:" + a), name)

def new_style(doc, name, base="Normal", size=12, bold=False, align=None, spacing=1.0, after=0, before=0, keep_next=False, font=FONT, italic=False):
    st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    st.base_style = doc.styles[base]
    set_font(st, font, size, bold, italic)
    pf = st.paragraph_format
    pf.line_spacing = spacing; pf.space_after = Pt(after); pf.space_before = Pt(before); pf.keep_with_next = keep_next
    if align is not None: pf.alignment = align
    return st

def field_run(par, instr, size=None):
    for kind, text in (("begin", None), (None, instr), ("separate", None), (None, "1"), ("end", None)):
        r = par.add_run()
        if size: r.font.size = Pt(size)
        if kind:
            fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r._r.append(fc)
        elif text == instr:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = " " + instr + " "; r._r.append(it)
        else:
            r.text = text

def border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcPr.append(b)
    for edge, sz in kw.items():
        e = b.find(qn("w:" + edge))
        if e is None:
            e = OxmlElement("w:" + edge); b.append(e)
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")

def clean_img(path):
    out = TMP / (path.stem + "_clean.png")
    im = Image.open(path); im.load()
    if im.mode not in ("RGB", "RGBA", "L"):
        im = im.convert("RGBA")
    im.save(out, format="PNG")                       # saved without any text chunks / metadata
    return out

def diagrams():
    def box(ax, x, y, w, h, txt, color, fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=color, ec="black", lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)
    fig, ax = plt.subplots(figsize=(6.2, 3.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    layers = [("Presentation layer – React pages, ECharts charts, KaTeX formulas,\nmap, advice in three languages", "#d9f0dc"),
              ("API layer (FastAPI) – routes for data, lab, predict and ops;\njob queue with progress stream; rate limit", "#dbe7f5"),
              ("Machine learning layer (ml/) – features, models, cross-validation, training,\nevaluation, SHAP, advice, drift, fairness", "#dbe7f5"),
              ("Data layer (data/) – panel table, daily weather, trained model,\nhold-out predictions, map outlines", "#fbe3c7")]
    for k, (t, c) in enumerate(layers):
        y = 4.75 - k * 1.6
        box(ax, 0.6, y, 8.8, 1.0, t, c, 8.5)
        if k < 3:
            ax.annotate("", xy=(5, y - 0.02), xytext=(5, y - 0.58), arrowprops=dict(arrowstyle="<->", lw=1))
    fig.savefig(TMP / "arch.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.2, 3.4)); ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
    pos = {"a": (0, 5, "Yields\nIMD weather\nboundaries", "#fbe3c7"), "b": (3.2, 5, "Match districts\nbuild panel", "#dbe7f5"),
           "c": (6.4, 5, "Stage features\nSPEI, history", "#dbe7f5"), "d": (6.4, 2.5, "Train and test\nforward in time", "#dbe7f5"),
           "e": (3.2, 2.5, "Model and\ndata files", "#d9f0dc"), "f": (0, 2.5, "FastAPI\nserver", "#dbe7f5"),
           "g": (0, 0, "React\npages", "#d9f0dc"), "h": (3.2, 0, "User inputs\nwhat-if", "#fbe3c7")}
    for k, (x, y, t, c) in pos.items():
        box(ax, x, y, 2.6, 1.4, t, c, 8)
    def arrow(p, q):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="->", lw=1))
    arrow((2.6, 5.7), (3.2, 5.7)); arrow((5.8, 5.7), (6.4, 5.7)); arrow((7.7, 5.0), (7.7, 3.9)); arrow((6.4, 3.2), (5.8, 3.2))
    arrow((3.2, 3.2), (2.6, 3.2)); arrow((1.0, 2.5), (1.0, 1.4)); arrow((3.2, 0.7), (2.6, 0.7)); arrow((2.2, 1.4), (2.2, 2.5))
    fig.savefig(TMP / "block.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    return {"fig:arch": clean_img(TMP / "arch.png"), "fig:block": clean_img(TMP / "block.png")}

def eq_text(t):
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", t)
    t = t.replace("\\operatorname{Var}", "Var").replace("\\,", " ").replace("\\%", "%")
    t = re.sub(r"\\hat\s*f", "f\u0302", t)
    for _ in range(2):
        t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", lambda m: (m.group(1) if re.fullmatch(r"\w+", m.group(1)) else "(" + m.group(1) + ")") + " / " + (m.group(2) if re.fullmatch(r"\w+", m.group(2)) else "(" + m.group(2) + ")"), t)
    t = t.replace("\\times", "×").replace("\\rho", "ρ").replace("\\sigma", "σ").replace("^2", "²").replace("\\", "").replace("{", "").replace("}", "")
    t = re.sub(r"(?<=\s)-(?=\s)", "−", t)
    return re.sub(r"\s+", " ", t).strip(" .,")

# ----------------------------------------------------------------------------------------- the builder
class Builder:
    def __init__(self, emit_labels_only):
        self.pass1 = emit_labels_only
        self.doc = Document()
        self.chap = 0; self.sec = 0; self.sub = 0; self.fig = 0; self.tab = 0; self.lst = 0
        self.appx = False; self.appx_n = 0; self.cprefix = ""
        self.pending_lead = None
        self.diag = DIAG
        self.setup_styles()

    # -- styles and page set-up
    def setup_styles(self):
        d = self.doc; st = d.styles
        n = st["Normal"]; set_font(n, FONT, 12)
        n.paragraph_format.line_spacing = 1.5; n.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        n.paragraph_format.space_after = Pt(4); n.paragraph_format.space_before = Pt(0)
        h1 = st["Heading 1"]; set_font(h1, FONT, 16, True)
        h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER; h1.paragraph_format.page_break_before = True
        h1.paragraph_format.space_before = Pt(0); h1.paragraph_format.space_after = Pt(14); h1.paragraph_format.line_spacing = 1.15; h1.paragraph_format.keep_with_next = True
        h2 = st["Heading 2"]; set_font(h2, FONT, 14, True)
        h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT; h2.paragraph_format.space_before = Pt(12); h2.paragraph_format.space_after = Pt(4); h2.paragraph_format.line_spacing = 1.15; h2.paragraph_format.keep_with_next = True
        h3 = st["Heading 3"]; set_font(h3, FONT, 12, True)
        h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT; h3.paragraph_format.space_before = Pt(9); h3.paragraph_format.space_after = Pt(3); h3.paragraph_format.line_spacing = 1.15; h3.paragraph_format.keep_with_next = True
        new_style(d, "Front Heading", "Normal", 16, True, WD_ALIGN_PARAGRAPH.CENTER, 1.15, 14, 0, True).paragraph_format.page_break_before = True
        new_style(d, "Table Text", "Normal", 10, False, WD_ALIGN_PARAGRAPH.LEFT, 1.0, 1, 1)
        new_style(d, "Figure Caption", "Normal", 11, False, WD_ALIGN_PARAGRAPH.CENTER, 1.0, 8, 3)
        tc = new_style(d, "Table Caption", "Normal", 11, False, WD_ALIGN_PARAGRAPH.CENTER, 1.0, 3, 8, True)
        new_style(d, "Code Text", "Normal", 8.5, False, WD_ALIGN_PARAGRAPH.LEFT, 1.0, 0, 0, font="Courier New")
        r = new_style(d, "Reference", "Normal", 11, False, WD_ALIGN_PARAGRAPH.LEFT, 1.0, 5)
        r.paragraph_format.left_indent = Inches(0.4); r.paragraph_format.first_line_indent = Inches(-0.4)
        new_style(d, "List Item", "Normal", 12, False, WD_ALIGN_PARAGRAPH.JUSTIFY, 1.5, 2)
        for nm, ind in (("TOC 1", 0), ("TOC 2", 0.3)):
            s = new_style(d, nm, "Normal", 12, False, WD_ALIGN_PARAGRAPH.LEFT, 1.0, 3)
            s.paragraph_format.left_indent = Inches(ind)
        new_style(d, "Table of Figures", "Normal", 12, False, WD_ALIGN_PARAGRAPH.LEFT, 1.0, 3)
        st_el = d.settings.element
        uf = OxmlElement("w:updateFields"); uf.set(qn("w:val"), "true"); st_el.append(uf)
        s0 = d.sections[0]
        for s in (s0,):
            self.page(s)

    def page(self, s):
        s.page_width, s.page_height = Mm(210), Mm(297)
        s.left_margin, s.right_margin, s.top_margin, s.bottom_margin = Inches(1.5), Inches(1), Inches(1), Inches(1)
        s.header_distance = s.footer_distance = Inches(0.5)

    def numfmt(self, section, fmt, start=1):
        sp = section._sectPr
        for old in sp.findall(qn("w:pgNumType")):
            sp.remove(old)
        pg = OxmlElement("w:pgNumType"); pg.set(qn("w:fmt"), fmt); pg.set(qn("w:start"), str(start))
        cols = sp.find(qn("w:cols"))
        if cols is not None: cols.addprevious(pg)
        else: sp.append(pg)

    def header_footer(self, section):
        section.header.is_linked_to_previous = False; section.footer.is_linked_to_previous = False
        hp = section.header.paragraphs[0]; hp.text = ""; hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = hp.add_run(macro("ProjectTitle")); r.font.size = Pt(10); r.font.name = FONT
        pPr = hp._p.get_or_add_pPr(); bd = OxmlElement("w:pBdr"); bt = OxmlElement("w:bottom")
        for k, v in (("val", "single"), ("sz", "4"), ("space", "1"), ("color", "000000")): bt.set(qn("w:" + k), v)
        bd.append(bt); pPr.append(bd)
        fp = section.footer.paragraphs[0]; fp.text = ""; fp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        fp.paragraph_format.tab_stops.add_tab_stop(Inches(TW / 2), WD_TAB_ALIGNMENT.CENTER)
        r = fp.add_run("Dept. of Computer Engineering, MITAOE"); r.font.size = Pt(10); r.font.name = FONT
        r = fp.add_run("\t"); r.font.size = Pt(10)
        field_run(fp, "PAGE", 10)

    # -- low level emitters
    def para(self, style="Normal", runs=None, align=None, keep=False):
        p = self.doc.add_paragraph(style=style)
        if align is not None: p.alignment = align
        if keep: p.paragraph_format.keep_with_next = True
        for t, b, i, m in (runs or []):
            self.run(p, t, b, i, m)
        return p

    def run(self, p, t, b=False, i=False, m=False, size=None):
        parts = t.split("\n")
        for k, part in enumerate(parts):
            r = p.add_run(part); r.bold = b or None; r.italic = i or None
            if m:
                r.font.name = "Courier New"; r.font.size = Pt(size or 10)
                r._r.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Courier New")
            elif size:
                r.font.size = Pt(size)
            if k < len(parts) - 1: r.add_break()

    def text_par(self, s, style="Normal"):
        runs = parse_inline(s.strip())
        if self.pending_lead:
            runs = [(self.pending_lead + " ", True, False, False)] + runs; self.pending_lead = None
        return self.para(style, runs)

    # -- numbering helpers
    @property
    def cp(self):
        return self.cprefix if self.appx else str(self.chap)

    def heading(self, level, title, starred=False, label=None):
        t = plain(title)
        if level == 1:
            if starred:
                text = t.upper(); self.cprefix_label = None
            else:
                if self.appx:
                    self.appx_n += 1; self.cprefix = chr(64 + self.appx_n); head = "APPENDIX " + self.cprefix
                else:
                    self.chap += 1; head = f"CHAPTER {self.chap}"
                self.sec = self.sub = 0; self.fig = self.tab = self.lst = 0
                text = head + "\n" + t.upper()
            p = self.doc.add_paragraph(style="Heading 1")
            self.run(p, text, True)
            HEAD_ENTRIES_NEW.append((1, text.replace("\n", " ")))
            num = str(self.chap) if not starred and not self.appx else self.cprefix
        elif level == 2:
            if starred:
                text = t; num = None
            else:
                self.sec += 1; self.sub = 0; num = f"{self.cp}.{self.sec}"; text = f"{num}  {t}"
            p = self.doc.add_paragraph(style="Heading 2"); self.run(p, text, True)
            HEAD_ENTRIES_NEW.append((2, text))
        else:
            self.sub += 1; num = f"{self.cp}.{self.sec}.{self.sub}"
            p = self.doc.add_paragraph(style="Heading 3"); self.run(p, f"{num}  {t}", True)
        if label and num: LABELS[label] = num

    def picture(self, path, frac):
        img = Image.open(path); w, h = img.size
        width = frac * TW
        if width * h / w > 8.3: width = 8.3 * w / h
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
        p.paragraph_format.line_spacing = 1.0; p.paragraph_format.space_before = Pt(6)
        p.add_run().add_picture(str(clean_img(Path(path))) if not str(path).startswith(str(TMP)) else str(path), width=Inches(width))

    def figure(self, path, frac, caption, label):
        self.fig += 1; num = f"{self.cp}.{self.fig}"
        if label: LABELS[label] = num
        self.picture(path, frac)
        text = f"Figure {num}: " + plain(caption)
        p = self.doc.add_paragraph(style="Figure Caption"); self.run(p, text)
        FIG_ENTRIES_NEW.append(text)

    def table(self, rows, widths, caption, label, header_rows=1, grid=False, rules=None, caption_on=True):
        if caption_on:
            self.tab += 1; num = f"{self.cp}.{self.tab}"
            if label: LABELS[label] = num
            text = f"Table {num}: " + plain(caption)
            p = self.doc.add_paragraph(style="Table Caption"); self.run(p, text); TAB_ENTRIES_NEW.append(text)
        ncol = max(len(r) for r in rows)
        t = self.doc.add_table(rows=len(rows), cols=ncol)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
        if grid: t.style = self.doc.styles["Table Grid"]
        tblPr = t._tbl.tblPr; lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
        for ri, row in enumerate(rows):
            for ci in range(ncol):
                cell = t.cell(ri, ci); cell.width = Inches(widths[ci])
                cp = cell.paragraphs[0]; cp.style = self.doc.styles["Table Text"]
                txt = row[ci] if ci < len(row) else ""
                for tt, b, i, m in parse_inline(txt):
                    self.run(cp, tt, b, i, m, size=9.5 if m else None)
                if not grid and rules:
                    top, bottom = rules.get(ri, (0, 0))
                    kw = {}
                    if top: kw["top"] = top
                    if bottom: kw["bottom"] = bottom
                    if kw: border(cell, **kw)
        sp = self.doc.add_paragraph(); sp.paragraph_format.space_after = Pt(4); sp.paragraph_format.line_spacing = 0.6
        return t

    # -- table / list / listing parsers
    def parse_table_env(self, body):
        cap = ""; label = None
        m = re.search(r"\\caption\{", body)
        if m: cap, _ = group(body, m.end() - 1)
        ml = re.search(r"\\label\{([^}]+)\}", body)
        if ml: label = ml.group(1)
        mt = re.search(r"\\begin\{(tabularx|tabular)\}", body)
        name = mt.group(1); k = mt.end()
        if name == "tabularx": _, k = group(body, k)
        spec, k = group(body, k)
        inner = body[k:body.index("\\end{" + name + "}")]
        cols = re.findall(r"p\{[^{}]*\}|[lcrX]", spec)
        chunks = re.split(r"\\\\(?:\[[^\]]*\])?", inner)
        rows, rules, trailing = [], {}, []
        for ch in chunks:
            rs = re.findall(r"\\(toprule|midrule|bottomrule|hline)", ch)
            ch2 = re.sub(r"\\(toprule|midrule|bottomrule|hline)", "", ch)
            ch2 = re.sub(r"\\renewcommand\{[^}]*\}\{[^}]*\}|\\small|\\centering", "", ch2).strip()
            if not ch2:
                trailing += rs; continue
            idx = len(rows)
            for r_ in rs:
                if r_ == "toprule": rules[idx] = (12, rules.get(idx, (0, 0))[1])
                else: rules[idx] = (6, rules.get(idx, (0, 0))[1])
            rows.append([c.strip() for c in re.split(r"(?<!\\)&", ch2)])
        if "bottomrule" in trailing or "hline" in trailing:
            last = len(rows) - 1; rules[last] = (rules.get(last, (0, 0))[0], 12)
        widths = self.col_widths(cols, rows)
        self.table(rows, widths, cap, label, rules=rules)

    def col_widths(self, cols, rows):
        n = len(cols); w = [0.0] * n; xs = []
        for i, c in enumerate(cols):
            if c.startswith("p{"):
                m = re.match(r"p\{([0-9.]+)\\textwidth\}", c); w[i] = float(m.group(1)) * TW if m else 1.5
            elif c == "X":
                xs.append(i)
            else:
                mx = max((len(plain(r[i])) if i < len(r) else 0) for r in rows)
                w[i] = min(max(0.072 * mx + 0.25, 0.5), 2.2)
        used = sum(w)
        if xs:
            share = max((TW - used) / len(xs), 1.0)
            for i in xs: w[i] = share
        tot = sum(w)
        if tot > TW:
            w = [x * TW / tot for x in w]
        return w

    def parse_list(self, kind, body, ordered):
        items = re.split(r"\\item\b", body)[1:]
        for k, it in enumerate(items, 1):
            lead = ""
            if kind == "description":
                m = re.match(r"\s*\[([^\]]*)\]", it)
                if m: lead = m.group(1); it = it[m.end():]
            runs = []
            if kind == "description":
                runs = [(plain(lead) + ": ", True, False, False)]
            else:
                runs = [(f"{k}.\t" if ordered else "•\t", False, False, False)]
            runs += parse_inline(re.sub(r"\s+", " ", it).strip())
            p = self.para("List Item", runs)
            p.paragraph_format.left_indent = Inches(0.4 if kind != "description" else 0.2)
            p.paragraph_format.first_line_indent = Inches(-0.3 if kind != "description" else 0)
            if kind != "description": p.paragraph_format.tab_stops.add_tab_stop(Inches(0.4))

    def listing(self, opts, body):
        cap = ""
        m = re.search(r"caption=\{(.*)\}\s*\]?\s*$", opts or "", flags=re.S)
        if m: cap = m.group(1)
        t = self.doc.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = t.cell(0, 0); cell.width = Inches(TW)
        border(cell, top=6, bottom=6, left=6, right=6)
        lines = body.strip("\n").split("\n")
        for k, ln in enumerate(lines):
            p = cell.paragraphs[0] if k == 0 else cell.add_paragraph()
            p.style = self.doc.styles["Code Text"]; r = p.add_run(ln if ln else " "); r.font.name = "Courier New"
        self.lst += 1; text = f"Listing {self.cp}.{self.lst}: " + plain(cap)
        p = self.doc.add_paragraph(style="Figure Caption"); self.run(p, text)

    # -- main text processor
    def process(self, text):
        START = re.compile(r"\\(chapter\*?|section\*?|subsection|subsubsection|paragraph)\{|\\begin\{(itemize|enumerate|description|table|figure|lstlisting)\}(\[[^\]]*\])?|\\\[|\\shot\{|\\appendix\b")
        pos = 0
        while True:
            m = START.search(text, pos)
            self.flush(text[pos:m.start() if m else len(text)])
            if not m: break
            g = m.group(0)
            if g.startswith("\\appendix"):
                self.appx = True; pos = m.end(); continue
            if m.group(1):
                name = m.group(1); title, k = group(text, m.end() - 1)
                if name == "paragraph":
                    self.pending_lead = plain(title); pos = k; continue
                lab = re.match(r"\s*\\label\{([^}]+)\}", text[k:])
                label = None
                if lab: label = lab.group(1); k += lab.end()
                starred = name.endswith("*"); lvl = {"chapter": 1, "section": 2, "subsection": 3, "subsubsection": 3}[name.rstrip("*")]
                self.heading(lvl, title, starred, label); pos = k; continue
            if g.startswith("\\["):
                end = text.index("\\]", m.end()); eq = eq_text(text[m.end():end])
                p = self.para("Normal", [(eq, False, True, False)], WD_ALIGN_PARAGRAPH.CENTER); pos = end + 2; continue
            if g.startswith("\\shot{"):
                f, k = group(text, m.end() - 1); k2 = k
                cap, k = group(text, k); lab, k = group(text, k); wd, k = group(text, k)
                self.figure(ROOT / "screens" / f, float(wd), cap, lab); pos = k; continue
            env = m.group(2); end = text.index("\\end{" + env + "}", m.end()); body = text[m.end():end]
            if env in ("itemize", "enumerate", "description"):
                self.parse_list(env, body, env == "enumerate")
            elif env == "table":
                self.parse_table_env(body)
            elif env == "figure":
                lab = re.search(r"\\label\{([^}]+)\}", body); label = lab.group(1) if lab else None
                cm = re.search(r"\\caption\{", body); cap, _ = group(body, cm.end() - 1)
                ig = re.search(r"\\includegraphics\[width=([0-9.]+)\\textwidth\]\{([^}]*)\}", body)
                if ig:
                    path = ROOT / "figures" / ig.group(2); self.figure(path, float(ig.group(1)), cap, label)
                else:
                    self.figure(self.diag[label], 0.95, cap, label)
            elif env == "lstlisting":
                self.listing(m.group(3), body)
            pos = end + len("\\end{" + env + "}")

    def flush(self, chunk):
        chunk = re.sub(r"\\(centering|noindent|medskip|bigskip|smallskip|clearpage|newpage|begin\{center\}|end\{center\})", " ", chunk)
        chunk = re.sub(r"\\vspace\*?\{[^}]*\}", " ", chunk)
        for par in re.split(r"\n\s*\n", chunk):
            par = re.sub(r"\s+", " ", par).strip()
            if par:
                self.text_par(par)

DIAG = {}
HEAD_ENTRIES_NEW, FIG_ENTRIES_NEW, TAB_ENTRIES_NEW = [], [], []

# ----------------------------------------------------------------------------------------- whole document
def toc_field(b, entries, instr, style_for):
    doc = b.doc
    paras = []
    for k, (lvl, text) in enumerate(entries):
        p = doc.add_paragraph(style=style_for(lvl)); paras.append(p)
        if k == 0:
            for kind, txt in (("begin", None), ("instr", instr), ("separate", None)):
                r = p.add_run()
                if kind == "instr":
                    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = " " + txt + " "; r._r.append(it)
                else:
                    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r._r.append(fc)
        p.add_run(text)
    r = paras[-1].add_run(); fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "end"); r._r.append(fc)

def front_heading(b, text):
    p = b.doc.add_paragraph(style="Front Heading"); b.run(p, text, True)

def cover_block(b, with_break=True):
    d = b.doc
    def c(text, size=12, bold=False, italic=False, after=6):
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.line_spacing = 1.0; p.paragraph_format.space_after = Pt(after)
        r = p.add_run(text); r.font.size = Pt(size); r.bold = bold or None; r.italic = italic or None
        return p
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(clean_img(ROOT / "figures" / "mitaoe_logo.png")), width=Inches(0.62 * TW)); p.paragraph_format.space_after = Pt(10)
    c(macro("DeptName"), 13, True, after=12)
    c("PROJECT REPORT", 13, True, after=8)
    c(macro("ProjectTitle"), 26, True, after=4)
    c(macro("ProjectSubtitle"), 15, True, after=8)
    c("A machine learning project on district-level rice yield and weather data from India", 12, italic=True, after=12)
    c("Submitted in partial fulfillment of the requirements for the award of the degree of", 12, after=4)
    c("Bachelor of Technology", 13, True, after=0)
    c("in Computer Engineering", 12, after=12)
    c("Submitted By", 13, True, after=4)
    rows = [["Sr. No.", "Team Member", "PRN"], ["1", macro("NameA"), macro("PRNa")], ["2", macro("NameB"), macro("PRNb")], ["3", macro("NameC"), macro("PRNc")]]
    t = b.table(rows, [0.7, 3.3, 1.6], "", None, grid=True, caption_on=False)
    for ri, row in enumerate(t.rows):
        for ci, cell in enumerate(row.cells):
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 1 and ri > 0 else WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:
                    r.font.size = Pt(11); r.bold = (ri == 0) or None
    for lab, key in (("Project Guide: ", "GuideName"), ("Academic Year: ", "AcademicYear"), ("Date of Submission: ", "SubmitDate")):
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.line_spacing = 1.0; p.paragraph_format.space_after = Pt(4)
        r = p.add_run(lab); r.bold = True; r.font.size = Pt(12); r2 = p.add_run(macro(key)); r2.font.size = Pt(12)
    c("", 6)
    c("MIT Academy of Engineering", 13, True, after=0)
    c("Alandi (D), Pune, Maharashtra", 12, True, after=0)

def build(pass1):
    b = Builder(pass1); d = b.doc
    HEAD_ENTRIES_NEW.clear(); FIG_ENTRIES_NEW.clear(); TAB_ENTRIES_NEW.clear()
    # cover (no number, no header/footer)
    cover_block(b)
    # prelim section (Roman numbers)
    s = d.add_section(WD_SECTION.NEW_PAGE); b.page(s); b.header_footer(s); b.numfmt(s, "lowerRoman", 1)
    cover_block(b)
    # certificate
    p = d.add_paragraph(style="Heading 1"); b.run(p, "CERTIFICATE", True); HEAD_ENTRIES_NEW.append((1, "CERTIFICATE"))
    b.para("Normal", parse_inline(f"This is to certify that the project report titled ``{macro('ProjectTitle')}: {macro('ProjectSubtitle')}'' is the genuine work of the following students. They did it under the guidance of {macro('GuideName')}, as part of the requirements for the degree of Bachelor of Technology in Computer Engineering."))
    for k, (n, prn) in enumerate((("NameA", "PRNa"), ("NameB", "PRNb"), ("NameC", "PRNc")), 1):
        q = b.para("List Item", [(f"{k}.\t{macro(n)} (PRN: {macro(prn)})", False, False, False)]); q.paragraph_format.left_indent = Inches(0.6); q.paragraph_format.first_line_indent = Inches(-0.3)
    for _ in range(3): d.add_paragraph()
    rows = [["Guide Signature:", "Head of Department:"], ["", ""], [macro("GuideName"), macro("HODName")], ["Date: ____________", "Place: ____________"]]
    t = b.table([[r[0], r[1]] for r in rows], [2.85, 2.85], "", None, caption_on=False)
    for row in t.rows:
        for cell in row.cells:
            for pp in cell.paragraphs:
                for r in pp.runs: r.font.size = Pt(12)
    # declaration
    p = d.add_paragraph(style="Heading 1"); b.run(p, "DECLARATION", True); HEAD_ENTRIES_NEW.append((1, "DECLARATION"))
    b.para("Normal", parse_inline(f"We declare that the project ``{macro('ProjectTitle')}: {macro('ProjectSubtitle')}'' was done by our team as an academic project. This report tells what we built, what we tested, what we found and where the work falls short. All data comes from public sources, and each outside source is named in the References."))
    b.para("Normal", [("Team Members:", True, False, False)])
    for n, prn in (("NameA", "PRNa"), ("NameB", "PRNb"), ("NameC", "PRNc")):
        q = b.para("List Item", [(f"•\t{macro(n)} – {macro(prn)}", False, False, False)]); q.paragraph_format.left_indent = Inches(0.6); q.paragraph_format.first_line_indent = Inches(-0.3)
    for _ in range(2): d.add_paragraph()
    b.para("Normal", [("Signatures of all group members:", True, False, False)])
    d.add_paragraph(); d.add_paragraph()
    t = b.table([["______________________", "______________________", "______________________"]], [1.92, 1.92, 1.92], "", None, caption_on=False)
    # acknowledgement and abstract from the LaTeX files
    b.process(expand(ROOT / "chapters" / "p3_ack.tex"))
    b.process(expand(ROOT / "chapters" / "p4_abstract.tex"))
    # contents, figures, tables (fields, with a static fallback)
    front_heading(b, "TABLE OF CONTENTS")
    ents = [(l, t_) for l, t_ in HEAD_ENTRIES] or [(1, "Right-click and choose Update Field to build the contents")]
    toc_field(b, ents, 'TOC \\o "1-2" \\h \\z \\u', lambda l: "TOC 1" if l == 1 else "TOC 2")
    front_heading(b, "LIST OF FIGURES")
    toc_field(b, [(1, x) for x in FIG_ENTRIES] or [(1, "Update field")], 'TOC \\h \\z \\t "Figure Caption,1"', lambda l: "Table of Figures")
    front_heading(b, "LIST OF TABLES")
    toc_field(b, [(1, x) for x in TAB_ENTRIES] or [(1, "Update field")], 'TOC \\h \\z \\t "Table Caption,1"', lambda l: "Table of Figures")
    # abbreviations
    p = d.add_paragraph(style="Heading 1"); b.run(p, "LIST OF ABBREVIATIONS", True); HEAD_ENTRIES_NEW.append((1, "LIST OF ABBREVIATIONS"))
    ab = expand(ROOT / "chapters" / "p5_abbrev.tex")
    rows = []
    for line in re.findall(r"^(.+?)\s&\s(.+?)\\\\\s*$", ab, flags=re.M):
        rows.append([line[0].strip(), line[1].strip()])
    t = b.table(rows, [1.3, 4.4], "", None, caption_on=False)
    # main matter (Arabic numbers from 1)
    s = d.add_section(WD_SECTION.NEW_PAGE); b.page(s); b.numfmt(s, "decimal", 1)
    for n in ("c1_intro", "c2_survey", "c3_req", "c4_design", "c5_impl", "c6_results", "c7_conclusion"):
        b.process(expand(ROOT / "chapters" / (n + ".tex")))
    # references
    p = d.add_paragraph(style="Heading 1"); b.run(p, "REFERENCES", True); HEAD_ENTRIES_NEW.append((1, "REFERENCES"))
    refs = expand(ROOT / "chapters" / "refs.tex")
    items = re.split(r"\\bibitem\{([^}]+)\}\s*", refs)
    for k in range(1, len(items), 2):
        key, txt = items[k], items[k + 1].replace("\\end{thebibliography}", "")
        CITES.setdefault(key, (k + 1) // 2)
        runs = [(f"[{CITES[key]}]\t", False, False, False)] + parse_inline(re.sub(r"\s+", " ", txt).strip())
        q = b.para("Reference", runs); q.paragraph_format.tab_stops.add_tab_stop(Inches(0.4))
    # appendices
    b.process("\\appendix\n" + expand(ROOT / "chapters" / "appendices.tex"))
    return b

HEAD_ENTRIES = []; FIG_ENTRIES = []; TAB_ENTRIES = []

def postprocess(path):
    """Strip document properties: only the author line stays."""
    tmp = Path(str(path) + ".tmp")
    core = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f'<dc:creator>{AUTHORS}</dc:creator><dc:description>Made by {AUTHORS}</dc:description></cp:coreProperties>')
    app = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
           '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"></Properties>')
    with zipfile.ZipFile(path) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
        for item in zi.infolist():
            data = zi.read(item.filename)
            if item.filename == "docProps/core.xml": data = core.encode("utf8")
            elif item.filename == "docProps/app.xml": data = app.encode("utf8")
            elif item.filename.startswith("docProps/thumbnail"): continue
            elif item.filename == "_rels/.rels":
                data = re.sub(rb"<Relationship [^>]*thumbnail[^>]*/>", b"", data)
            zo.writestr(item.filename, data)
    tmp.replace(path)

if __name__ == "__main__":
    DIAG.update(diagrams())
    b1 = build(True)                                   # pass 1 only collects numbers, labels and list entries
    HEAD_ENTRIES[:] = list(HEAD_ENTRIES_NEW); FIG_ENTRIES[:] = list(FIG_ENTRIES_NEW); TAB_ENTRIES[:] = list(TAB_ENTRIES_NEW)
    b2 = build(False)
    cp = b2.doc.core_properties
    for a in ("title", "subject", "keywords", "category", "comments", "content_status", "identifier", "language", "version", "last_modified_by"):
        setattr(cp, a, "")
    cp.author = AUTHORS
    b2.doc.save(OUTFILE)
    postprocess(OUTFILE)
    shutil.rmtree(TMP, ignore_errors=True)
    print("written", OUTFILE, OUTFILE.stat().st_size // 1024, "KB;", "headings", len(HEAD_ENTRIES), "figures", len(FIG_ENTRIES), "tables", len(TAB_ENTRIES), "labels", len(LABELS), "cites", len(CITES))
