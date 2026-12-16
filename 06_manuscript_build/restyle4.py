"""LaTeX-style layout for the final Paper 1 Word file: Latin Modern Roman (embedded), single spacing, booktabs tables,
justified captions, superscript asterisks, declarations edited as requested."""
import sys, re, copy, zipfile, uuid
from lxml import etree
import docx, docx.enum.table, docx.text.run
from docx.shared import Pt, Cm, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml import OxmlElement as E
from docx.oxml.ns import qn

src, dst = sys.argv[1], sys.argv[2]
FONT = "Latin Modern Roman"
d = docx.Document(src)
_S = {st.name: st for st in d.styles}

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def sub(parent, tag, **attrs):
    el = E(tag)
    for k, v in attrs.items():
        el.set(qn("w:" + k), str(v))
    parent.append(el)
    return el


# ---------- text edits (declarations) ----------
def set_para(p, label, text):
    """Bold label followed by plain text, in the first run's formatting."""
    runs = p.runs
    runs[0].text = label
    keep = runs[0]._r
    for ch in list(p._p):
        if ch is not keep and ch.tag != qn("w:pPr"):
            p._p.remove(ch)
    r = p.add_run(" " + text)
    r.bold = False


# ---------- styles ----------
st_el = d.styles.element
for rf in st_el.iter(qn("w:rFonts")):
    for a in list(rf.attrib):
        del rf.attrib[a]
    for a in ("ascii", "hAnsi", "cs", "eastAsia"):
        rf.set(qn("w:" + a), FONT)
# docDefaults may have no rFonts element in some files
dd = st_el.find(qn("w:docDefaults"))
rpr = dd.find(qn("w:rPrDefault")).find(qn("w:rPr"))
if rpr.find(qn("w:rFonts")) is None:
    rf = E("w:rFonts"); [rf.set(qn("w:" + a), FONT) for a in ("ascii", "hAnsi", "cs", "eastAsia")]; rpr.insert(0, rf)


def style(name, size=None, bold=None, italic=None, align=None, before=None, after=None, line=1.0, keep_next=None,
          left=None, right=None, first=None, widow=True):
    s = _S[name]
    f = s.font
    f.name = FONT
    rf = s.element.get_or_add_rPr().find(qn("w:rFonts"))
    for a in ("ascii", "hAnsi", "cs", "eastAsia"):
        rf.set(qn("w:" + a), FONT)
    for a in list(rf.attrib):
        if "Theme" in a:
            del rf.attrib[a]
    if size: f.size = Pt(size)
    if bold is not None: f.bold = bold
    if italic is not None: f.italic = italic
    f.color.rgb = None if False else docx.shared.RGBColor(0, 0, 0)
    pf = s.paragraph_format
    if align is not None: pf.alignment = align
    if before is not None: pf.space_before = Pt(before)
    if after is not None: pf.space_after = Pt(after)
    pf.line_spacing = line
    if keep_next is not None: pf.keep_with_next = keep_next
    if left is not None: pf.left_indent = Pt(left)
    if right is not None: pf.right_indent = Pt(right)
    if first is not None: pf.first_line_indent = Pt(first)
    pf.widow_control = widow
    return s


BODY = 10.5
style("Normal", BODY, line=1.0, before=0, after=0)
style("Body Text", BODY, align=AL.JUSTIFY, before=0, after=5)
style("First Paragraph", BODY, align=AL.JUSTIFY, before=0, after=5)
style("Compact", 8.5, align=AL.LEFT, before=0, after=0)
style("Title", 17, bold=True, align=AL.CENTER, before=0, after=8)
style("Author", 11, align=AL.CENTER, before=0, after=4)
style("Affiliation", 8.5, align=AL.CENTER, before=0, after=1)
style("Heading 1", 12.5, bold=True, before=13, after=4, keep_next=True, align=AL.LEFT)
style("Heading 2", 10.5, bold=True, italic=False, before=9, after=3, keep_next=True, align=AL.LEFT)
style("Table Caption", 9, align=AL.JUSTIFY, before=9, after=3, keep_next=True)
style("Image Caption", 9, align=AL.JUSTIFY, before=3, after=10)
style("Captioned Figure", BODY, align=AL.CENTER, before=8, after=2, keep_next=True)
style("Bibliography", 8.5, align=AL.LEFT, before=0, after=2, left=17, first=-17)
for n in ("Heading 1", "Heading 2"):
    _S[n].font.italic = False

# ---------- page setup ----------
for sec in d.sections:
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.1)
    sec.top_margin = Cm(2.0); sec.bottom_margin = Cm(2.0)
    sec.header_distance = Cm(1.0); sec.footer_distance = Cm(1.0)
    sp = sec._sectPr
    for ln in sp.findall(qn("w:lnNumType")):
        sp.remove(ln)
TEXT_W = Cm(21.0 - 4.2)

# ---------- paragraph-level formatting ----------
STAR = "*"


def split_star(p):
    """Superscript every asterisk in the paragraph's direct runs."""
    for r in list(p.runs):
        t = r.text
        if STAR not in t or r._r.find(qn("w:drawing")) is not None:
            continue
        pieces = re.split(r"(\*)", t)
        parent = r._r.getparent()
        anchor = r._r
        first = True
        for piece in pieces:
            if piece == "":
                continue
            nr = copy.deepcopy(r._r)
            for tt in nr.findall(qn("w:t")):
                nr.remove(tt)
            tt = E("w:t"); tt.text = piece; tt.set("{http://www.w3.org/XML/1998/namespace}space", "preserve"); nr.append(tt)
            if piece == STAR:
                rp = nr.get_or_add_rPr()
                for va in rp.findall(qn("w:vertAlign")):
                    rp.remove(va)
                va = E("w:vertAlign"); va.set(qn("w:val"), "superscript"); rp.append(va)
            anchor.addnext(nr); anchor = nr
        parent.remove(r._r)


for p in d.paragraphs:
    t = p.text
    if re.match(r"^(Fig\. \d+|Table [AB]?\.?\d+)\s", t) and p.style.name in ("Image Caption", "Table Caption"):
        # bold label
        m = re.match(r"^(Fig\. \d+|Table [AB]?\.?\d+)", t)
        r0 = p.runs[0] if p.runs else None
        if r0 is not None and r0.text.startswith(m.group(1)) and r0.text != m.group(1):
            lab = m.group(1)
            nr = copy.deepcopy(r0._r)
            for tt in nr.findall(qn("w:t")): nr.remove(tt)
            tt = E("w:t"); tt.text = lab; nr.append(tt)
            r0._r.addprevious(nr)
            r0.text = r0.text[len(lab):]
            nrr = docx.text.run.Run(nr, p); nrr.bold = True
        elif r0 is not None and r0.text == m.group(1):
            r0.bold = True
    if t.startswith("Note"):
        pf = p.paragraph_format
        pf.space_before = Pt(3); pf.space_after = Pt(9); pf.alignment = AL.JUSTIFY
        for r in p.runs:
            r.font.size = Pt(8.5)
        pf.keep_together = True
    if STAR in t and not p.style.name == "Bibliography":
        split_star(p)

# ---------- figures: stay inside the text width ----------
for shp in d.inline_shapes:
    ext = shp._inline.extent
    if ext.cx > TEXT_W:
        ratio = TEXT_W / ext.cx
        ext.cx = int(ext.cx * ratio); ext.cy = int(ext.cy * ratio)
        for pic_ext in shp._inline.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}ext"):
            pic_ext.set("cx", str(ext.cx)); pic_ext.set("cy", str(ext.cy))

# ---------- tables: booktabs ----------
NUM = re.compile(r"^[\s−\-+–]?[\d\[(]|^[\d.]+$|^[–—]$|^n/?a$", re.I)


def set_borders(tbl):
    tp = tbl._tbl.tblPr
    for b in tp.findall(qn("w:tblBorders")):
        tp.remove(b)
    tb = E("w:tblBorders")
    for side, val, sz in (("top", "single", 10), ("left", "nil", 0), ("bottom", "single", 10), ("right", "nil", 0), ("insideH", "nil", 0), ("insideV", "nil", 0)):
        el = sub(tb, "w:" + side, val=val, sz=sz, space=0, color="000000")
    tp.append(tb)
    for m in tp.findall(qn("w:tblCellMar")):
        tp.remove(m)
    mar = E("w:tblCellMar")
    for side, w in (("top", 25), ("left", 70), ("bottom", 25), ("right", 70)):
        sub(mar, "w:" + side, w=w, type="dxa")
    tp.append(mar)
    for lay in tp.findall(qn("w:tblLayout")):
        tp.remove(lay)
    lay = E("w:tblLayout"); lay.set(qn("w:type"), "autofit"); tp.append(lay)
    for jc in tp.findall(qn("w:jc")):
        tp.remove(jc)
    jc = E("w:jc"); jc.set(qn("w:val"), "center"); tp.append(jc)


def cell_border_bottom(cell, sz):
    tcPr = cell._tc.get_or_add_tcPr()
    for b in tcPr.findall(qn("w:tcBorders")):
        tcPr.remove(b)
    tcb = E("w:tcBorders")
    sub(tcb, "w:bottom", val="single", sz=sz, space=0, color="000000")
    tcPr.append(tcb)


for ti, t in enumerate(d.tables):
    first = t.rows[0].cells[0].text.strip()
    ncol = len(t.columns)
    if ncol == 2 and first == "":      # the algorithm box keeps its own layout
        continue
    set_borders(t)
    small = first == "Study"
    fs = 7.0 if small else 8.5
    body_rows = t.rows[1:]
    # numeric columns
    numeric = []
    for j in range(ncol):
        vals = [r.cells[j].text.strip() for r in body_rows if j < len(r.cells) and r.cells[j].text.strip()]
        numeric.append(j > 0 and len(vals) > 0 and sum(bool(NUM.match(v)) for v in vals) / len(vals) >= 0.6 and not small)
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        if ri == 0 and trPr.find(qn("w:tblHeader")) is None:
            sub(trPr, "w:tblHeader")
        for j, c in enumerate(row.cells):
            for p in c.paragraphs:
                p.style = _S["Compact"]
                pf = p.paragraph_format
                pf.space_before = Pt(0); pf.space_after = Pt(0); pf.line_spacing = 1.0
                p.alignment = AL.CENTER if (numeric[j] or (ri == 0 and j > 0 and not small)) else AL.LEFT
                for r in p.runs:
                    r.font.size = Pt(fs)
                    if ri == 0:
                        r.bold = True
                if STAR in p.text:
                    split_star(p)
            if numeric[j]:
                tcPr = c._tc.get_or_add_tcPr()
                if tcPr.find(qn("w:noWrap")) is None:
                    tcPr.append(E("w:noWrap"))
            if ri == 0:
                cell_border_bottom(c, 5)
            c.vertical_alignment = docx.enum.table.WD_ALIGN_VERTICAL.CENTER if ri == 0 else docx.enum.table.WD_ALIGN_VERTICAL.TOP

from fontTools.ttLib import TTFont as _TT
_rf = _TT("/tmp/lmf/ttf/lmroman10-regular.ttf"); _bf = _TT("/tmp/lmf/ttf/lmroman10-bold.ttf")
def _meas(txt, fs, bold=False):
    f = _bf if bold else _rf
    cm = f.getBestCmap(); hm = f["hmtx"]; upm = f["head"].unitsPerEm
    return sum(hm[cm[ord(c)]][0] if ord(c) in cm else 500 for c in txt) / upm * fs


def fit_table(t, numeric, small):
    ncol = len(t.columns)
    AVAIL = 468.0
    PAD = 2 * 3.5 + 1.5
    rows = [[c.text.strip() for c in r.cells] for r in t.rows]
    chosen = None
    for fs in ([7.0] if small else [8.5, 8.0, 7.5, 7.0]):
        need, pref, mn = [], [], []
        for j in range(ncol):
            col = [r[j] for r in rows[1:]]
            hd = rows[0][j]
            words = [w for v in col + [hd] for w in re.split(r"\s+", v) if w]
            lw = max([_meas(w, fs, bold=(v == hd)) for v in col + [hd] for w in re.split(r"\s+", v) if w] + [10])
            full = max([_meas(v.replace("\n", " "), fs) for v in col] + [_meas(hd, fs, True) if not numeric[j] else 0])
            if numeric[j]:
                w = max(full, lw) + PAD
                need.append(w); pref.append(w); mn.append(w)
            else:
                need.append(lw + PAD); pref.append(full + PAD); mn.append(lw + PAD)
        chosen = (fs, mn, pref)
        if sum(mn) <= AVAIL:
            break
    fs, mn, pref = chosen
    widths = list(mn)
    free = AVAIL - sum(mn)
    if free > 0:
        flex = [j for j in range(ncol) if not numeric[j]]
        want = [max(pref[j] - mn[j], 0) for j in flex]
        tot = sum(want)
        if tot > 0:
            give = min(free, tot)
            for j, w in zip(flex, want):
                widths[j] += give * w / tot
            free -= give
        if free > 0:                          # everything fits on one line: spread the rest evenly
            for j in range(ncol):
                widths[j] += free / ncol
    else:
        scale = AVAIL / sum(widths); widths = [w * scale for w in widths]
    tw = [int(w * 20) for w in widths]
    tp = t._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        for el in tp.findall(qn(tag)): tp.remove(el)
    tw_el = E("w:tblW"); tw_el.set(qn("w:w"), str(sum(tw))); tw_el.set(qn("w:type"), "dxa"); tp.append(tw_el)
    lay = E("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tp.append(lay)
    grid = t._tbl.tblGrid
    for gc in list(grid): grid.remove(gc)
    for w in tw:
        gc = E("w:gridCol"); gc.set(qn("w:w"), str(w)); grid.append(gc)
    for row in t.rows:
        for j, c in enumerate(row.cells):
            tcPr = c._tc.get_or_add_tcPr()
            for el in tcPr.findall(qn("w:tcW")): tcPr.remove(el)
            e = E("w:tcW"); e.set(qn("w:w"), str(tw[j])); e.set(qn("w:type"), "dxa"); tcPr.insert(0, e)
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(fs)
    return fs


for ti, t in enumerate(d.tables):
    first = t.rows[0].cells[0].text.strip()
    if len(t.columns) == 2 and first == "":
        continue
    small = first == "Study"
    ncol = len(t.columns)
    body_rows = t.rows[1:]
    numeric = []
    for j in range(ncol):
        vals = [r.cells[j].text.strip() for r in body_rows if r.cells[j].text.strip()]
        numeric.append(j > 0 and len(vals) > 0 and sum(bool(NUM.match(v)) for v in vals) / len(vals) >= 0.6 and not small)
    fit_table(t, numeric, small)

# Table 2 (recordings): the same thousands separator in the whole column
for t in d.tables:
    if t.rows[0].cells[0].text.strip() == "City" and "Motor vehicles" in "".join(c.text for c in t.rows[0].cells):
        j = [c.text.strip() for c in t.rows[0].cells].index("Motor vehicles")
        for row in t.rows[1:]:
            c = row.cells[j]
            for p in c.paragraphs:
                for r in p.runs:
                    m = re.match(r"^\d{4}$", r.text.strip())
                    if m:
                        r.text = r.text.strip()[:-3] + " " + r.text.strip()[-3:]

# ---------- tables never split across pages: rows cannot break, all rows keep with next, caption keeps with table ----------
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
for t in d.tables:
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        if trPr.find(qn('w:cantSplit')) is None: trPr.append(OxmlElement('w:cantSplit'))
        if ri < len(t.rows) - 1:
            for c in row.cells:
                for p in c.paragraphs: p.paragraph_format.keep_with_next = True
    prev = t._tbl.getprevious()
    if prev is not None and prev.tag == qn('w:p'):
        docx.text.paragraph.Paragraph(prev, t._parent).paragraph_format.keep_with_next = True

# ---------- footer page number in the same font ----------
for sec in d.sections:
    for para in sec.footer.paragraphs:
        for r in para.runs:
            r.font.name = FONT
d.core_properties.comments = "Manuscript"
d.save(dst)

# ---------- embed the font so Word shows Latin Modern Roman on any computer ----------
FD = "/tmp/lmf/ttf/lmroman10-%s.ttf"
faces = {"embedRegular": "regular", "embedBold": "bold", "embedItalic": "italic", "embedBoldItalic": "bolditalic"}
zin = zipfile.ZipFile(dst)
names = zin.namelist()
ft = etree.fromstring(zin.read("word/fontTable.xml"))
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
for f in list(ft.findall(f"{{{W}}}font")):
    if f.get(f"{{{W}}}name") == FONT:
        ft.remove(f)
fe = etree.SubElement(ft, f"{{{W}}}font"); fe.set(f"{{{W}}}name", FONT)
etree.SubElement(fe, f"{{{W}}}altName").set(f"{{{W}}}val", "Times New Roman")
etree.SubElement(fe, f"{{{W}}}charset").set(f"{{{W}}}val", "00")
etree.SubElement(fe, f"{{{W}}}family").set(f"{{{W}}}val", "roman")
etree.SubElement(fe, f"{{{W}}}pitch").set(f"{{{W}}}val", "variable")
rels = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">']
fonts_out = {}
for i, (tag, fn) in enumerate(faces.items(), 1):
    guid = "{" + str(uuid.uuid4()).upper() + "}"
    key = bytes.fromhex(guid.strip("{}").replace("-", ""))[::-1]
    data = bytearray(open(FD % fn, "rb").read())
    for k in range(32):
        data[k] ^= key[k % 16]
    fonts_out[f"word/fonts/font{i}.odttf"] = bytes(data)
    el = etree.SubElement(fe, f"{{{W}}}{tag}")
    el.set(f"{{{R}}}id", f"rIdLM{i}"); el.set(f"{{{W}}}fontKey", guid)
    rels.append(f'<Relationship Id="rIdLM{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/font" Target="fonts/font{i}.odttf"/>')
rels.append("</Relationships>")
ct = zin.read("[Content_Types].xml").decode()
if "odttf" not in ct:
    ct = ct.replace("<Default ", '<Default Extension="odttf" ContentType="application/vnd.openxmlformats-officedocument.obfuscatedFont"/><Default ', 1)
settings = zin.read("word/settings.xml").decode()
if "embedTrueTypeFonts" not in settings:
    if "<w:zoom" in settings:
        settings = re.sub(r"(<w:zoom[^>]*/>)", r"\1<w:embedTrueTypeFonts/>", settings, count=1)
    else:
        settings = re.sub(r"(<w:settings[^>]*>)", r"\1<w:embedTrueTypeFonts/>", settings, count=1)
tmp = dst + ".tmp"
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for it in zin.infolist():
        n = it.filename
        if n.endswith("/") or n == "word/_rels/fontTable.xml.rels":
            continue
        data = zin.read(n)
        if n == "word/fontTable.xml": data = etree.tostring(ft, xml_declaration=True, encoding="UTF-8", standalone=True)
        elif n == "[Content_Types].xml": data = ct.encode("utf8")
        elif n == "word/settings.xml": data = settings.encode("utf8")
        zout.writestr(it, data)
    zout.writestr("word/_rels/fontTable.xml.rels", "".join(rels))
    for n, b in fonts_out.items():
        zout.writestr(n, b)
import os
os.replace(tmp, dst)
print("written", dst)
