"""Make the highlighted version of the revised manuscript.

Compares every paragraph of the revised docx (body, table cells, captions,
references) with the paragraphs of the original submitted docx and applies a
real Word highlight (w:highlight w:val="yellow") to the words that were added
or changed. No font colour is used and no text markers are inserted.

Renumbering alone (citation numbers, Table/Fig./Eq./Section numbers, the
leading number of a heading or reference entry) is not counted as a change;
the change log lists the renumbering.

usage: python3 make_highlighted.py ORIGINAL.docx REVISED.docx OUT_HIGHLIGHTED.docx REPORT.csv
"""
import sys, re, csv, zipfile, shutil, copy, difflib
from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NS = {"w": W, "m": M}
q = lambda p, t: "{%s}%s" % ({"w": W, "m": M}[p], t)

KEYW = {"table", "tables", "fig.", "figs.", "figure", "eq.", "eqs.", "equation", "section", "sections", "algorithm"}


def read_xml(path):
    with zipfile.ZipFile(path) as z:
        return etree.fromstring(z.read("word/document.xml"))


def in_skip(el):
    a = el.getparent()
    while a is not None:
        if a.tag in (q("w", "drawing"), q("w", "txbxContent"), q("m", "oMath")):
            return True
        a = a.getparent()
    return False


def segments(p):
    """Ordered segments of a paragraph: ('r', run, text) or ('m', oMath, text)."""
    segs = []
    for el in p.iter(q("w", "r"), q("m", "oMath")):
        if el.tag == q("m", "oMath"):
            if in_skip(el):  # nested oMath
                continue
            txt = "".join(t.text or "" for t in el.iter(q("m", "t")))
            txt = re.sub(r"[\s\u200b]+", "", txt).replace("\u2212", "-").replace("\u2032", "'")
            segs.append(("m", el, " ⟨" + txt + "⟩ "))
        else:
            if in_skip(el):
                continue
            txt = ""
            for c in el:
                if c.tag == q("w", "t"):
                    txt += c.text or ""
                elif c.tag == q("w", "tab"):
                    txt += "\t"
                elif c.tag in (q("w", "br"), q("w", "cr")):
                    txt += " "
            segs.append(("r", el, txt))
    return segs


def tokens(S):
    # citation brackets such as [6], [3, 5], [19–21]: their numbers are renumbering only
    N = list(S)
    for m in re.finditer(r"\[[\d,\s\u2013\-]+\]", S):
        for k in range(m.start(), m.end()):
            if S[k].isdigit():
                N[k] = "0"
    N = "".join(N)
    toks = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", S)]
    out = []
    for i, (t, a, b) in enumerate(toks):
        n = re.sub(r"0+", "#", N[a:b]) if N[a:b] != t else t
        if t.endswith("\u27e9"):  # equation number inside the math text
            n = re.sub(r"([.,;:])\d+\u27e9$", "\\1#\u27e9", n)
        if re.fullmatch(r"\(?[AB]?\d+[a-z]?(\.\d+)?[.,;:)]*", t) and any(
                toks[k][0].lower().lstrip("(") in KEYW for k in range(max(0, i - 4), i)):
            n = re.sub(r"\d+", "#", t)  # renumbered Table/Fig./Eq./Section references
        prev = toks[i - 1][0].lower() if i > 0 else ""
        if n != t:
            pass  # citation numbers
        elif i == 0 and re.fullmatch(r"\d+(\.\d+)*\.?", t):
            n = "#"  # heading or reference-list number
        elif prev in KEYW and re.search(r"\d", t):
            n = re.sub(r"\d+", "#", t)
        elif prev in ("and", "to", "–") and re.fullmatch(r"[A-B]?\d+[a-z]?[.,;:)]*", t) and i > 1 and toks[i - 2][0].lower().rstrip(",") in KEYW | {"#"}:
            n = re.sub(r"\d+", "#", t)
        out.append((n, a, b))
    return out


def para_info(p):
    segs = segments(p)
    S = "".join(s[2] for s in segs)
    return segs, S, tokens(S)


def body_paras(root):
    body = root.find(q("w", "body"))
    return [p for p in body.iter(q("w", "p")) if not in_skip(p)]


def ensure_rpr(r):
    rpr = r.find(q("w", "rPr"))
    if rpr is None:
        rpr = etree.Element(q("w", "rPr"))
        r.insert(0, rpr)
    return rpr


def add_hl_run(r):
    rpr = ensure_rpr(r)
    if rpr.find(q("w", "highlight")) is None:
        h = etree.SubElement(rpr, q("w", "highlight"))
        h.set(q("w", "val"), "yellow")


def add_hl_math(om):
    for mr in om.iter(q("m", "r")):
        wr = mr.find(q("w", "rPr"))
        if wr is None:
            wr = etree.Element(q("w", "rPr"))
            mrpr = mr.find(q("m", "rPr"))
            mr.insert(1 if mrpr is not None else 0, wr)
        if wr.find(q("w", "highlight")) is None:
            h = etree.SubElement(wr, q("w", "highlight"))
            h.set(q("w", "val"), "yellow")


def apply_spans(segs, spans):
    """Highlight char spans [(a,b)] over the paragraph's segments, splitting runs."""
    pos = 0
    n_hl = 0
    for kind, el, txt in segs:
        a0, b0 = pos, pos + len(txt)
        pos = b0
        if not txt:
            continue
        cuts = sorted({a0, b0} | {x for s in spans for x in s if a0 < x < b0})
        pieces = []
        for u, v in zip(cuts[:-1], cuts[1:]):
            hl = any(s[0] <= u and v <= s[1] for s in spans) and txt[u - a0:v - a0].strip() != ""
            pieces.append((u - a0, v - a0, hl))
        if not any(h for *_, h in pieces):
            continue
        if kind == "m":
            add_hl_math(el); n_hl += 1
            continue
        kids = [c for c in el if c.tag != q("w", "rPr")]
        simple = len(kids) == 1 and kids[0].tag == q("w", "t")
        if not simple or len(pieces) == 1:
            if any(h for *_, h in pieces):
                add_hl_run(el); n_hl += 1
            continue
        parent = el.getparent(); idx = parent.index(el)
        new = []
        for u, v, hl in pieces:
            r2 = copy.deepcopy(el)
            t = r2.find(q("w", "t"))
            t.text = txt[u:v]
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            if hl:
                add_hl_run(r2); n_hl += 1
            new.append(r2)
        parent.remove(el)
        for k, r2 in enumerate(new):
            parent.insert(idx + k, r2)
    return n_hl


def main(orig, rev, out, report):
    ro, rr = read_xml(orig), read_xml(rev)
    O = [para_info(p) for p in body_paras(ro)]
    Otok = [[t[0] for t in o[2]] for o in O]
    Ojoin = {" ".join(t): i for i, t in enumerate(Otok) if t}
    Oset = [set(t) for t in Otok]
    used = set()
    rows = []
    P = body_paras(rr)
    stats = {"unchanged": 0, "changed": 0, "new": 0, "empty": 0}
    for pi, p in enumerate(P):
        segs, S, toks = para_info(p)
        nt = [t[0] for t in toks]
        if not nt:
            stats["empty"] += 1
            continue
        key = " ".join(nt)
        if key in Ojoin:
            stats["unchanged"] += 1; used.add(Ojoin[key])
            continue
        # best partial match: share of the revised tokens found, in order, in one original
        # paragraph (handles paragraphs that were split, extended or shortened)
        best, bc, br = None, -1.0, 0.0
        sm = difflib.SequenceMatcher(autojunk=False)
        sm.set_seq2(nt)
        snt = set(nt)
        for oi, ot in enumerate(Otok):
            if not ot or len(snt & Oset[oi]) < 0.3 * len(snt):
                continue
            sm.set_seq1(ot)
            cov = sum(b.size for b in sm.get_matching_blocks()) / len(nt)
            r = sm.ratio()
            if not (r >= 0.5 or (cov >= 0.6 and len(nt) >= 8)):
                continue
            if (cov, r) > (bc, br):
                best, bc, br = oi, cov, r
        ok = best is not None
        if not ok:
            spans = [(0, len(S))]
            apply_spans(segs, spans)
            stats["new"] += 1
            rows.append(["new", pi, "", "", S.strip()[:300]])
            continue
        used.add(best)
        sm = difflib.SequenceMatcher(None, Otok[best], nt, autojunk=False)
        spans = []
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op in ("insert", "replace"):
                spans.append((toks[j1][1], toks[j2 - 1][2]))
            if op in ("delete", "replace"):
                otxt = O[best][1][O[best][2][i1][1]:O[best][2][i2 - 1][2]]
                ntxt = S[toks[j1][1]:toks[j2 - 1][2]] if op == "replace" else ""
                rows.append([op, pi, best, otxt.strip()[:300], ntxt.strip()[:300]])
        apply_spans(segs, spans)
        stats["changed"] += 1
    # original paragraphs with no counterpart
    for oi, o in enumerate(O):
        if Otok[oi] and oi not in used:
            rows.append(["removed_or_rewritten", "", oi, o[1].strip()[:300], ""])
    # write output docx
    shutil.copy(rev, out)
    xml = etree.tostring(rr, xml_declaration=True, encoding="UTF-8", standalone=True)
    tmp = out + ".tmp"
    with zipfile.ZipFile(rev) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
        for it in zi.infolist():
            data = xml if it.filename == "word/document.xml" else zi.read(it.filename)
            zo.writestr(it, data)
    shutil.move(tmp, out)
    with open(report, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["op", "revised_para", "original_para", "original_text", "revised_text"]); w.writerows(rows)
    print(stats, "removed_or_rewritten:", sum(1 for r in rows if r[0] == "removed_or_rewritten"))


if __name__ == "__main__":
    main(*sys.argv[1:5])
