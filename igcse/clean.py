"""Rebuild readable maths (Markdown + LaTeX) for a page region from PDF glyph geometry. No AI.

Repairs
- barcode / margin decoration (AllAndNone2 @ 5pt) and rotated margin text: dropped
- math-font codes -> real symbols (Symbol, MMBinary, MMRelation, MMExtra, MMGreek; verified against page images)
- stacked fractions (text above/below a thin bar)      -> $\\frac{a}{b}$ ; mixed numbers $9\\frac{5}{6}$
- square roots (drawn as two stroke lines)             -> $\\sqrt{...}$
- superscripts / subscripts                            -> $x^{2}$ / $x_{1}$
- tall brackets (vectors / grouping)                   -> \\begin{pmatrix}..\\end{pmatrix} or plain ( )
- arrow glyphs over letters                            -> $\\overrightarrow{AB}$
- currency "$" is escaped as \\$ so it cannot clash with LaTeX delimiters

Anything it cannot interpret stays visible and is counted in `warnings`.
"""
import re
from dataclasses import dataclass, field

import pymupdf

PH_DOLLAR = "\uE000"   # placeholder for a literal currency $ until the very end

SYMBOL = {
    0xF0B4: "×", 0xF0B1: "±", 0xF0B8: "÷", 0xF070: "π", 0xF05B: "[", 0xF05D: "]", 0xF0A3: "≤",
    0xF0B3: "≥", 0xF0B9: "≠", 0xF0BB: "≈", 0xF0AE: "→", 0xF0A5: "∞", 0xF0B0: "°", 0xF0D7: "×",
    0xF02D: "−", 0xF02B: "+", 0xF03D: "=", 0xF071: "θ", 0xF061: "α", 0xF062: "β", 0xF06C: "λ",
    0xF028: "(", 0xF029: ")", 0xF0A2: "′", 0xF0B2: "″", 0xF053: "Σ", 0x2A7D: "≤", 0x2A7E: "≥",
    0x2006: " ", 0x200A: " ", 0x2003: " ", 0xBA: "°", 0x2011: "-",
}
# verified by eye against rendered pages
FONT_MAP = {
    "MMBinary": {"#": "×", "'": "÷", ",": "∪", "+": "∩"},
    "MMRelation": {"G": "≤", "H": "≥"},
    "MMExtra": {"1": "<", "2": ">"},
    "MMGreek": {"r": "π"},
    "MMNegate": {"!": "≠"},
}
# 2025 papers use one generic text font for everything; symbol glyphs there are lone single-character spans
GENERIC_SOLO = {"'": "÷", "!": "≠", "G": "≤", "H": "≥"}
BR_L = {0xF0E6: "(", 0xF0E7: "(", 0xF0E8: "(", 0xF0E9: "[", 0xF0EA: "[", 0xF0EB: "["}
BR_R = {0xF0F6: ")", 0xF0F7: ")", 0xF0F8: ")", 0xF0F9: "]", 0xF0FA: "]", 0xF0FB: "]"}
TALL_L, TALL_R = set("ef`b"), set("opjl")      # MMVariableA tall-delimiter glyphs (round brackets)
ARROW = {0xF075, 0xF072}
SCRIPT_MAX = 9.0           # pt; body text is ~11.5
BAR_MAX_W, BAR_MIN_W = 120, 4
LATEX_OPS = {"×": r"\times", "÷": r"\div", "−": "-", "≤": r"\le", "≥": r"\ge", "≠": r"\neq", "π": r"\pi",
             "°": r"^\circ", "∪": r"\cup", "∩": r"\cap", "θ": r"\theta", "±": r"\pm", "∞": r"\infty", "≈": r"\approx"}


@dataclass
class Ch:
    c: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    font: str
    kind: str = "t"        # t text | bl/br bracket | ar arrow | frac/mat/vec/rad composite
    sup: int = 0           # +1 superscript, -1 subscript
    solo: bool = False

    @property
    def cx(self): return (self.x0 + self.x1) / 2
    @property
    def cy(self): return (self.y0 + self.y1) / 2


@dataclass
class Result:
    text: str
    warnings: list = field(default_factory=list)
    diagram_score: int = 0


def _chars(page, y0, y1):
    out = []
    for b in page.get_text("rawdict")["blocks"]:
        for l in b.get("lines", []):
            if abs(l["dir"][1]) > 0.2:
                continue                                       # rotated margin text
            for s in l["spans"]:
                font = s["font"]
                if font.startswith("AllAndNone2") or s["size"] < 6:
                    continue                                   # barcodes / margin decoration
                fmap = next((m for k, m in FONT_MAP.items() if font.startswith(k)), None)
                for ch in s["chars"]:
                    x0, cy0, x1, cy1 = ch["bbox"]
                    if not (y0 <= (cy0 + cy1) / 2 <= y1):
                        continue
                    if 280 <= (x0 + x1) / 2 <= 310 and ((cy0 + cy1) / 2 < 50 or (cy0 + cy1) / 2 > 785):
                        continue                                   # centred page number
                    o, c, kind = ord(ch["c"]), ch["c"], "t"
                    tall = cy1 - cy0 > 1.9 * s["size"]
                    if fmap and c in fmap: c = fmap[c]
                    elif font.startswith("AllAndNone") and c in GENERIC_SOLO and (len(s["chars"]) == 1 or c in "'!"): c = GENERIC_SOLO[c]
                    elif o in BR_L: kind, c = "bl", BR_L[o]
                    elif o in BR_R: kind, c = "br", BR_R[o]
                    elif font.startswith("MMVariableA") and c in TALL_L and tall: kind, c = "bl", "("
                    elif font.startswith("MMVariableA") and c in TALL_R and tall: kind, c = "br", ")"
                    elif o in ARROW and ("MTExtra" in font or font.startswith("Calibri")): kind = "ar"
                    elif o in SYMBOL: c = SYMBOL[o]
                    elif o == 0xAD or o == 0x2212: c = "−"
                    elif o == 0x2009 or o == 0xA0: c = " "
                    elif c == "#" and s["size"] < 10.5: c = "×"      # operator glyph in generic subset fonts
                    elif c == "$": c = PH_DOLLAR
                    elif o < 32: continue
                    it = Ch(c, x0, cy0, x1, cy1, s["size"], font, kind)
                    it.solo = len(s["chars"]) == 1
                    out.append(it)
    _pair_backtick_brackets(out)
    return out


def _pair_backtick_brackets(items):
    """2024+ papers: tall '(' is a lone backtick glyph and tall ')' a lone 'j', with normal-height boxes."""
    for b in [i for i in items if i.c == "`" and i.solo and i.kind == "t"]:
        mates = [i for i in items if i.c == "j" and i.solo and i.kind == "t" and i.x0 > b.x1 and abs(i.cy - b.cy) < 20]
        if not mates:
            continue
        m = min(mates, key=lambda i: i.x0)
        for br, ch, kind in ((b, "(", "bl"), (m, ")", "br")):
            br.c, br.kind = ch, kind
            br.y0, br.y1 = br.cy - 18, br.cy + 18


def _row_text(items):
    items = sorted(items, key=lambda i: i.x0)
    s, prev, run, run_kind = "", None, "", 0

    def flush():
        nonlocal s, run, run_kind
        if run.strip():
            s = s.rstrip(" ") + ("^{" if run_kind > 0 else "_{") + run.strip() + "}"
        elif run:
            s += " "
        run, run_kind = "", 0

    for it in items:
        if prev is not None:
            gap = it.x0 - prev.x1
            thr = 0.6 if (prev.c[-1:] in "0123456789." and it.c[:1] in "0123456789.") else 0.22
            if gap > thr * max(it.size, 8) and not it.c.isspace() and not prev.c.isspace() and not run and it.sup == 0:
                flush(); s += " "
        if it.sup != run_kind:
            flush()
        if it.sup:
            run += it.c; run_kind = it.sup
        else:
            s += it.c
        prev = it
    flush()
    return re.sub(r"[ ]{2,}", " ", s)


def _lines(items):
    body = sorted([i for i in items if i.size >= SCRIPT_MAX or i.kind != "t"], key=lambda i: i.cy)
    lines = []
    for it in body:
        for ln in lines:
            if abs(ln["cy"] - it.cy) <= 3.5:
                ln["items"].append(it); ln["cy"] = sum(i.cy for i in ln["items"]) / len(ln["items"]); break
        else:
            lines.append({"cy": it.cy, "items": [it]})
    for it in (i for i in items if i.size < SCRIPT_MAX and i.kind == "t"):
        best = min(lines, key=lambda ln: abs(ln["cy"] - it.cy), default=None)
        if best is None or abs(best["cy"] - it.cy) > 9:
            lines.append({"cy": it.cy, "items": [it]}); continue
        it.sup = 1 if it.cy < best["cy"] - 1.5 else -1 if it.cy > best["cy"] + 1.5 else 0
        best["items"].append(it)
    lines.sort(key=lambda ln: ln["cy"])
    return lines


def _root_index(s):
    return re.sub(r"\^\{(\d{1,2})\}\s*\\sqrt\{", r"\\sqrt[\1]{", s)


def _inline(items, keep_math=False):
    """Compose items (with scripts) into one string, lines joined by spaces; `$` removed unless keep_math."""
    t = " ".join(_row_text(ln["items"]) for ln in _lines(items)).strip()
    return _root_index(t if keep_math else t.replace("$", ""))


def _bars(drawings, y0, y1):
    verticals = [d["rect"] for d in drawings if d["rect"].width <= 1.6 and d["rect"].height >= 6]

    def table_border(r):
        return any(v.y0 - 2 <= r.y0 <= v.y1 + 2 and (abs(v.x1 - r.x0) < 2.5 or abs(v.x0 - r.x1) < 2.5 or abs(v.x0 - r.x0) < 2.5) for v in verticals)

    return [d["rect"] for d in drawings if BAR_MIN_W <= d["rect"].width <= BAR_MAX_W and d["rect"].height <= 1.6
            and y0 <= d["rect"].y0 <= y1 and not table_border(d["rect"])]


def _fractions(items, bars):
    for r in sorted(bars, key=lambda r: (r.y0, r.x0)):
        pool = [i for i in items if i.kind in ("t", "rad")]
        num = [i for i in pool if r.y0 - 17 <= i.cy < r.y0 - 0.5 and r.x0 - 3 <= i.cx <= r.x1 + 3]
        den = [i for i in pool if r.y0 + 0.5 < i.cy <= r.y0 + 17 and r.x0 - 3 <= i.cx <= r.x1 + 3]
        if not (num and den):
            continue                                              # underline / table rule, not a fraction
        if re.search(r"[A-Za-z]{4,}", "".join(i.c for i in num + den if i.kind == "t")):
            continue                                              # table header over a rule
        used = set(map(id, num + den))
        items[:] = [i for i in items if id(i) not in used]
        if max(i.size for i in num + den) < SCRIPT_MAX and any(      # fraction used as an exponent, e.g. (243y^10)^{3/5}
                0 <= r.x0 - i.x1 <= 6 and 2.5 < i.cy - r.y0 < 9 and i.size >= SCRIPT_MAX for i in items if i.kind in ("t", "br")):
            join = lambda cs: "".join(i.c for i in sorted(cs, key=lambda i: i.x0) if not i.c.isspace())
            items.append(Ch(f"\\frac{{{join(num)}}}{{{join(den)}}}", r.x0, r.y0 - 5, r.x1, r.y0 + 5, 8.0, ""))
            continue
        items.append(Ch(f"$\\frac{{{_inline(num)}}}{{{_inline(den)}}}$", r.x0, r.y0 - 5, r.x1, r.y0 + 5, 11.5, "", kind="frac"))


def _radicals(items, drawings, y0, y1, tall):
    """sqrt drawn as exactly two stroke lines: a V hook and a horizontal overbar at the top."""
    for d in drawings:
        its, r = d["items"], d["rect"]
        if len(its) != 2 or any(i[0] != "l" for i in its) or not (y0 - 2 <= r.y0 <= y1) or r.width < 8:
            continue
        if not (6 <= r.height <= 45) or (r.height > 24) != tall:
            continue
        bars = [(i[1], i[2]) for i in its if abs(i[1].y - i[2].y) < 0.3 and abs(i[1].y - r.y0) < 0.6]
        if not bars:
            continue
        bx0, bx1 = min(min(a.x, b.x) for a, b in bars), max(max(a.x, b.x) for a, b in bars)
        inner = [i for i in items if i.kind in ("t", "frac", "mat", "vec", "rad") and bx0 - 1 <= i.cx <= bx1 + 1 and r.y0 - 1 <= i.cy <= r.y1 + 3]
        if not inner:
            continue
        used = set(map(id, inner))
        items[:] = [i for i in items if id(i) not in used]
        cy = sum(i.cy for i in inner) / len(inner)
        items.append(Ch(f"$\\sqrt{{{_inline(inner)}}}$", bx0, cy - 6, bx1, cy + 6, 11.5, "", kind="rad"))


def _matrices(items, warnings):
    def group(cs):
        gs = []
        for c in sorted(cs, key=lambda i: (round(i.x0), i.y0)):
            for g in gs:
                if abs(g[0].x0 - c.x0) < 3 and c.y0 - max(x.y1 for x in g) < 4:
                    g.append(c); break
            else:
                gs.append([c])
        return gs
    lg, rg = group([i for i in items if i.kind == "bl"]), group([i for i in items if i.kind == "br"])
    for g in lg:
        top, bot, lx = min(c.y0 for c in g), max(c.y1 for c in g), g[0].x1
        mates = [h for h in rg if h[0].x0 > lx and min(c.y0 for c in h) < bot and max(c.y1 for c in h) > top]
        if not mates:
            warnings.append("unpaired big bracket"); continue
        h = min(mates, key=lambda h: h[0].x0)
        rx = h[0].x0
        inner = [i for i in items if i.kind in ("t", "frac", "rad", "vec") and lx - 1 <= i.cx <= rx + 1 and top - 2 <= i.cy <= bot + 2]
        rows = []
        for it in sorted(inner, key=lambda i: i.cy):
            for r in rows:
                if abs(r[0].cy - it.cy) < 5: r.append(it); break
            else:
                rows.append([it])
        used = set(map(id, inner + g + h))
        items[:] = [i for i in items if id(i) not in used]
        if len(rows) >= 2:
            env = "pmatrix" if g[0].c == "(" else "bmatrix"
            body = r" \\ ".join(_inline(r) for r in rows)
            tok = f"$\\begin{{{env}}} {body} \\end{{{env}}}$"
        else:
            tok = f"{g[0].c}{_inline([i for r in rows for i in r], keep_math=True)}{h[0].c}"
        items.append(Ch(tok, lx, top, rx, bot, 11.5, "", kind="mat"))


def _arrows(items, warnings):
    groups = []
    for a in sorted([i for i in items if i.kind == "ar"], key=lambda i: (round(i.cy / 3), i.x0)):
        for g in groups:
            if abs(g[-1].cy - a.cy) < 3 and a.x0 - g[-1].x1 < 4: g.append(a); break
        else:
            groups.append([a])
    for g in groups:
        x0, x1, y1 = min(a.x0 for a in g), max(a.x1 for a in g), max(a.y1 for a in g)
        under = [i for i in items if i.kind == "t" and x0 - 2 <= i.cx <= x1 + 2 and y1 - 2 <= i.cy <= y1 + 14]
        if not under:
            warnings.append("arrow without letters"); continue
        used = set(map(id, g + under))
        items[:] = [i for i in items if id(i) not in used]
        items.append(Ch(f"$\\overrightarrow{{{_inline(under)}}}$", x0, y1, x1, y1 + 12, 11.5, "", kind="vec"))


def _latexify(seg):
    for k, v in LATEX_OPS.items():
        seg = seg.replace(k, v + (" " if v[-1].isalpha() else ""))      # `\times r`, never `\timesr`
    return re.sub(r"[ ]{2,}", " ", seg)


def _math_pass(s):
    """Wrap scripts outside math, merge `$A$ op $B$`, convert unicode operators inside math to LaTeX."""
    s = re.sub(r"(\([^()]*\))(\^\{(?:[^{}]|\{[^{}]*\})*\})",             # (243$y^{10}$)^{\frac{3}{5}} -> one math span
               lambda m: "$" + (m.group(1) + m.group(2)).replace("$", "") + "$" if "\\frac" in m.group(2) else m.group(0), s)
    parts = s.split("$")
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(\([^()$]*\)|\[[^\[\]$]*\]|\d+(?:\.\d+)?|[A-Za-z\)\]])\^\{([^{}]*)\}", r"$\1^{\2}$", parts[i])   # (a-b)^{2}, [ ]^{25}, 10^{4}, x^{2}
        parts[i] = re.sub(r"([A-Za-z0-9\)])_\{([^{}]*)\}", r"$\1_{\2}$", parts[i])
    s = "$".join(parts)
    s = re.sub(r"(?<![\w$])([−-])\$", r"$-", s)                        # unary minus before a math token
    prev = None
    while prev != s:                                                   # $A$ - $B$  ->  $A - B$
        prev = s
        s = re.sub(r"\$([^$\n]*)\$\s*([−+×÷=\-])\s*\$([^$\n]*)\$", lambda m: f"${m.group(1)} {m.group(2)} {m.group(3)}$", s)
    s = s.replace("$$", "")
    parts = s.split("$")
    for i in range(1, len(parts), 2):
        parts[i] = _latexify(parts[i])
    return "$".join(parts)


NOISE_LINE = re.compile(r"©\s*UCLES|^\s*\d{4}/\d{2}/[A-Z]/[A-Z]/\d{2}\s*$|BLANK PAGE|Permission to reproduce|^\s*Question Answer Marks Partial Marks\s*$|^\s*\[?Turn over\]?\s*$")


def _post(s):
    s = "\n".join(l for l in s.split("\n") if not NOISE_LINE.search(l))
    s = _root_index(s)
    s = re.sub(r"(\d{1,3}) \$(\\frac\{[^{}]*\}\{[^{}]*\})\$", r"$\1\2$", s)    # mixed number 9 5/6
    s = re.sub(r"(?<![A-Za-z])–|–(?![A-Za-z])", "−", s)                     # en dash used as minus (keep speed–time)
    s = re.sub(r"(?<![\w$])-(?=\d)", "−", s)
    s = _math_pass(s)
    s = re.sub(r"(?<=\d)\. (?=\d)", ".", s)                                 # 4. 25 -> 4.25 (narrow dot glyph)
    s = re.sub(r"(?<=\d) \.(?=\d)", ".", s)
    s = re.sub(r"\.{5,}", "", s)                                            # answer dots
    s = re.sub(r"\s+([.,;:?])(?=\s|$)", r"\1", s)
    s = re.sub(r"(?m)^ +", "", s)
    s = re.sub(r"[ \t]+\n", "\n", re.sub(r"[ ]{2,}", " ", s)).strip()
    return s.replace(PH_DOLLAR, r"\$")


GARBLE = re.compile(r"[\uE001-\uF8FF\x00-\x08\x0b-\x1f]|[ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞß]|[ĀąĆĊĕĠĥĪĬ]")


def clean_region(page, y0: float, y1: float) -> Result:
    warnings: list[str] = []
    drawings = page.get_drawings()
    items = _chars(page, y0, y1)
    _arrows(items, warnings)
    _radicals(items, drawings, y0, y1, tall=False)
    _fractions(items, _bars(drawings, y0, y1))
    _radicals(items, drawings, y0, y1, tall=True)
    _matrices(items, warnings)
    text = _post("\n".join(_row_text(ln["items"]) for ln in _lines(items)))
    if GARBLE.search(text):
        warnings.append("unmapped glyphs left")
    if re.search(r"(?:^|\s)[_^]\{", text):
        warnings.append("dangling script (base missing)")
    paths = sum(1 for d in drawings if y0 <= d["rect"].y0 <= y1 and not (d["rect"].height <= 1.6 and d["rect"].width <= BAR_MAX_W))
    imgs = sum(1 for im in page.get_image_info() if y0 <= im["bbox"][1] <= y1)
    if imgs:
        warnings.append("embedded image in region (symbol or figure may be missing from text)")
    return Result(text, warnings, paths + 5 * imgs)


def clean_segments(pdf_path, segs) -> Result:
    parts, warns, score = [], [], 0
    with pymupdf.open(pdf_path) as doc:
        for pg, y0, y1 in segs:
            r = clean_region(doc[pg], y0, y1)
            parts.append(r.text); warns += r.warnings; score += r.diagram_score
    return Result("\n".join(p for p in parts if p).strip(), sorted(set(warns)), score)
