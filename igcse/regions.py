"""Page regions (page, y_top, y_bottom) covering each top-level question, for rendering to images."""
import re

import pymupdf

from igcse.pdftext import Line
from igcse.split import LABEL_RE, QSTART_RE, _body

TOP = 50          # skip running header
BOTTOM_PAD = 45   # skip footer


def _starts(lines: list[Line], kind: str) -> list[tuple[int, Line]]:
    body = _body(lines)
    if kind == "ms":
        body = sorted((l for l in body if l.ans_x is not None), key=lambda l: (l.page, l.y0))
    starts, nxt = [], 1
    for l in body:
        if kind == "qp":
            m = QSTART_RE.match(l.text)
            hit = l.x0 < 62 and bool(m) and int(m.group(1)) == nxt
        else:
            m = LABEL_RE.match(l.text)
            hit = bool(m) and int(m.group(1)) == nxt and l.x0 < l.ans_x - 20
        if hit:
            starts.append((nxt, l))
            nxt += 1
    return starts


def question_regions(lines: list[Line], kind: str, page_heights: dict[int, float], last_page: int):
    """-> {question_number: [(page, y_top, y_bottom), ...]} in reading order."""
    starts = _starts(lines, kind)
    # the back-page copyright notice must not become part of the last question
    cut = next(((l.page, l.y0) for l in sorted(lines, key=lambda l: (l.page, l.y0))
                if re.search(r"Permission to reproduce items|Cambridge Assessment International Education is part of", l.text)), None)
    if cut:
        last_page = min(last_page, cut[0])
    out = {}
    for k, (n, s) in enumerate(starts):
        end_page, end_y = (starts[k + 1][1].page, starts[k + 1][1].y0 - 2) if k + 1 < len(starts) else (None, None)
        last = end_page if end_page is not None else last_page
        segs = []
        for pg in range(s.page, last + 1):
            top = s.y0 - 4 if pg == s.page else TOP
            bottom = end_y if (pg == end_page) else page_heights[pg] - BOTTOM_PAD
            if cut and end_page is None and pg == cut[0]:
                bottom = min(bottom, cut[1] - 2)
            if bottom - top > 8:
                segs.append((pg, max(top, TOP), bottom))
        out[n] = segs
    return out


def render(pdf_path, segs, dpi: int = 150) -> list[bytes]:
    imgs = []
    with pymupdf.open(pdf_path) as doc:
        for pg, y0, y1 in segs:
            r = doc[pg].rect
            pix = doc[pg].get_pixmap(clip=pymupdf.Rect(0, y0, r.width, y1), dpi=dpi)
            imgs.append(pix.tobytes("png"))
    return imgs


def page_info(pdf_path):
    with pymupdf.open(pdf_path) as doc:
        return {i: p.rect.height for i, p in enumerate(doc)}, len(doc) - 1
