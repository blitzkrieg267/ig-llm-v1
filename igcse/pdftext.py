"""PDF -> positioned text lines (PyMuPDF). Position is what makes question splitting reliable."""
from dataclasses import dataclass

import pymupdf


@dataclass
class Line:
    page: int
    x0: float
    y0: float
    text: str
    ans_x: float | None = None  # x of the "Answer" column header on this page (mark schemes)


def extract_lines(path) -> list[Line]:
    out: list[Line] = []
    ans_x = None
    with pymupdf.open(path) as doc:
        for pno, page in enumerate(doc):
            blocks = page.get_text("dict")["blocks"]
            page_lines = []
            for b in blocks:
                for l in b.get("lines", []):
                    t = "".join(s["text"] for s in l["spans"]).strip()
                    if t:
                        page_lines.append(Line(pno, l["bbox"][0], l["bbox"][1], t))
            for ln in page_lines:
                if ln.text == "Answer":
                    ans_x = ln.x0
            for ln in page_lines:
                ln.ans_x = ans_x
            out.extend(page_lines)
    return out
