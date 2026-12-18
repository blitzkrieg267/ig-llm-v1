"""Split question papers / mark schemes into top-level questions using page layout.

QP: a question starts at a line that is just the next expected number, in the left margin.
MS: a row starts at a label like `3`, `3(a)`, `3(b)(ii)` in the table's first column (left of
the "Answer" column), after the table header has been seen. Sequential numbering is enforced.
"""
import re

from igcse.pdftext import Line

NOISE_RE = re.compile(
    r"©\s*UCLES|^\[?Turn over\]?$|^\d{4}/\d{2}/[A-Z]/[A-Z]/\d{2}|BLANK PAGE|Permission to reproduce"
    r"|DO NOT WRITE IN THIS MARGIN|^\*\s*\d+\s*\*$|^Cambridge Assessment|^PUBLISHED$|^Question$|^Answer$"
    r"|^Marks$|^Partial Marks$",
    re.I,
)
MARK_RE = re.compile(r"\[(\d{1,2})\]")
QSTART_RE = re.compile(r"^(\d{1,2})(?:\s+\S.*)?$")
LABEL_RE = re.compile(r"^(\d{1,2})[A-Z]?((?:\s*\([a-z]+\))*)$")
Y_MIN = 50


def _body(lines: list[Line]) -> list[Line]:
    return [l for l in lines if l.y0 > Y_MIN and not NOISE_RE.search(l.text)]


def _group(lines: list[Line], is_start) -> dict[int, str]:
    starts, nxt = [], 1
    for i, l in enumerate(lines):
        if is_start(l, nxt):
            starts.append((nxt, i))
            nxt += 1
    out = {}
    for k, (n, i) in enumerate(starts):
        end = starts[k + 1][1] if k + 1 < len(starts) else len(lines)
        out[n] = "\n".join(l.text for l in lines[i:end]).strip()
    return out


def split_question_paper(lines: list[Line]) -> dict[int, dict]:
    def is_start(l, nxt):
        m = QSTART_RE.match(l.text)
        return l.x0 < 62 and bool(m) and int(m.group(1)) == nxt

    blocks = _group(_body(lines), is_start)
    return {n: {"text": b, "marks": sum(int(x) for x in MARK_RE.findall(b))} for n, b in blocks.items()}


def split_mark_scheme(lines: list[Line]) -> dict[int, str]:
    body = _body(lines)
    # drop front matter: keep lines from the first page that has an "Answer" column header
    body = [l for l in body if l.ans_x is not None]

    def is_start(l, nxt):
        m = LABEL_RE.match(l.text)
        return bool(m) and int(m.group(1)) == nxt and l.x0 < l.ans_x - 20

    return _group(body, is_start)


def pair_paper(qp_lines, ms_lines, expected_total: int | None = None) -> list[dict]:
    qs, ms = split_question_paper(qp_lines), split_mark_scheme(ms_lines)
    total = sum(q["marks"] for q in qs.values())
    paper_ok = (set(qs) == set(ms)) and (expected_total is None or total == expected_total)
    return [
        {
            "question_number": n,
            "question": qs[n]["text"],
            "marks": qs[n]["marks"],
            "mark_scheme": ms.get(n, ""),
            "needs_review": (not paper_ok) or n not in ms or qs[n]["marks"] == 0,
        }
        for n in sorted(qs)
    ]
