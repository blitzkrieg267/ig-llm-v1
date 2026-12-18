"""Best-effort splitting of question papers and mark schemes into top-level questions.

Relies on sequential numbering (1, 2, 3, ...) to avoid false starts. It is a
heuristic: always check the `needs_review` flag it produces.
"""
import re

NOISE = [
    r"^\s*©\s*UCLES",
    r"^\s*\[?Turn over\]?\s*$",
    r"^\s*\d{4}/\d{2}/[A-Z]/[A-Z]/\d{2}",
    r"BLANK PAGE",
    r"Permission to reproduce items",
    r"DO NOT WRITE IN THIS MARGIN",
    r"^\s*Cambridge Assessment International Education",
    r"^\s*Published\s*$",
]
NOISE_RE = re.compile("|".join(NOISE), re.I)
MARK_RE = re.compile(r"\[(\d{1,2})\]")


def clean_lines(text: str) -> list[str]:
    lines = [l.rstrip() for l in text.splitlines()]
    return [l for l in lines if l.strip() and not NOISE_RE.search(l)]


def _split_sequential(lines: list[str], is_start) -> dict[int, str]:
    starts, nxt = [], 1
    for i, line in enumerate(lines):
        if is_start(line, nxt):
            starts.append((nxt, i))
            nxt += 1
    blocks = {}
    for idx, (n, i) in enumerate(starts):
        end = starts[idx + 1][1] if idx + 1 < len(starts) else len(lines)
        blocks[n] = "\n".join(lines[i:end]).strip()
    return blocks


def split_question_paper(text: str) -> dict[int, dict]:
    """Question starts at a line `N` or `N text...` where N is the next expected number."""
    pat = re.compile(r"^\s*(\d{1,2})(?:\s+\S.*)?$")

    def is_start(line, nxt):
        m = pat.match(line)
        return bool(m) and int(m.group(1)) == nxt

    blocks = _split_sequential(clean_lines(text), is_start)
    return {n: {"text": b, "marks": sum(int(x) for x in MARK_RE.findall(b))} for n, b in blocks.items()}


def split_mark_scheme(text: str) -> dict[int, str]:
    """Mark scheme rows start with a label cell: `N`, `N(a)`, `N(a)(i)` on its own line."""
    lines = clean_lines(text)
    # skip the front matter: begin at the table header if present
    for i, l in enumerate(lines):
        if l.strip().lower() == "question":
            lines = lines[i + 1:]
            break
    pat = re.compile(r"^\s*(\d{1,2})(?:\s*\([a-z]+\))*\s*$")

    def is_start(line, nxt):
        m = pat.match(line)
        return bool(m) and int(m.group(1)) == nxt

    return _split_sequential(lines, is_start)


def pair_paper(qp_text: str, ms_text: str, expected_total: int | None = None) -> list[dict]:
    qs, ms = split_question_paper(qp_text), split_mark_scheme(ms_text)
    total = sum(q["marks"] for q in qs.values())
    paper_ok = (set(qs) == set(ms)) and (expected_total is None or total == expected_total)
    records = []
    for n in sorted(qs):
        records.append(
            {
                "question_number": n,
                "question": qs[n]["text"],
                "marks": qs[n]["marks"],
                "mark_scheme": ms.get(n, ""),
                "needs_review": (not paper_ok) or n not in ms or qs[n]["marks"] == 0,
            }
        )
    return records
