"""Compare two independent readings of the same question (geometry cleaner vs vision model)."""
import re
from difflib import SequenceMatcher


def normalize(s: str) -> str:
    """Collapse LaTeX / unicode / spacing differences so equal maths compares equal."""
    s = s.replace("\\left", "").replace("\\right", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    for _ in range(4):                                   # \frac{a}{b} -> (a)/(b), innermost first
        s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\[(\d+)\]\{([^{}]*)\}", r"root\1(\2)", s)
    s = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s)
    for a, b in ((r"\times", "×"), (r"\div", "÷"), (r"\le", "≤"), (r"\ge", "≥"), (r"\neq", "≠"), (r"\pi", "π"),
                 (r"\circ", "°"), (r"\cdot", "×"), (r"\pm", "±"), (r"\cup", "∪"), (r"\cap", "∩"), (r"\degree", "°")):
        s = s.replace(a, b)
    s = "\n".join(l for l in s.split("\n") if not re.search(r"©\s*UCLES|^\s*\d{4}/\d{2}/[A-Z]/[A-Z]/\d{2}\s*$|^\s*\[?Turn over\]?\s*$", l))
    s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|operatorname)\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\$", "").replace("\\ ", " ").replace("\\,", "").replace("\\;", "").replace("\\!", "").replace("\\quad", "").replace("\\ldots", "").replace("\\dots", "").replace("…", "")
    s = re.sub(r"\\begin\{[pb]matrix\}|\\end\{[pb]matrix\}", "", s).replace("\\\\", ";")
    s = re.sub(r"\^\{([^{}]*)\}", r"^\1", s)
    s = re.sub(r"_\{([^{}]*)\}", r"_\1", s)
    s = s.replace("−", "-").replace("–", "-").replace("’", "'")
    s = re.sub(r"\[Diagram:[^\]]*\]", "", s)
    s = re.sub(r"[\s$\\{}]|\.{3,}|\|", "", s)           # spaces, math delimiters, braces, table pipes
    return s.lower()


def similarity(a: str, b: str) -> float:
    na, nb = normalize(a), normalize(b)
    if not na and not nb:
        return 1.0
    return SequenceMatcher(None, na, nb, autojunk=False).ratio()


def signature(s: str) -> str:
    """Digits and operators only (letters/words removed): catches lost or changed maths even if the words match."""
    return re.sub(r"[A-Za-z]", "", normalize(s))


def loose_signature(s: str):
    """Order-free multiset of digits and operators: tolerant of layout (e.g. 'x =' placement, answer dots, ^ markup)
    but still catches a lost/changed digit or symbol (e.g. a missed ÷, ≠, ≤)."""
    from collections import Counter
    return Counter(c for c in normalize(s) if c.isdigit() or c in "+-×÷≤≥≠∪∩π±<>%√")


def marks_in(s: str) -> int:
    """Sum of mark brackets like [2]; ignores root indices such as \\sqrt[3]{...}."""
    return sum(int(x) for x in re.findall(r"(?<!sqrt)\[(\d{1,2})\]", s))


def verdict(geom_text: str, vlm_text: str, expected_marks: int, geom_flagged: bool, agree_at: float = 0.985) -> dict:
    """verified: readers agree and marks add up |  vlm_only: geometry was flagged, VLM marks ok | review: disagree/mismatch."""
    sim = similarity(geom_text, vlm_text)
    marks_ok = marks_in(vlm_text) == expected_marks
    same_sig = signature(geom_text) == signature(vlm_text)
    if marks_ok and sim >= agree_at and same_sig and not geom_flagged:
        status = "verified"
    elif marks_ok and geom_flagged:
        status = "vlm_only"
    else:
        status = "review"
    return {"similarity": round(sim, 3), "same_math_signature": same_sig, "vlm_marks_ok": marks_ok, "status": status}
