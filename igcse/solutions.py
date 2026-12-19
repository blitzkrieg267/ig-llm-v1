"""Prompts, parsing and checks for the generate-and-verify solution pipeline (no model needed here)."""
import json
import random
import re

SYSTEM = ("You are an expert IGCSE Mathematics (0580, Extended) tutor and examiner. Explain how to approach the question, "
          "show the derivation step by step, say where marks are earned, and finish with the final answer.")

GEN_PROMPT = """You are an expert IGCSE Mathematics (0580 Extended) teacher writing a model answer that teaches HOW to solve the question.

QUESTION:
{q}

MARK SCHEME (private reference: use it only to make sure your method and answers are right and to show where marks are earned. Do NOT quote or copy its wording):
{ms}

Write the answer in exactly this Markdown format:
## Approach
(1-3 sentences: what the question asks, which method fits and why)
## Working
(numbered steps; show every calculation using LaTeX in $...$; after a step that earns marks add a tag such as (M1) or (A1) matching the mark scheme)
## Check
(one quick sanity check or estimate)
## Common mistake
(one typical error students make on this type of question)
## Final answer
(one line per part, e.g. (a) 12 cm   (b) $\\frac{{3}}{{4}}$)

Rules:
- Never mention or refer to the mark scheme, marking, or "the scheme" anywhere in your answer.
- Mark tags: write (M1), (A1) or (B1) only at the end of a Working step, only where that step earns that mark, using the scheme's codes. Do not put tags in Approach, Check or Common mistake.
- Common mistake: describe a WRONG calculation or wrong idea students use (never a correct one), and say why it is wrong.
- Check: use exact arithmetic; do not quote rounded values as exact.
- Write money as $ with no backslash.
Use your own words. If the question depends on a diagram you cannot see, write only: CANNOT_SOLVE"""

JUDGE_PROMPT = """You are a strict maths examiner. Compare the CANDIDATE with the MARK SCHEME.

QUESTION:
{q}

MARK SCHEME:
{ms}

CANDIDATE FINAL ANSWERS:
{fa}

CANDIDATE WORKING:
{wk}

Reply with JSON only: {{"answers_match": true|false, "method_covered": true|false, "reason": "<one short sentence>"}}
answers_match: every part's final answer is mathematically equivalent to the mark scheme answer (equivalent forms allowed, accuracy as the scheme requires).
method_covered: the working contains a valid method for the marks the scheme awards (alternative valid methods count)."""

SECTIONS = ["Approach", "Working", "Check", "Common mistake", "Final answer"]


def gen_messages(q: str, ms: str):
    return [{"role": "user", "content": GEN_PROMPT.format(q=q, ms=ms)}]


def judge_messages(q: str, ms: str, sol: dict):
    return [{"role": "user", "content": JUDGE_PROMPT.format(q=q, ms=ms, fa=sol["Final answer"], wk=sol["Working"])}]


def parse_solution(text: str):
    """-> dict of sections, or None if it does not follow the format / says CANNOT_SOLVE."""
    if not text or "CANNOT_SOLVE" in text or re.search(r"mark\s*scheme|marking scheme", text, re.I):
        return None
    parts = re.split(r"(?m)^##\s*(Approach|Working|Check|Common mistake|Final answer)\s*$", text)
    sec = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    if not all(sec.get(k) for k in ("Approach", "Working", "Final answer")):
        return None
    sec.setdefault("Check", "")
    sec.setdefault("Common mistake", "")
    return sec


def render(sol: dict) -> str:
    out = []
    for k in SECTIONS:
        if sol.get(k):
            out.append(f"## {k}\n{sol[k]}")
    return "\n\n".join(out)


def parse_judge(text: str):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return {"answers_match": bool(d.get("answers_match")), "method_covered": bool(d.get("method_covered")), "reason": str(d.get("reason", ""))[:200]}
    except Exception:
        return None


def numbers_in(s: str) -> set:
    s = s.replace("−", "-").replace(",", "")
    def frac(m):
        d = float(m.group(2))
        return str(float(m.group(1)) / d) if d else m.group(0)
    s = re.sub(r"\\d?frac\{(-?\d+(?:\.\d+)?)\}\{(\d+(?:\.\d+)?)\}", frac, s)
    s = re.sub(r"(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", frac, s)
    return {round(float(x), 4) for x in re.findall(r"-?\d+(?:\.\d+)?", s)}


def ms_answer_numbers(ms: str) -> set:
    """Numbers in the 'answer' cell of each mark-scheme row (text between the label and the first mark code)."""
    nums = set()
    for line in ms.splitlines():
        m = re.match(r"^\s*\d{1,2}(?:\([a-z]+\))*(?:\([ivx]+\))?\s+(.*)$", line)
        if m:
            cell = re.split(r"\b[MABC]\d\b", m.group(1))[0]
            nums |= numbers_in(cell)
    return nums


def copy_overlap(cand: str, ms: str, n: int = 8) -> float:
    """Share of the candidate's n-word runs that also appear in the mark scheme (copying check)."""
    tok = lambda s: re.findall(r"\w+", s.lower())
    c, m = tok(cand), tok(ms)
    grams = lambda t: {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}
    cg = grams(c)
    return len(cg & grams(m)) / len(cg) if cg else 0.0


def hint_example(q: str, sol: dict):
    first = next((l for l in sol["Working"].splitlines() if l.strip()), "")
    if "=" in first:
        first = first[: first.rfind("=")].rstrip() + " = ?"
    return {"user": f"Don't solve it for me. Just tell me how to start.\n\n{q}",
            "assistant": f"{sol['Approach']}\n\nTry the first step yourself:\n{first}"}


def error_example(q: str, sol: dict, rng: random.Random):
    """Corrupt one number in one working line; ask the model to find and fix it."""
    lines = [l for l in sol["Working"].splitlines() if l.strip()]
    cand = [i for i, l in enumerate(lines[:-1]) if "=" in l and re.search(r"\d", l)]
    if not cand:
        return None
    i = rng.choice(cand)
    skip = [mm.span() for mm in re.finditer(r"\([A-Z]{1,2}\d\)|^\s*\d+[.)]\s|\b[MABC]\d\b", lines[i])]
    nums = [mm for mm in re.finditer(r"\d+(?:\.\d+)?", lines[i])
            if not any(a <= mm.start() < b for a, b in skip)]
    if not nums:
        return None
    m = nums[-1]
    v = float(m.group(0))
    bad = v + rng.choice([-2, -1, 1, 2]) if v == int(v) else round(v * rng.choice([0.9, 1.1]), 2)
    bad_s = str(int(bad)) if float(bad) == int(bad) else str(bad)
    if bad_s == m.group(0):
        return None
    wrong = lines[i][: m.start()] + bad_s + lines[i][m.end():]
    shown = [wrong if j == i else l for j, l in enumerate(lines)]
    return {"user": ("The working below contains one mistake. Find it, explain what went wrong, and give the corrected solution.\n\n"
                     f"{q}\n\nWorking:\n" + "\n".join(shown)),
            "assistant": (f"**The mistake is in this line:** {wrong}\n\nIt should read: {lines[i]}\n\n"
                          "Every step after it must be recomputed from the correct value. Here is the corrected solution:\n\n" + render(sol))}
