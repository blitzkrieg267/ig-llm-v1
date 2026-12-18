"""pairs.jsonl -> chat-format SFT files in data/processed/.

--mode teacher  (recommended) A teacher model (Claude API, needs ANTHROPIC_API_KEY) writes an
                original worked solution grounded in the mark scheme, in its own words, and a
                short final answer. This keeps the exam board's mark-scheme text out of the
                training targets.
--mode direct   Uses the mark-scheme text itself as the target. Only for a private smoke test.

Train years -> sft_train / sft_val (10% held back); test years -> sft_test.
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SYSTEM = (
    "You are an expert IGCSE Mathematics (0580, Extended) examiner and tutor. "
    "Solve step by step, show working, say where marks would be awarded, "
    "and finish with a line 'Final answer: ...'."
)
TEACHER_PROMPT = """You are writing a model solution for a study dataset.

QUESTION (marks shown in [ ]):
{question}

MARK SCHEME NOTES (for your reference; do NOT quote them):
{ms}

Write an original, clear worked solution in your own words. Mark where method (M), accuracy (A)
and independent (B) marks would be earned, e.g. "(M1)". Use $...$ for maths. End with exactly
one line: Final answer: <answer for each part, concise>.
Return only the solution text."""


def teacher_solution(client, model, rec):
    msg = client.messages.create(
        model=model,
        max_tokens=1500,
        messages=[{"role": "user", "content": TEACHER_PROMPT.format(question=rec["question"], ms=rec["mark_scheme"])}],
    )
    return msg.content[0].text.strip()


def final_answer(text):
    for line in reversed(text.splitlines()):
        if line.lower().startswith("final answer:"):
            return line.split(":", 1)[1].strip()
    return ""


ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default="data/interim/pairs.jsonl")
ap.add_argument("--out-dir", default="data/processed")
ap.add_argument("--mode", choices=["teacher", "direct"], default="teacher")
ap.add_argument("--teacher-model", default="claude-sonnet-5-5")
ap.add_argument("--include-flagged", action="store_true")
ap.add_argument("--transcripts", default="data/interim/clean", help="03c (default) or 03b output dir; used when present")
ap.add_argument("--vlm-dir", default="data/interim/vlm", help="03d output; if present, adds vlm-verified/only questions")
ap.add_argument("--keep-diagrams", action="store_true", help="keep questions that need a figure to answer")
ap.add_argument("--seed", type=int, default=3407)
args = ap.parse_args()

client = None
if args.mode == "teacher":
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

recs = [json.loads(l) for l in open(args.pairs)]
recs = [r for r in recs if args.include_flagged or not r["needs_review"]]

tdir, vdir = Path(args.transcripts), Path(args.vlm_dir)
if tdir.is_dir() and any(tdir.glob("*.json")):
    kept, how = [], {"geometry": 0, "vlm_verified": 0, "vlm_only": 0}
    for r in recs:
        f = tdir / f"{r['key']}.json"
        if not f.exists():
            continue
        t = json.loads(f.read_text())
        if t["has_diagram"] and not args.keep_diagrams:
            continue
        v = json.loads((vdir / f"{r['key']}.json").read_text()) if (vdir / f"{r['key']}.json").exists() else None
        if args.include_flagged:
            src = "geometry"
        elif v and v["status"] == "verified":
            src = "vlm_verified"                       # two independent readers agree
        elif v and v["status"] == "vlm_only":
            src = "vlm_only"
            t = {**t, "question_md": v["question_md"]}
        elif v is None and t.get("usable", t.get("marks_ok")):
            src = "geometry"                           # no second reader run: geometry-only, unverified
        else:
            continue                                   # review / flagged: excluded
        how[src] += 1
        r["question"], r["mark_scheme"] = t["question_md"], t["ms_md"]
        kept.append(r)
    print(f"using cleaned data: kept {len(kept)}/{len(recs)} questions {how}")
    recs = kept
else:
    print("WARNING: no transcripts found; using raw (garbled) PDF text. Run scripts/03b_transcribe.py first.")
out = {"train": [], "test": []}
for r in recs:
    if args.mode == "teacher":
        answer = teacher_solution(client, args.teacher_model, r)
    else:
        answer = f"Mark scheme guidance:\n{r['mark_scheme']}"
    out[r["split"]].append(
        {
            "metadata": {k: r[k] for k in ("key", "subject_code", "year", "session", "paper", "question_number", "marks")}
            | {"final_answer": final_answer(answer), "mode": args.mode},
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Solve this question:\n{r['question']}"},
                {"role": "assistant", "content": answer},
            ],
        }
    )

random.Random(args.seed).shuffle(out["train"])
n_val = max(1, len(out["train"]) // 10) if out["train"] else 0
splits = {"sft_val": out["train"][:n_val], "sft_train": out["train"][n_val:], "sft_test": out["test"]}
Path(args.out_dir).mkdir(parents=True, exist_ok=True)
for name, rows in splits.items():
    with open(Path(args.out_dir) / f"{name}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{name}: {len(rows)} examples")
