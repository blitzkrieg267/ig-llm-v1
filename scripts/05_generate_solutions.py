"""Generate candidate teaching solutions with an open model (run on a Colab GPU). Resumable.
  python scripts/05_generate_solutions.py --limit 5            # smoke run
  python scripts/05_generate_solutions.py --model Qwen/Qwen3-8B-AWQ --k 4
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from igcse.solutions import gen_messages  # noqa: E402


def eligible(clean_path, azure_dir, vlm_dir, include_flagged):
    """Drop a question when the two readings differ in digits or symbols (a real reading error in one of them).
    Layout-only differences are kept: the judge in step 06 rejects any solution that misses the mark-scheme answer."""
    from igcse.compare import loose_signature, verdict
    out, skipped = [], 0
    for r in json.load(open(clean_path)):
        if r.get("has_diagram") or not r.get("ms_md"):
            continue
        q, second = r["question_md"], None
        for d in (azure_dir, vlm_dir):
            f = Path(d) / f"{r['key']}.json"
            if f.exists():
                v = json.load(open(f)); second = v.get("question_md") or v.get("text"); break
        if second is None:
            if not (r.get("usable") or include_flagged):
                continue
        else:
            st = verdict(r["question_md"], second, r["marks_expected"], not r["usable"])["status"]
            if st == "vlm_only":
                q = second
            elif st == "review" and not include_flagged and loose_signature(r["question_md"]) != loose_signature(second):
                skipped += 1; continue
        out.append({**r, "question_md": q})
    print(f"left out {skipped} questions where the readers differ in digits/symbols", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="data/processed/clean_questions.json")
    ap.add_argument("--azure-dir", default="data/interim/azure")
    ap.add_argument("--vlm-dir", default="data/interim/vlm")
    ap.add_argument("--out", default="data/interim/solutions/candidates.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3-8B-AWQ")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=3500)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0, help="random subset of N questions across all years (seeded), ~20%% from the 2025 test year")
    ap.add_argument("--time-budget-min", type=float, default=0, help="stop starting new batches after this many minutes")
    ap.add_argument("--include-flagged", action="store_true")
    a = ap.parse_args()

    items = eligible(a.clean, a.azure_dir, a.vlm_dir, a.include_flagged)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["key"] for l in open(out) if l.strip()}
    todo = [r for r in items if r["key"] not in done]
    if a.sample and len(todo) > a.sample:
        import random
        rng = random.Random(3407)
        te = [r for r in todo if r["split"] == "test"]; tr = [r for r in todo if r["split"] != "test"]
        n_te = min(len(te), a.sample // 5)
        todo = rng.sample(tr, a.sample - n_te) + rng.sample(te, n_te)
        rng.shuffle(todo)                                  # mixed order so an early stop still covers all years
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(items)} eligible, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    from igcse.llm import LLM
    llm = LLM(a.model, a.backend)
    t0 = time.time()
    for i in range(0, len(todo), a.batch):
        if a.time_budget_min and (time.time() - t0) / 60 > a.time_budget_min:
            print(f"time budget reached after {i} questions; stopping (rerun to continue)", flush=True); break
        chunk = todo[i:i + a.batch]
        res = llm.generate([gen_messages(r["question_md"], r["ms_md"]) for r in chunk],
                           thinking=True, max_tokens=a.max_tokens, temperature=a.temperature, n=a.k)
        with open(out, "a") as f:
            for r, cands in zip(chunk, res):
                f.write(json.dumps({"key": r["key"], "q": r["question_md"], "ms": r["ms_md"], "cands": cands}, ensure_ascii=False) + "\n")
        print(f"{i + len(chunk)}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
