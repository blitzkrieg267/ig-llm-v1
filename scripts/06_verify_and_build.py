"""Verify candidate solutions and build SFT files.  Accept only if: follows format, does not copy the mark scheme,
and a judge confirms final answers match the mark scheme and the method is covered."""
import argparse, json, random, re, sys
import yaml
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from igcse import solutions as S  # noqa: E402
from igcse.manifest import split_for_year  # noqa: E402


CFG = yaml.safe_load(open(ROOT / "configs/mvp.yaml"))


def year_of(key):
    m = re.search(r"_w(\d\d)_", key)
    return 2000 + int(m.group(1)) if m else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default="data/interim/solutions/candidates.jsonl")
    ap.add_argument("--out", default="data/processed/distilled")
    ap.add_argument("--judge-model", default="Qwen/Qwen3-8B-AWQ")
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--max-copy", type=float, default=0.15)
    ap.add_argument("--extras", type=int, default=1, help="max extra solutions per question with a different method")
    ap.add_argument("--min-numeric", type=float, default=0.5,
                    help="reject if fewer than this share of the mark-scheme answer numbers appear in the final answer (0 = off)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.cands) if l.strip()]
    if a.limit:
        rows = rows[: a.limit]
    # 1. cheap filters
    jobs = []   # (row_idx, cand_idx, sol)
    stats = Counter()
    for ri, r in enumerate(rows):
        for ci, t in enumerate(r["cands"]):
            stats["candidates"] += 1
            sol = S.parse_solution(t)
            if not sol:
                stats["bad_format"] += 1; continue
            if S.copy_overlap(sol["Working"] + " " + sol["Approach"], r["ms"]) > a.max_copy:
                stats["copies_mark_scheme"] += 1; continue
            jobs.append((ri, ci, sol))
    # 2. judge
    from igcse.llm import LLM
    llm = LLM(a.judge_model, a.backend)
    verdicts = []
    B = 64
    for i in range(0, len(jobs), B):
        part = jobs[i:i + B]
        outs = llm.generate([S.judge_messages(rows[ri]["q"], rows[ri]["ms"], sol) for ri, _, sol in part],
                            thinking=False, max_tokens=250, temperature=0.0, n=1)
        verdicts += [S.parse_judge(o[0]) for o in outs]
        print(f"judged {min(i + B, len(jobs))}/{len(jobs)}", flush=True)
    good = {}
    for (ri, ci, sol), v in zip(jobs, verdicts):
        if v is None:
            stats["judge_unparsed"] += 1; continue
        if v["answers_match"] and v["method_covered"]:
            msn, can = S.ms_answer_numbers(rows[ri]["ms"]), S.numbers_in(sol["Final answer"])
            sol["_numeric_overlap"] = round(len(msn & can) / len(msn), 2) if msn else None
            if msn and sol["_numeric_overlap"] < a.min_numeric:
                stats["numeric_gate_rejected"] += 1; continue          # judge said yes but the numbers do not match
            good.setdefault(ri, []).append(sol)
        else:
            stats["judge_rejected"] += 1
    # 3. build examples
    rng = random.Random(3407)
    recs = []
    for ri, sols in good.items():
        r = rows[ri]; k = len(r["cands"]); agree = round(len(sols) / k, 2)
        year = year_of(r["key"]); split = split_for_year(CFG, year)
        meta = {"key": r["key"], "year": year, "split": split, "agreement": agree, "mode": "distilled-verified"}
        picked = sorted(sols, key=lambda s: -(s["_numeric_overlap"] or 0))
        chosen, seen = [], set()
        for s in picked:
            sig = re.sub(r"\W+", "", s["Approach"].lower())[:60]
            if sig not in seen:
                seen.add(sig); chosen.append(s)
            if len(chosen) >= 1 + a.extras:
                break
        for j, s in enumerate(chosen):
            recs.append({"split": split, "messages": [
                {"role": "system", "content": S.SYSTEM},
                {"role": "user", "content": f"Solve this question and explain how to approach it:\n{r['q']}"},
                {"role": "assistant", "content": S.render(s)}],
                "metadata": {**meta, "task": "solve" if j == 0 else "solve_alt_method", "final_answer": s["Final answer"]}})
        if split == "train":                                    # extra task types only from training questions
            h = S.hint_example(r["q"], chosen[0])
            recs.append({"split": split, "messages": [{"role": "system", "content": S.SYSTEM}, {"role": "user", "content": h["user"]},
                         {"role": "assistant", "content": h["assistant"]}], "metadata": {**meta, "task": "hint"}})
            e = S.error_example(r["q"], chosen[0], rng)
            if e:
                recs.append({"split": split, "messages": [{"role": "system", "content": S.SYSTEM}, {"role": "user", "content": e["user"]},
                             {"role": "assistant", "content": e["assistant"]}], "metadata": {**meta, "task": "find_error"}})
    train = [x for x in recs if x["split"] == "train"]
    qkeys = sorted({x["metadata"]["key"] for x in train}); rng.shuffle(qkeys)
    val_keys = set(qkeys[: max(1, len(qkeys) // 10)]) if qkeys else set()
    parts = {"train": [x for x in train if x["metadata"]["key"] not in val_keys],
             "val": [x for x in train if x["metadata"]["key"] in val_keys],
             "test": [x for x in recs if x["split"] == "test" and x["metadata"]["task"] == "solve"]}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, xs in parts.items():
        with open(out / f"sft_{name}.jsonl", "w") as f:
            for x in xs:
                f.write(json.dumps({"messages": x["messages"], "metadata": x["metadata"]}, ensure_ascii=False) + "\n")
    report = {"questions_with_candidates": len(rows), "questions_accepted": len(good), "stats": dict(stats),
              "examples": {k: len(v) for k, v in parts.items()}, "tasks": dict(Counter(x["metadata"]["task"] for x in recs))}
    json.dump(report, open(out / "report.json", "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
