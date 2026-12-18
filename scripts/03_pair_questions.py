"""Pair each question with its mark scheme -> data/interim/pairs.jsonl.

Records flagged needs_review should be eyeballed (or fixed by hand) before use.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from igcse.manifest import expected_papers, load_config, split_for_year
from igcse.split import pair_paper

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/mvp.yaml")
ap.add_argument("--interim-dir", default="data/interim")
ap.add_argument("--out", default="data/interim/pairs.jsonl")
args = ap.parse_args()

cfg = load_config(args.config)
interim = Path(args.interim_dir)
n_rec = n_flag = 0
with open(args.out, "w") as f:
    for qp in (p for p in expected_papers(cfg) if p.kind == "qp"):
        ms = type(qp)(qp.code, qp.season, qp.year, qp.paper, qp.variant, "ms")
        qp_f, ms_f = interim / qp.filename.replace(".pdf", ".txt"), interim / ms.filename.replace(".pdf", ".txt")
        if not (qp_f.exists() and ms_f.exists()):
            print("skip (missing text):", qp.key)
            continue
        recs = pair_paper(qp_f.read_text(), ms_f.read_text(), cfg["expected_total_marks"].get(qp.paper))
        for r in recs:
            r.update(
                key=f"{qp.key}_q{r['question_number']}",
                subject_code=qp.code,
                year=qp.year,
                session={"m": "Feb/Mar", "s": "May/Jun", "w": "Oct/Nov"}[qp.season],
                paper=f"{qp.paper}{qp.variant}",
                split=split_for_year(cfg, qp.year),
            )
            f.write(json.dumps(r) + "\n")
        flagged = sum(r["needs_review"] for r in recs)
        n_rec += len(recs)
        n_flag += flagged
        print(f"{qp.key}: {len(recs)} questions, {flagged} flagged, {sum(r['marks'] for r in recs)} marks")
print(f"total {n_rec} records, {n_flag} flagged for review -> {args.out}")
