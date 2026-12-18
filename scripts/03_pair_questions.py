"""Pair each question with its mark scheme (reads PDFs in data/raw directly) -> data/interim/pairs.jsonl.

Records flagged needs_review should be eyeballed (or fixed by hand) before use.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from igcse.manifest import expected_papers, expected_total, load_config, split_for_year
from igcse.pdftext import extract_lines
from igcse.split import pair_paper

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/mvp.yaml")
ap.add_argument("--raw-dir", default="data/raw")
ap.add_argument("--out", default="data/interim/pairs.jsonl")
args = ap.parse_args()

cfg = load_config(args.config)
raw = Path(args.raw_dir)
n_rec = n_flag = 0
with open(args.out, "w") as f:
    for qp in (p for p in expected_papers(cfg) if p.kind == "qp"):
        ms = type(qp)(qp.code, qp.season, qp.year, qp.paper, qp.variant, "ms")
        qp_f, ms_f = raw / qp.filename, raw / ms.filename
        if not (qp_f.exists() and ms_f.exists()):
            print("skip (missing pdf):", qp.key)
            continue
        recs = pair_paper(extract_lines(qp_f), extract_lines(ms_f), expected_total(cfg, qp.year, qp.paper))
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
