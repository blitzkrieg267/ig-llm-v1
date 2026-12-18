"""Deterministic (no-AI) cleaning of every question + mark scheme from PDF glyph geometry.

Writes data/interim/clean/<key>.json (same schema as 03b transcripts) and one combined file
data/processed/clean_questions.json. Use alongside/instead of 03b; 04 accepts --transcripts data/interim/clean.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from igcse.clean import clean_segments
from igcse.pdftext import extract_lines
from igcse.regions import page_info, question_regions

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default="data/interim/pairs.jsonl")
ap.add_argument("--raw-dir", default="data/raw")
ap.add_argument("--out-dir", default="data/interim/clean")
ap.add_argument("--combined", default="data/processed/clean_questions.json")
ap.add_argument("--diagram-threshold", type=int, default=12)
DIAG_WORDS = re.compile(r"NOT TO\s*SCALE|\b(diagram|graph|grid|sketch|histogram|bar chart|pie chart|number line|scale drawing|map|axes|Venn|shaded)\b", re.I)
args = ap.parse_args()

out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
Path(args.combined).parent.mkdir(parents=True, exist_ok=True)
recs = [json.loads(l) for l in open(args.pairs)]
cache, rows = {}, []
for rec in recs:
    stem = rec["key"].rsplit("_q", 1)[0]
    code, ser, var = stem.split("_")
    for kind in ("qp", "ms"):
        if (stem, kind) not in cache:
            pdf = Path(args.raw_dir) / f"{code}_{ser}_{kind}_{var}.pdf"
            h, last = page_info(pdf)
            cache[(stem, kind)] = (pdf, question_regions(extract_lines(pdf), kind, h, last))
    n = rec["question_number"]
    q = clean_segments(cache[(stem, "qp")][0], cache[(stem, "qp")][1][n])
    m = clean_segments(cache[(stem, "ms")][0], cache[(stem, "ms")][1][n])
    found = sum(int(x) for x in re.findall(r"\[(\d{1,2})\]", q.text))
    row = {
        "key": rec["key"], "subject_code": rec["subject_code"], "year": rec["year"], "session": rec["session"],
        "paper": rec["paper"], "question_number": n, "split": rec["split"],
        "question_md": q.text, "ms_md": m.text,
        "marks_expected": rec["marks"], "marks_found": found, "marks_ok": found == rec["marks"],
        "has_diagram": q.diagram_score >= args.diagram_threshold or bool(DIAG_WORDS.search(q.text)),
        "diagram_score": q.diagram_score,
        "warnings": sorted(set(q.warnings + m.warnings + ([] if m.text.strip() else ["mark scheme is empty (image-only?)"]))),
        "source": "pdf-geometry",
    }
    row["usable"] = row["marks_ok"] and not row["warnings"] and not row["has_diagram"]   # conservative: text-only, no flags
    (out / f"{rec['key']}.json").write_text(json.dumps(row, indent=1, ensure_ascii=False))
    rows.append(row)
Path(args.combined).write_text(json.dumps(rows, indent=1, ensure_ascii=False))
n = len(rows)
print(f"usable (text-only, no flags): {sum(r['usable'] for r in rows)} | needs vision/review: {sum(not r['usable'] for r in rows)}")
print(f"{n} questions | marks_ok {sum(r['marks_ok'] for r in rows)} | has_diagram {sum(r['has_diagram'] for r in rows)} | "
      f"with warnings {sum(bool(r['warnings']) for r in rows)}")
print("->", args.combined)
