"""Transcribe each question (and its mark scheme) from page images to clean Markdown + LaTeX.

  python scripts/03b_transcribe.py --dry-run --limit 3     # just render PNGs to data/interim/crops/
  python scripts/03b_transcribe.py --limit 5               # try a few (needs ANTHROPIC_API_KEY)
  python scripts/03b_transcribe.py                         # everything; resumable (skips cached keys)

Output: data/interim/transcripts/<key>.json with question_md, ms_md, has_diagram, marks_ok.
marks_ok = the [n] marks in the transcribed question add up to the marks counted from the PDF text,
a cheap guard against dropped or hallucinated parts.
"""
import argparse
import base64
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from igcse.pdftext import extract_lines
from igcse.regions import page_info, question_regions, render

Q_PROMPT = """These images are consecutive slices of one question from a Cambridge IGCSE Mathematics exam paper.
Transcribe the question exactly as printed, as Markdown with maths in LaTeX ($...$).
- Keep the question number, part labels (a), (b), (i), (ii) and the mark brackets like [2].
- Omit answer lines (dotted lines), "DO NOT WRITE IN THIS MARGIN", barcodes, headers and footers.
- Tables become Markdown tables.
- For any diagram, graph, grid or construction, write [Diagram: <factual description including every
  printed label, length, angle, value and axis scale>]. Do not solve anything.
- Do not add commentary.
Last line, exactly: HAS_DIAGRAM: yes   (the question cannot be answered without seeing a figure/graph/grid) or HAS_DIAGRAM: no"""

MS_PROMPT = """These images are consecutive slices of the mark scheme for one question of a Cambridge IGCSE Mathematics exam.
Transcribe it as Markdown with maths in LaTeX ($...$). Use one bullet per row: `**label** — answer — marks — partial-mark notes`.
Keep mark codes (M1, A1, B2, FT, SC, oe, cao, soi ...) exactly. Omit headers and footers. No commentary."""


def ask(client, model, prompt, imgs):
    content = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(i).decode()}}
        for i in imgs
    ] + [{"type": "text", "text": prompt}]
    r = client.messages.create(model=model, max_tokens=3000, messages=[{"role": "user", "content": content}])
    return r.content[0].text.strip()


def work(job):
    rec, qp_imgs, ms_imgs, args, client, out_dir = job
    try:
        q = ask(client, args.model, Q_PROMPT, qp_imgs)
        m = re.search(r"HAS_DIAGRAM:\s*(yes|no)\s*$", q, re.I)
        has_diag = bool(m) and m.group(1).lower() == "yes"
        q = re.sub(r"\n*HAS_DIAGRAM:.*$", "", q, flags=re.I).strip()
        ms = ask(client, args.model, MS_PROMPT, ms_imgs)
        got = sum(int(x) for x in re.findall(r"\[(\d{1,2})\]", q))
        res = {"key": rec["key"], "question_md": q, "ms_md": ms, "has_diagram": has_diag,
               "marks_expected": rec["marks"], "marks_found": got, "marks_ok": got == rec["marks"], "model": args.model}
        (out_dir / f"{rec['key']}.json").write_text(json.dumps(res, indent=1))
        return rec["key"], res["marks_ok"], has_diag
    except Exception as e:  # keep going; rerun resumes
        return rec["key"], None, str(e)


ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default="data/interim/pairs.jsonl")
ap.add_argument("--raw-dir", default="data/raw")
ap.add_argument("--out-dir", default="data/interim/transcripts")
ap.add_argument("--crops-dir", default="data/interim/crops")
ap.add_argument("--model", default="claude-sonnet-5-5")
ap.add_argument("--limit", type=int)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

out_dir, crops = Path(args.out_dir), Path(args.crops_dir)
out_dir.mkdir(parents=True, exist_ok=True)
recs = [json.loads(l) for l in open(args.pairs)]
recs = [r for r in recs if not (out_dir / f"{r['key']}.json").exists()]
if args.limit:
    recs = recs[: args.limit]

client = None
if not args.dry_run:
    import anthropic

    client = anthropic.Anthropic()

cache, jobs = {}, []
for rec in recs:
    stem = rec["key"].rsplit("_q", 1)[0]               # 0580_w22_22
    code, ser, var = stem.split("_")
    for kind in ("qp", "ms"):
        if (stem, kind) not in cache:
            pdf = Path(args.raw_dir) / f"{code}_{ser}_{kind}_{var}.pdf"
            heights, last = page_info(pdf)
            cache[(stem, kind)] = (pdf, question_regions(extract_lines(pdf), kind, heights, last))
    n = rec["question_number"]
    imgs = {k: render(cache[(stem, k)][0], cache[(stem, k)][1][n]) for k in ("qp", "ms")}
    if args.dry_run:
        crops.mkdir(parents=True, exist_ok=True)
        for k, ims in imgs.items():
            for i, b in enumerate(ims):
                (crops / f"{rec['key']}_{k}{i}.png").write_bytes(b)
        continue
    jobs.append((rec, imgs["qp"], imgs["ms"], args, client, out_dir))

if args.dry_run:
    print(f"rendered crops for {len(recs)} questions -> {crops}/")
else:
    done = bad = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for key, ok, info in ex.map(work, jobs):
            done += 1
            bad += ok is not True
            print(f"[{done}/{len(jobs)}] {key} marks_ok={ok} {'diagram' if info is True else info if isinstance(info, str) else ''}")
    print(f"done {done}, {bad} need review (marks mismatch or error)")
