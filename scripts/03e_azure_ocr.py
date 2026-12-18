"""OCR each question / mark-scheme crop with Azure AI Content Understanding (your own resource).

Reads credentials from .env (see .env.example). Sends the PNG crops as bytes, saves the markdown the
service returns, and compares it with the geometry-cleaned text (igcse/compare.py) like 03d does.

  python scripts/03e_azure_ocr.py --limit 3 --show      # try a few and print what comes back
  python scripts/03e_azure_ocr.py                       # all non-diagram questions (questions only)
  python scripts/03e_azure_ocr.py --ms                  # also mark schemes
  python scripts/03e_azure_ocr.py --analyzer prebuilt-layout   # try a richer analyzer (check it returns formulas)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from igcse.compare import verdict
from igcse.env import load_env
from igcse.pdftext import extract_lines
from igcse.regions import page_info, question_regions, render

load_env()
ap = argparse.ArgumentParser()
ap.add_argument("--clean", default="data/processed/clean_questions.json")
ap.add_argument("--raw-dir", default="data/raw")
ap.add_argument("--out-dir", default="data/interim/azure")
ap.add_argument("--analyzer", default=os.getenv("CU_ANALYZER_ID", "prebuilt-read"))
ap.add_argument("--dpi", type=int, default=250)
ap.add_argument("--limit", type=int)
ap.add_argument("--ms", action="store_true")
ap.add_argument("--include-diagrams", action="store_true")
ap.add_argument("--show", action="store_true", help="print the first results")
args = ap.parse_args()

endpoint = os.getenv("AZURE_CONTENT_UNDERSTANDING_ENDPOINT", "")
key = os.getenv("CONTENT_UNDERSTANDING_KEY", "").strip()
if not endpoint.startswith("https://"):
    sys.exit("Set AZURE_CONTENT_UNDERSTANDING_ENDPOINT in .env")
if not key:
    sys.exit("Set CONTENT_UNDERSTANDING_KEY in .env (left blank)")

from azure.ai.contentunderstanding import ContentUnderstandingClient  # noqa: E402
from azure.core.credentials import AzureKeyCredential  # noqa: E402
from azure.core.exceptions import AzureError  # noqa: E402

client = ContentUnderstandingClient(endpoint=endpoint, credential=AzureKeyCredential(key),
                                    api_version=os.getenv("CU_API_VERSION", "2026-06-01-preview"))


def ocr(png: bytes) -> str:
    poller = client.begin_analyze_binary(analyzer_id=args.analyzer, binary_input=png, content_type="image/png")
    result = poller.result()
    return "\n".join((c.markdown or "") for c in (result.contents or [])).strip()


out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
rows = json.load(open(args.clean))
rows = [r for r in rows if (args.include_diagrams or not r["has_diagram"]) and not (out_dir / f"{r['key']}.json").exists()]
if args.limit:
    rows = rows[: args.limit]

cache = {}
for i, r in enumerate(rows, 1):
    stem = r["key"].rsplit("_q", 1)[0]
    code, ser, var = stem.split("_")
    n = r["question_number"]
    res = {"key": r["key"], "analyzer": args.analyzer}
    try:
        for kind in ("qp",) + (("ms",) if args.ms else ()):
            if (stem, kind) not in cache:
                pdf = Path(args.raw_dir) / f"{code}_{ser}_{kind}_{var}.pdf"
                h, last = page_info(pdf)
                cache[(stem, kind)] = (pdf, question_regions(extract_lines(pdf), kind, h, last))
            pdf, reg = cache[(stem, kind)]
            # slices of one question are stitched by the service per image, so send each slice and join
            from PIL import Image
            import io
            pngs = [b for b in render(pdf, reg[n], dpi=args.dpi) if Image.open(io.BytesIO(b)).height >= 60]   # Azure rejects tiny slivers
            text = "\n".join(ocr(png) for png in pngs)
            if kind == "qp":
                res["question_md"] = text
                res.update(verdict(r["question_md"], text, r["marks_expected"], bool(r["warnings"])))
            else:
                res["ms_md"] = text
    except AzureError as e:
        res["error"] = str(getattr(e, "message", e))
    (out_dir / f"{r['key']}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"[{i}/{len(rows)}] {r['key']} {res.get('status', 'ERROR ' + res.get('error', '')[:80])} sim={res.get('similarity')}")
    if args.show and i <= 3:
        print("---- Azure ----\n" + res.get("question_md", "")[:600] + "\n---- geometry ----\n" + r["question_md"][:600] + "\n")
    time.sleep(0.2)
