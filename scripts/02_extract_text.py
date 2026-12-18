"""PDF -> plain text (data/interim/*.txt) using PyMuPDF."""
import argparse
import sys
from pathlib import Path

import fitz  # PyMuPDF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ap = argparse.ArgumentParser()
ap.add_argument("--raw-dir", default="data/raw")
ap.add_argument("--out-dir", default="data/interim")
args = ap.parse_args()

out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
for pdf in sorted(Path(args.raw_dir).glob("*.pdf")):
    with fitz.open(pdf) as doc:
        text = "\n".join(page.get_text("text") for page in doc)
    (out / (pdf.stem + ".txt")).write_text(text)
    print(f"{pdf.name}: {len(text):,} chars")
