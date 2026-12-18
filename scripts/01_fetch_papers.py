"""List the PDFs the MVP needs, and optionally download them.

  python scripts/01_fetch_papers.py                       # show what is present / missing
  python scripts/01_fetch_papers.py --base-url 'https://HOST/path/{filename}'   # download missing

The URL template is yours to supply (use a source you are permitted to use).
You can also just drop the PDFs into data/raw/ by hand.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from igcse.manifest import expected_papers, load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/mvp.yaml")
ap.add_argument("--raw-dir", default="data/raw")
ap.add_argument("--base-url", help="URL template containing {filename}")
args = ap.parse_args()

raw = Path(args.raw_dir)
raw.mkdir(parents=True, exist_ok=True)
papers = expected_papers(load_config(args.config))
missing = [p for p in papers if not (raw / p.filename).exists()]

print(f"{len(papers) - len(missing)}/{len(papers)} PDFs present in {raw}/")
for p in missing:
    print("  missing:", p.filename)

if args.base_url and missing:
    import requests

    for p in missing:
        url = args.base_url.format(filename=p.filename, code=p.code)
        r = requests.get(url, timeout=60)
        if r.ok and r.content[:4] == b"%PDF":
            (raw / p.filename).write_bytes(r.content)
            print("  downloaded", p.filename)
        else:
            print(f"  FAILED {p.filename} ({r.status_code})")
