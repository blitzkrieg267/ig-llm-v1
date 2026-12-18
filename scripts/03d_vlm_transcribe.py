"""Free second reader: transcribe question crops with an open vision model (default Qwen2.5-VL-7B, Apache-2.0).

Run on a Colab GPU (T4 ok, 4-bit). Resumable. For each text-only question it writes
data/interim/vlm/<key>.json with the transcript, a similarity score against the geometry cleaner
(03c) and a status: verified | vlm_only | review.  Only `review` items need human eyes.

  python scripts/03d_vlm_transcribe.py --limit 5
  python scripts/03d_vlm_transcribe.py                 # all non-diagram questions (~387), questions only
  python scripts/03d_vlm_transcribe.py --ms            # also mark schemes (doubles the time)
"""
import argparse
import io
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from igcse.compare import verdict
from igcse.pdftext import extract_lines
from igcse.prompts import MS_PROMPT, Q_PROMPT
from igcse.regions import page_info, question_regions, render

ap = argparse.ArgumentParser()
ap.add_argument("--clean", default="data/processed/clean_questions.json")
ap.add_argument("--raw-dir", default="data/raw")
ap.add_argument("--out-dir", default="data/interim/vlm")
ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
ap.add_argument("--dpi", type=int, default=170)
ap.add_argument("--limit", type=int)
ap.add_argument("--ms", action="store_true", help="also transcribe the mark scheme")
ap.add_argument("--include-diagrams", action="store_true")
args = ap.parse_args()

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration  # noqa: E402

proc = AutoProcessor.from_pretrained(args.model, min_pixels=256 * 28 * 28, max_pixels=1100 * 28 * 28)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    args.model, device_map="auto", torch_dtype=torch.float16,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4"),
)


def ask(prompt, png_list, max_new=1100):
    imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in png_list]
    msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)
    inp = proc(text=[text], images=imgs, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
    return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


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
    res = {"key": r["key"], "model": args.model}
    for kind, prompt in (("qp", Q_PROMPT),) + ((("ms", MS_PROMPT),) if args.ms else ()):
        if (stem, kind) not in cache:
            pdf = Path(args.raw_dir) / f"{code}_{ser}_{kind}_{var}.pdf"
            h, last = page_info(pdf)
            cache[(stem, kind)] = (pdf, question_regions(extract_lines(pdf), kind, h, last))
        pdf, reg = cache[(stem, kind)]
        text = ask(prompt, render(pdf, reg[n], dpi=args.dpi))
        if kind == "qp":
            res["has_diagram_vlm"] = bool(re.search(r"HAS_DIAGRAM:\s*yes", text, re.I))
            text = re.sub(r"\n*HAS_DIAGRAM:.*$", "", text, flags=re.I).strip()
            res["question_md"] = text
            res.update(verdict(r["question_md"], text, r["marks_expected"], bool(r["warnings"])))
        else:
            res["ms_md"] = text
    (out_dir / f"{r['key']}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"[{i}/{len(rows)}] {r['key']} {res['status']} sim={res['similarity']}")
