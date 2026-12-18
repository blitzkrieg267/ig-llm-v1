"""Evaluate on the held-out test split: final-answer match + a simple format check.

  python scripts/eval.py --adapter outputs/lora-math-mvp/final           # fine-tuned
  python scripts/eval.py --adapter ""                                    # base model baseline
Reference answers come from teacher-mode metadata, so this only works for mode=teacher data.
"""
import argparse
import json
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--base-model", default="unsloth/Qwen3-4B")
ap.add_argument("--adapter", default="outputs/lora-math-mvp/final")
ap.add_argument("--test-file", default="data/processed/sft_test.jsonl")
ap.add_argument("--out", default="outputs/eval_results.jsonl")
ap.add_argument("--max-new-tokens", type=int, default=900)
args = ap.parse_args()

from unsloth import FastLanguageModel  # noqa: E402

model, tok = FastLanguageModel.from_pretrained(args.adapter or args.base_model, max_seq_length=4096, load_in_4bit=True)
FastLanguageModel.for_inference(model)


def norm(s: str) -> str:
    return re.sub(r"[\s$\\{}]|\\text|\\,|,", "", s.lower())


def extract(text: str) -> str:
    for line in reversed(text.splitlines()):
        if line.lower().startswith("final answer:"):
            return line.split(":", 1)[1].strip()
    return ""


rows = [json.loads(l) for l in open(args.test_file)]
hits = fmt = 0
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w") as f:
    for r in rows:
        prompt = tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(prompt, return_tensors="pt").to("cuda")
        gen = model.generate(**ids, max_new_tokens=args.max_new_tokens, do_sample=False)
        text = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        pred, ref = extract(text), r["metadata"].get("final_answer", "")
        ok = bool(ref) and norm(pred) == norm(ref)
        hits += ok
        fmt += bool(pred)
        f.write(json.dumps({"key": r["metadata"]["key"], "pred": pred, "ref": ref, "match": ok, "output": text}) + "\n")
print(f"final-answer exact match: {hits}/{len(rows)}   format ok: {fmt}/{len(rows)}")
print("NB exact match under-counts (e.g. '0.5' vs '1/2'); read eval_results.jsonl too.")
