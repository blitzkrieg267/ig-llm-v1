"""QLoRA SFT with Unsloth + TRL. Run on a GPU (Colab T4 is enough for a 4B model)."""
import argparse
import inspect
import json
from pathlib import Path

import yaml
from datasets import Dataset

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/train.yaml")
args = ap.parse_args()
cfg = yaml.safe_load(Path(args.config).read_text())

from unsloth import FastLanguageModel  # noqa: E402  (import before trl/transformers)
from trl import SFTConfig, SFTTrainer  # noqa: E402

model, tok = FastLanguageModel.from_pretrained(
    cfg["base_model"], max_seq_length=cfg["max_seq_length"], load_in_4bit=cfg["load_in_4bit"]
)
model = FastLanguageModel.get_peft_model(
    model,
    r=cfg["lora"]["r"],
    lora_alpha=cfg["lora"]["alpha"],
    lora_dropout=cfg["lora"]["dropout"],
    target_modules=cfg["lora"]["target_modules"],
    use_gradient_checkpointing="unsloth",
    random_state=cfg["train"]["seed"],
)


def load(path):
    rows = [json.loads(l) for l in open(path)]
    texts = [
        tok.apply_chat_template(r["messages"], tokenize=False, enable_thinking=False) for r in rows
    ]
    return Dataset.from_dict({"text": texts})


t = cfg["train"]
# TRL renamed arguments between versions: support both
_cfg_params = inspect.signature(SFTConfig.__init__).parameters
_len_kw = {"max_length" if "max_length" in _cfg_params else "max_seq_length": cfg["max_seq_length"]}
_tok_kw = {"processing_class" if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters else "tokenizer": tok}
_eval_kw = {"eval_strategy" if "eval_strategy" in _cfg_params else "evaluation_strategy": "epoch"}
trainer = SFTTrainer(
    model=model,
    **_tok_kw,
    train_dataset=load(cfg["data"]["train_file"]),
    eval_dataset=load(cfg["data"]["val_file"]),
    args=SFTConfig(
        dataset_text_field="text",
        **_len_kw,
        **_eval_kw,
        per_device_train_batch_size=t["per_device_batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        num_train_epochs=t["epochs"],
        learning_rate=t["learning_rate"],
        warmup_ratio=t["warmup_ratio"],
        weight_decay=t["weight_decay"],
        lr_scheduler_type=t["lr_scheduler"],
        optim=t["optim"],
        logging_steps=1,
        save_strategy="epoch",
        seed=t["seed"],
        output_dir=cfg["output_dir"],
        report_to="none",
        bf16=False,  # T4 has no bf16; switch on for A100/L4
        fp16=True,
    ),
)
trainer.train()
model.save_pretrained(cfg["output_dir"] + "/final")
tok.save_pretrained(cfg["output_dir"] + "/final")
print("saved LoRA adapter to", cfg["output_dir"] + "/final")
