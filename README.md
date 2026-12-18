# ig-llm-v1

MVP: QLoRA fine-tune of a small, permissively licensed model (default Qwen3-4B, Apache-2.0) as an
**IGCSE Mathematics 0580 Extended** tutor/examiner. Train on Colab, deploy < 8 GB.

## MVP scope
| | |
|---|---|
| Syllabus | Cambridge 0580 Extended |
| Series | Oct/Nov (`w`) |
| Papers | Paper 2 (non-calculator, 70 marks), Paper 4 (calculator, 130 marks) |
| Variant | 2 (`22`, `42`) – edit `configs/mvp.yaml` to add 1 and 3 |
| Train | 2020–2024 |
| Held-out test | 2025 (never trained on) |

This is ~10 papers → roughly 100–150 top-level questions. It validates the **pipeline end-to-end**;
don't expect it to show real quality gains yet. Scale to all variants/series next.

## Pipeline
```
01_fetch_papers.py   list/download expected PDFs  -> data/raw/        (gitignored)
02_extract_text.py   PDF -> text                  -> data/interim/    (gitignored)
03_pair_questions.py question <-> mark scheme     -> data/interim/pairs.jsonl  (flags needs_review)
   -> manually check flagged records
04_build_sft.py      teacher-written solutions    -> data/processed/sft_{train,val,test}.jsonl
notebooks/train_colab.ipynb   baseline eval -> QLoRA train -> eval on 2025 -> save adapter
```

```bash
pip install -r requirements.txt
python scripts/01_fetch_papers.py            # shows missing files; drop PDFs in data/raw/
python scripts/02_extract_text.py
python scripts/03_pair_questions.py
export ANTHROPIC_API_KEY=...                 # teacher mode
python scripts/04_build_sft.py --mode teacher
pytest
```
Then upload `data/processed/*.jsonl` to Drive and open `notebooks/train_colab.ipynb` in Colab.

## Copyright
Past papers and mark schemes belong to Cambridge. This repo therefore:
- never commits PDFs or text derived from them (`.gitignore`); only code, configs and the file manifest;
- builds training targets with a **teacher model writing original worked solutions** (`--mode teacher`)
  rather than copying mark-scheme text (`--mode direct` is for private smoke tests only);
- keeps exact syllabus/paper text for RAG (e.g. Dify), not baked into released weights.

Check the exam board's terms and get advice before any commercial release.

## Known limits
- `igcse/split.py` is a heuristic splitter, tested only on synthetic text so far. Real PDFs will
  need tweaks; the paper-total check (70/130) and QP/MS question-count match flag bad parses.
- Diagram-based questions have no figures: those questions are weak training signal. Filter or caption later.
- Eval is exact final-answer match (under-counts equivalent forms); it is a smoke metric, not a grade.
- `train_sft.py` / the notebook are untested here (no GPU in the authoring environment).
