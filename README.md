# ig-llm-v1

MVP: QLoRA fine-tune of a small, permissively licensed model (default Qwen3-4B, Apache-2.0) as an
**IGCSE Mathematics 0580 Extended** tutor/examiner. Train on Colab, deploy < 8 GB.

## MVP scope
| | |
|---|---|
| Syllabus | Cambridge 0580 Extended |
| Series | Oct/Nov (`w`) |
| Papers | Paper 2 (non-calculator, 70 marks), Paper 4 (calculator, 130 marks) |
| Variants | 1, 2, 3 (`21/22/23`, `41/42/43`) |
| Train | 2020–2024 |
| Held-out test | 2025 (never trained on). **New 2025 syllabus format: both papers are 100 marks**, so it is a slightly different distribution |

72 PDFs (36 papers + 36 mark schemes) → 672 top-level questions (517 train / 155 test). Small: it validates the
**pipeline end-to-end**; don't expect real quality gains yet.

## Pipeline
```
01_fetch_papers.py   list/download expected PDFs  -> data/raw/        (gitignored)
02_extract_text.py   (optional) PDF -> plain text for eyeballing -> data/interim/
03_pair_questions.py question <-> mark scheme, from PDF layout -> data/interim/pairs.jsonl  (flags needs_review)
03b_transcribe.py    render each question + mark scheme as images -> Claude vision -> clean Markdown/LaTeX
                        -> data/interim/transcripts/<key>.json  (resumable; marks_ok guard; has_diagram flag)
   -> check flagged records
04_build_sft.py      uses transcripts (drops diagram questions + marks mismatches); teacher-written solutions    -> data/processed/sft_{train,val,test}.jsonl
notebooks/train_colab.ipynb   baseline eval -> QLoRA train -> eval on 2025 -> save adapter
```

```bash
pip install -r requirements.txt
python scripts/01_fetch_papers.py            # shows missing files; drop PDFs in data/raw/
python scripts/02_extract_text.py
python scripts/03_pair_questions.py
export ANTHROPIC_API_KEY=...                 # transcription + teacher mode
python scripts/03b_transcribe.py --limit 5   # try 5 first and read data/interim/transcripts/*.json
python scripts/03b_transcribe.py             # then all ~672 (x2 calls each)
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

## Data audit (Dec 2026, 72 supplied PDFs)
- All 72 files present (2020-2025 x 6 variants x QP/MS), open fine, text-extractable, correct paper/series header.
- Every QP's `[n]` marks sum exactly to its stated total (70 / 130; 100 for 2025) -> no missing pages or questions.
- QP and MS question counts match for all 36 papers (P2: 22-29 questions, P4: 9-29).
- Not verified: per-question marks in the MS (my quick parse was unreliable), and sub-part completeness.

## Known limits
- Plain PDF text garbles maths (stacked fractions, tables). `03b_transcribe.py` fixes this via page images, but
  it is **untested against the real API** (only against a fake client). Read the first few transcripts before
  running all. `marks_ok` catches dropped parts, not wrong digits.
- The 2025 papers (100 marks) follow the new syllabus; 2020-2024 follow the old one.
- Eval is exact final-answer match (under-counts equivalent forms); it is a smoke metric, not a grade.
- `train_sft.py` / the notebook are untested here (no GPU in the authoring environment).
