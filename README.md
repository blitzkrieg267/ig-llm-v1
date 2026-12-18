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
03c_clean_math.py    NO-AI cleaning from PDF geometry (fractions, roots, powers, vectors, symbols) -> data/processed/clean_questions.json
03e_azure_ocr.py     OCR via your Azure AI Content Understanding resource (keys in .env, see .env.example); compares with 03c
03d_vlm_transcribe.py FREE second reader: open vision model (Qwen2.5-VL) on Colab; compares with 03c -> verified/review
03b_transcribe.py    (paid API alternative) render each question + mark scheme as images -> Claude vision -> clean Markdown/LaTeX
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
## Notebooks (Colab) - kept separate
| Notebook | Does | Runtime |
|---|---|---|
| `notebooks/data_cleaning_colab.ipynb` | PDFs in Drive -> pair -> clean maths -> (optional) free VLM verification -> build `sft_*.jsonl` -> save to Drive | CPU; Part B on T4 |
| `notebooks/train_colab.ipynb` | reads `sft_*.jsonl` from Drive -> baseline eval -> QLoRA train -> eval on 2025 -> save adapter | T4 GPU |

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

## Cleaning results (`03c_clean_math.py`, no AI, runs in ~20 s)
Rebuilds maths from glyph positions and font codes: stacked fractions, mixed numbers, square/cube roots, powers,
column vectors, vector arrows, <= >= x / union/intersection symbols, currency `\$`. Barcodes and margin junk dropped
(they caused ~5,000 stray characters like `Õ ĕ ĥ`). Font-code mappings were checked against rendered pages.

Of 672 questions: **370 flagged `usable`** (text-only, marks check passes, no warnings; 279 train / 91 test); 302 need a vision pass or review (285 depend on a diagram, 71 have warnings: embedded images, unmapped glyphs, empty mark scheme, dangling scripts).
A random check of 6 "usable" questions found residual defects: a wide fraction bar missed, a recurring-decimal dot
lost, odd digit spacing in some mark schemes. So treat `usable` as "probably fine", not guaranteed. The reliable fix
for the rest is `03b_transcribe.py` (vision) on the flagged questions; it needs an API key.

## Verifying the cleaned data without paid APIs
`03d_vlm_transcribe.py` runs an open vision model (default Qwen2.5-VL-7B-Instruct, 4-bit on a Colab T4; check the
model card for its licence) on the question crops and compares it with the geometry text (`igcse/compare.py`):
text similarity >= 0.985 **and** identical digits/operators **and** `[n]` marks add up -> `verified`. Defects found in
this project (missed fraction bar, lost recurring dot, lost radical, dropped part) are unit-tested to *not* verify.
Only `review` items need a human look. Not yet run on real output: the VLM step is untested (no GPU here).

## Known limits
- Embedded images (many 2025 mark-scheme symbols), recurring-decimal dots and some wide fractions are not recoverable
  from text. Diagram questions need a figure the model can't see.
- The 2025 papers (100 marks) follow the new syllabus; 2020-2024 follow the old one.
- Eval is exact final-answer match (under-counts equivalent forms); it is a smoke metric, not a grade.
- `03b`, `train_sft.py` and the notebook are untested against real services/GPU.

## Step 3: generate-and-verify teaching solutions (`notebooks/solution_generation_colab.ipynb`)

An open model (default `Qwen/Qwen3-8B-AWQ`, thinking mode, vLLM) writes a teaching solution per cleaned question
(`scripts/05_generate_solutions.py`): Approach, Working with (M1)/(A1) tags, Check, Common mistake, Final answer.
The mark scheme is a private hint only. `scripts/06_verify_and_build.py` keeps a candidate only if it follows the format,
does not copy the scheme (8-gram overlap), and a judge pass says answers match and the method is covered. It also
derives hint-only and find-the-error examples from training questions, and writes `data/processed/distilled/sft_*.jsonl`
(2025 questions go to test only). Untested on a GPU so far: vLLM on T4, thinking length, judge reliability. Spot-check ~30 outputs by hand.

### Reading check before generation
`05` compares the geometry reading with the second reader (Azure/VLM). It drops a question only if the two differ in digits or
symbols (`igcse/compare.py: loose_signature`); layout-only differences are kept because step 06's judge rejects solutions that
miss the mark-scheme answer. Upload `clean_questions.json` to `igcse-math/processed/` and the Azure results to `igcse-math/azure/` on Drive.
