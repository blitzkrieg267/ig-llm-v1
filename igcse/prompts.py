"""Transcription prompts shared by the API (03b) and local open-model (03d) transcribers."""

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
