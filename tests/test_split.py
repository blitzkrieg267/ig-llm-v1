import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from igcse.manifest import Paper, expected_papers
from igcse.split import pair_paper, split_mark_scheme, split_question_paper

QP = """0580/22/O/N/22
1 Work out 3 + 4 × 2.
.............. [1]
© UCLES 2022 0580/22/O/N/22 [Turn over]
2 (a) Simplify 2x + 3x.
.............. [1]
(b) Solve 2x = 10.
.............. [2]
BLANK PAGE
"""
MS = """Mark scheme
Question
Answer
Marks
1
11
1
2(a)
5x
1
2(b)
5
2
"""


def test_question_split():
    qs = split_question_paper(QP)
    assert sorted(qs) == [1, 2]
    assert qs[1]["marks"] == 1 and qs[2]["marks"] == 3
    assert "UCLES" not in qs[1]["text"]


def test_ms_split():
    ms = split_mark_scheme(MS)
    assert sorted(ms) == [1, 2]
    assert "5x" in ms[2]


def test_pairing_flags():
    ok = pair_paper(QP, MS, expected_total=4)
    assert not any(r["needs_review"] for r in ok)
    bad = pair_paper(QP, MS, expected_total=70)
    assert all(r["needs_review"] for r in bad)


def test_filenames():
    p = Paper("0580", "w", 2022, 2, 2, "qp")
    assert p.filename == "0580_w22_qp_22.pdf"
    cfg = {"subject_code": "0580", "seasons": ["w"], "papers": [2, 4], "variants": [2],
           "train_years": [2020, 2021, 2022, 2023, 2024], "test_years": [2025]}
    assert len(expected_papers(cfg)) == 24
