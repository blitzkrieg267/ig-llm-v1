import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from igcse.manifest import Paper, expected_papers, expected_total
from igcse.pdftext import Line
from igcse.split import pair_paper, split_mark_scheme, split_question_paper


def L(text, x0=72, y0=100, ans_x=None, page=1):
    return Line(page, x0, y0, text, ans_x)


QP = [
    L("1 Work out 3 + 4 × 2.", 50, 100), L(".............. [1]"),
    L("© UCLES 2022 0580/22/O/N/22 [Turn over]", 50, 800),
    L("5", 295, 60),                       # page number far from margin: ignored
    L("2", 50, 100), L("(a) Simplify 2x + 3x."), L(".............. [1]"),
    L("(b) Solve 2x = 10."), L(".............. [2]"),
]
MS = [L("Mark scheme front matter", 50, 90), L("1", 56, 94)]  # front matter: no ans_x -> dropped
MS += [
    L("Question", 56, 69, 185), L("Answer", 185, 69, 185),
    L("1", 68, 100, 185), L("11", 185, 100, 185),
    L("2(a)", 68, 130, 185), L("5x", 185, 130, 185),
    L("2(b)", 68, 160, 185), L("5", 185, 160, 185),   # bare '5' in Answer column: not a label
]


def test_question_split():
    qs = split_question_paper(QP)
    assert sorted(qs) == [1, 2]
    assert qs[1]["marks"] == 1 and qs[2]["marks"] == 3
    assert "UCLES" not in qs[1]["text"]


def test_ms_split_uses_first_column():
    ms = split_mark_scheme(MS)
    assert sorted(ms) == [1, 2]
    assert "5x" in ms[2]


def test_ms_lettered_labels():
    ms = split_mark_scheme([L("Answer", 185, 69, 185), L("1", 68, 100, 185), L("2A", 68, 120, 185), L("x", 185, 120, 185)])
    assert sorted(ms) == [1, 2]


def test_pairing_flags():
    assert not any(r["needs_review"] for r in pair_paper(QP, MS, expected_total=4))
    assert all(r["needs_review"] for r in pair_paper(QP, MS, expected_total=70))


def test_filenames_and_totals():
    assert Paper("0580", "w", 2022, 2, 2, "qp").filename == "0580_w22_qp_22.pdf"
    cfg = {"subject_code": "0580", "seasons": ["w"], "papers": [2, 4], "variants": [1, 2, 3],
           "train_years": [2020, 2021, 2022, 2023, 2024], "test_years": [2025],
           "expected_total_marks": {"default": {2: 70, 4: 130}, 2025: {2: 100, 4: 100}}}
    assert len(expected_papers(cfg)) == 72
    assert expected_total(cfg, 2022, 4) == 130 and expected_total(cfg, 2025, 4) == 100


def test_regions_span_pages():
    from igcse.regions import question_regions

    qp = [L("1 first", 50, 100, page=0), L("2 second", 50, 400, page=0), L("(a) x", 72, 100, page=1),
          L("3 third", 50, 300, page=1)]
    reg = question_regions(qp, "qp", {0: 842, 1: 842}, last_page=1)
    assert [s[0] for s in reg[1]] == [0] and reg[1][0][2] < 400
    assert [s[0] for s in reg[2]] == [0, 1] and reg[2][1][2] < 300
    assert [s[0] for s in reg[3]] == [1]


def test_clean_post_math_rules():
    from igcse.clean import PH_DOLLAR, _post

    assert _post("find ^{3}\\sqrt{0.729}") == "find \\sqrt[3]{0.729}"                 # cube root index
    assert _post(f"costs {PH_DOLLAR}5.87") == "costs \\$5.87"                          # currency never a delimiter
    assert _post("2^{2} + (−3)^{2}") == "$2^{2} + (-3)^{2}$"                           # bracket power, ascii minus in math
    assert _post("$\\frac{1}{3}$ − $\\frac{1}{6}$") == "$\\frac{1}{3} - \\frac{1}{6}$"   # merged operator
    assert _post("40 × r ^{2}".replace(" ^", "^")).count("$") % 2 == 0
    assert _post("x = 4. 25") == "x = 4.25"                                            # split decimal point
    assert _post("© UCLES 2020 0580/21/O/N/20\n[2]") == "[2]"                          # footer noise


def test_compare_verdicts():
    from igcse.compare import marks_in, verdict

    assert marks_in(r"Find $\sqrt[3]{x}$. [2] and [1]") == 3                      # root index is not a mark
    ok = verdict("work out $\\frac{5}{9} - \\frac{1}{6}$. [2]", "work out $\\dfrac{5}{9}-\\dfrac{1}{6}$. [2]", 2, False)
    assert ok["status"] == "verified"
    # defects found in this project must NOT verify
    bar = verdict("24 Simplify.\nax-2a- x+2\n$a^{2}$ −1\n[4]", "24 Simplify. $\\frac{ax-2a-x+2}{a^2-1}$ [4]", 4, False)
    dot = verdict("13 Write 0.17o as a fraction. [3]", "13 Write $0.1\\dot{7}$ as a fraction. [3]", 3, False)
    root = verdict("(b) $2^{2}$ − $3^{2}$ [1]", "(b) $\\sqrt{2^2-3^2}$ [1]", 1, False)
    assert bar["status"] == dot["status"] == root["status"] == "review"
    assert verdict("x [2]", "x [2]", 2, True)["status"] == "vlm_only"              # geometry was flagged
