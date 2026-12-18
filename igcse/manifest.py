"""Expected Cambridge paper filenames, e.g. 0580_w22_qp_22.pdf / 0580_w22_ms_22.pdf."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Paper:
    code: str
    season: str   # m / s / w
    year: int
    paper: int
    variant: int
    kind: str     # qp or ms

    @property
    def filename(self) -> str:
        return f"{self.code}_{self.season}{self.year % 100:02d}_{self.kind}_{self.paper}{self.variant}.pdf"

    @property
    def key(self) -> str:
        """Join key shared by QP and MS: 0580_w22_22"""
        return f"{self.code}_{self.season}{self.year % 100:02d}_{self.paper}{self.variant}"


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def expected_papers(cfg: dict) -> list[Paper]:
    years = sorted(set(cfg["train_years"]) | set(cfg["test_years"]))
    out = []
    for season, year, paper, variant, kind in product(
        cfg["seasons"], years, cfg["papers"], cfg["variants"], ("qp", "ms")
    ):
        out.append(Paper(cfg["subject_code"], season, year, paper, variant, kind))
    return out


def split_for_year(cfg: dict, year: int) -> str:
    return "test" if year in cfg["test_years"] else "train"


def expected_total(cfg: dict, year: int, paper: int) -> int | None:
    t = cfg.get("expected_total_marks", {})
    return t.get(year, t.get("default", {})).get(paper)
