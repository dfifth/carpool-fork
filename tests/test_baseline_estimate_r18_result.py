"""The committed round 18 result file: counts, gates recomputed from the stored numbers, privacy, report."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r18 as m
from bench.optimizer_lab import baseline_estimate_r18_report as rep

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "bench/optimizer_lab/results/baseline-estimate-r18.json"
RES = json.loads(PATH.read_text())
P = RES["primary"]


def test_counts_and_registered_settings():
    assert RES["data"] == {"runs_included": 5824, "cells_three_runs": 1440, "primary_cells": 300, "primary_tasks": 60,
                           "primary_models": ["fable", "haiku", "opus48", "opus55", "sonnet"], "primary_by_benchmark": {"swe": 150, "tb2": 150}}
    assert RES["registered"] == {"seed": 20264282, "draws": 2000, "m_grid": [1, 3, 6, 12]}
    assert P["cells"] == 300 and sum(RES["by_model"][k]["cells"] for k in m.CLAUDE) == 300 and sum(RES["by_benchmark"][k]["cells"] for k in m.BENCHMARKS) == 300


def test_each_verdict_is_recomputed_from_the_stored_numbers():
    s1, s2, s3, s4 = P["S1"]["total"]["median"], P["S2"]["at_0.85"], P["S3_ratio_to_S1"], P["S4"]["sd_cell_mean_log_total"]
    assert s1 == pytest.approx(0.1953, abs=5e-4) and s1 < m.S1_LIMIT and RES["verdicts"]["S1"] is False        # missed the 20% limit by 0.005
    assert s2 == pytest.approx(0.292, abs=1e-3) and s2 >= m.S2_LIMIT and RES["verdicts"]["S2"] is True
    assert s3 == pytest.approx(P["S3"]["total"]["median"] / s1) and s3 <= m.S3_RATIO and RES["verdicts"]["S3"] is True
    assert s4 >= m.S4_SD and RES["verdicts"]["S4"] is True
    assert m.verdicts(P) == RES["verdicts"]


def test_the_noise_figures_the_findings_quote():
    assert P["S1"]["total"]["p90"] == pytest.approx(0.690, abs=2e-3) and P["S2"]["at_0.95"] == pytest.approx(0.401, abs=2e-3)
    assert P["S3"]["total"]["median"] == pytest.approx(0.051, abs=1e-3) and P["S3"]["cr"]["median"] == pytest.approx(0.067, abs=1e-3)
    assert P["S3"]["unc"]["median"] > 0.2 and P["S3_within_r2_calls"] == pytest.approx(0.958, abs=1e-3)
    assert P["S4"]["icc"] == pytest.approx(0.816, abs=2e-3) and P["S5"]["share_cells_calls_within_20pct"] == pytest.approx(0.56, abs=1e-3)
    s6 = RES["S6_sessions"]
    assert [round(s6[str(k)]["median"], 3) for k in m.M_GRID] == [0.195, 0.186, 0.144, 0.118] and RES["S6_smallest_m_within_0.10"] is None
    assert m.smallest_m_within(s6) is None and all(s6[str(k)]["draws"] == 2000 for k in m.M_GRID)


def test_the_result_file_has_no_identifiers_paths_or_nans():
    text = PATH.read_text()
    assert "NaN" not in text and "Infinity" not in text and "@" not in text and "/home" not in text and "/tmp" not in text
    assert not re.search(r"\b(?=[0-9]*[a-f])[0-9a-f]{16,}\b", text) and not re.search(r"(django|sympy|astropy|requests|sphinx|__)", text)
    assert set(RES) == {"data", "primary", "verdicts", "by_benchmark", "by_model", "secondary", "S6_sessions", "S6_smallest_m_within_0.10", "registered"}


def test_the_report_prints_every_table_from_the_stored_file():
    out = "\n\n".join(f(RES) for f in (rep.r1, rep.r2, rep.r3, rep.r4, rep.r5, rep.r6, rep.r7, rep.r8))
    for tag in ("R18-1", "R18-2", "R18-3", "R18-4", "R18-5", "R18-6", "R18-7", "R18-8"):
        assert tag in out
    assert "19.53%, fails" in out and "29.2%" in out and "0.259" in out and "none (grid ends at 12)" in out and "/home" not in out
