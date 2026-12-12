"""The committed round 17 result file: counts, gates recomputed from the stored numbers, verdicts, privacy, report."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r17 as m
from bench.optimizer_lab import baseline_estimate_r17_report as rep

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "bench/optimizer_lab/results/baseline-estimate-r17.json"
RES = json.loads(PATH.read_text())


def test_data_counts_and_registered_settings():
    assert RES["split"] == {"dev_users": 19, "sealed_users": 26, "dev_tasks": 15673, "sealed_tasks": 31985, "sealed_sessions": 3305}
    assert RES["registered"] == {"seed": 20264281, "draws": 1000, "grid": [12, 24, 48, 96, 192, 384], "effects": [0.0, 0.1, 0.25]}
    assert len(RES["cells"]) == 11 * 6 * 3                       # 10 user cells and the all-sessions cell, six n, three effects
    assert all(c["stats"]["draws"] == 1000 for c in RES["cells"])


def test_r1_holds_and_matches_its_gates():
    r = RES["R1"]
    assert r["verdict"] == "SUPPORTED" and r["users_used"] == 20 and r["tasks"] == 31985
    assert r["median_within_user_cv_calls"] == pytest.approx(1.592, abs=1e-3) and r["median_calls_per_task"] == 2 and r["p90_calls_per_task"] == 13
    assert r["median_within_user_cv_calls"] >= m.R1_CV and m.R1_MED_LO <= r["median_calls_per_task"] <= m.R1_MED_HI and r["p90_calls_per_task"] >= m.R1_P90


def test_r2_verdict_follows_from_the_stored_gates():
    r = RES["R2"]
    assert r["scored_tasks"] == 31865 and r["sessions_scored"] == 571 and r["users_compared"] == 19
    assert r["R2a_history_level_fails"] and r["p0_total_error"]["median"] > m.R2A_LIMIT and r["pc_calls_error"]["median"] > m.R2A_LIMIT
    r2b = r["median_abs_log_error_ratio_psig_over_p0"] <= m.R2B_RATIO and r["share_users_psig_better"] >= m.R2B_SHARE
    assert r["median_abs_log_error_ratio_psig_over_p0"] == pytest.approx(0.814, abs=1e-3) and not r2b and r["R2b"] is False   # missed the 0.80 limit by 0.014
    assert m.R2C_LO <= r["interval_coverage"] <= m.R2C_HI and r["R2c"] is True
    assert r["multiplicative_half_width"] > m.R2D_HALF and r["R2d"] is False
    assert r["session_total_error_median"] > m.R2E_LIMIT and r["R2e"] is False
    assert r["verdict"] == "NOT SUPPORTED"


def test_r3_gates_are_recomputed_from_the_stored_cells():
    for q in m.Q:
        again = m.evaluate_r3(RES["cells"], q)
        stored = RES["R3"][q]
        assert stored["verdict"] == again["verdict"] == "NOT SUPPORTED" and stored["n_valid"] is None and stored["n_use10"] is None and stored["n_use20"] is None
        for n, b in again["by_n"].items():
            sb = stored["by_n"][str(n)]
            assert sb["all"] == b["all"] is False
            for k in ("R3a", "R3b", "R3c"):
                assert sb[k] == b[k]
            assert sb["coverage"] == pytest.approx(b["coverage"])
    t = RES["R3"]["total"]["by_n"]
    assert t["384"]["coverage"] == pytest.approx(0.847, abs=1e-3) and t["384"]["R3b"] and t["384"]["R3c"] and not t["384"]["R3a"]
    assert RES["R3"]["usd"]["by_n"]["384"]["coverage"] == pytest.approx(0.834, abs=1e-3)
    assert all(not RES["R3"][q]["by_n"][str(n)]["R3a"] for q in m.Q for n in m.GRID_N)   # the coverage gate fails at every n of the grid


def test_the_sessions_needed_figures():
    s = RES["sessions_needed"]
    assert s["total"]["cv"]["users"] == 10 and s["usd"]["cv"]["users"] == 10
    assert 4000 < s["total"]["half_0.20"]["median"] < 5500 and 17000 < s["total"]["half_0.10"]["median"] < 20000
    assert s["total"]["half_0.10"]["median"] == pytest.approx(4 * s["total"]["half_0.20"]["median"])      # width scales with 1 / sqrt(n)


def test_the_result_file_has_no_identifiers_paths_or_nans():
    text = PATH.read_text()
    assert "NaN" not in text and "Infinity" not in text
    assert not re.search(r"\b(?=[0-9]*[a-f])[0-9a-f]{16,}\b", text)      # no hash-like id (a run of digits alone is a decimal)
    assert "@" not in text and "/home" not in text and "/tmp" not in text and "session_id" not in text
    assert {c["cell"] for c in RES["cells"]} <= {f"user-{i}" for i in range(1, 27)} | {"pooled"}
    assert set(RES) == {"split", "R1", "R2", "R3", "sessions_needed", "cells", "registered"}


def test_the_report_prints_every_table_from_the_stored_file():
    out = "\n\n".join(f(RES) for f in (rep.r1, rep.r2, rep.r3, rep.power, rep.posthoc, rep.needed, rep.expectation))
    for tag in ("R17-1", "R17-2", "R17-3", "R17-4", "R17-4b", "R17-5", "R17-6"):
        assert tag in out
    assert "NOT SUPPORTED" in out and "0.814" in out and "5.70" in out and "226.5" in out
    assert "/home" not in out and "None" not in out.replace("smallest n with every gate holding from there on: None", "").replace("from n = None", "")
