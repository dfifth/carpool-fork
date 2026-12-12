"""Round 26: the coverage test of the holdout estimator on real users' costs (gated in the diary before the run)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.optimizer_lab import baseline_estimate_r26_holdout as h
from carpool import saving_holdout as sh

OUT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "baseline-estimate-r26-holdout.json"


class FakeRng:
    """integers: indices 0, 1, 0, 1, ... (modulo the range)."""
    def integers(self, lo, hi, size=None):
        return np.arange(size) % hi if size is not None else hi - 1


def test_draw_records_uses_the_coin_and_scales_the_carpool_arm(monkeypatch):
    monkeypatch.setattr(sh, "assign", lambda salt, key, share=0.5: int(key.split(":")[1]) % 2 == 0)
    users = [("u0", np.array([10.0, 20.0]), np.array([2, 3]))]
    recs = h.draw_records(FakeRng(), users, 4, 0.25, "salt")
    assert [(r["arm"], r["tasks"], r["uncached"], r["user"]) for r in recs] == [
        ("carpool", 2, 15.0, "u0"), ("solo", 3, 60.0, "u0"), ("carpool", 2, 15.0, "u0"), ("solo", 3, 60.0, "u0")]


def test_one_draw_returns_none_when_no_user_has_both_arms(monkeypatch):
    monkeypatch.setattr(sh, "assign", lambda salt, key, share=0.5: True)
    users = [("u0", np.array([10.0, 20.0]), np.array([2, 3]))]
    assert h.one_draw(np.random.default_rng(1), users, 6, 0.5) is None


def test_one_draw_gives_saving_and_range():
    users = [(f"u{j}", np.exp(np.random.default_rng(j).normal(5, 1, 40)), np.ones(40, int)) for j in range(5)]
    s, lo, hi = h.one_draw(np.random.default_rng(3), users, 40, 0.5)
    assert lo < s < hi and 25 < s < 75


def test_summarise_counts_the_shares():
    res = np.array([[50.0, 40.0, 60.0], [49.0, 52.0, 60.0], [10.0, -5.0, 25.0], [2.0, -9.0, -1.0], [50.0, 50.0, 50.0], [1.0, 0.0, 5.0],
                    [-3.0, -6.0, 0.0]])
    r = h.summarise(res, 0.5, 3)
    assert r == {"draws_used": 7, "refused": 3, "coverage": pytest.approx(2 / 7), "lower_above_zero": pytest.approx(3 / 7),
                 "excludes_zero": pytest.approx(4 / 7), "upper_below_zero": pytest.approx(1 / 7), "median_half_width": pytest.approx(4.0),
                 "median_error": pytest.approx(-40.0)}


def test_the_estimator_is_called_with_the_registered_settings(monkeypatch):
    seen = {}

    def fake(recs, currency, level, draws, seed, method="randomization"):
        seen.update(currency=currency, level=level, draws=draws, method=method)
        return {"saving_pct": 1.0, "low_pct": 0.0, "high_pct": 2.0}
    monkeypatch.setattr(sh, "estimate_saving", fake)
    users = [("u0", np.array([10.0, 20.0]), np.array([2, 3]))]
    assert h.one_draw(np.random.default_rng(1), users, 4, 0.5) == (1.0, 0.0, 2.0)
    assert seen == {"currency": "total", "level": 0.9, "draws": 200, "method": "bootstrap"}


def test_registered_constants():
    assert (h.SEED, h.DRAWS, h.BOOT, h.LEVEL, h.TOTALS, h.SAVINGS, h.MIN_SESSIONS) == (26001, 300, 200, 0.90, (120, 480, 1920), (0.5, 0.0, 0.05), 10)
    assert (h.COLUMNS, h.GATED_TOTALS, h.COVERAGE_FLOOR, h.FALSE_SAVINGS_CEILING) == ((("all", 1), ("6_plus_tasks", 6)), (480, 1920), 0.85, 0.10)


def test_verdict_gates_and_boundaries():
    def res(cov, fs, extra=None):
        rows = {}
        for t in h.TOTALS:
            rows[f"{t}|0.5"] = {"coverage": cov, "lower_above_zero": 0.9}
            rows[f"{t}|0.0"] = {"coverage": 1.0, "lower_above_zero": fs}
        rows.update(extra or {})
        return {"columns": {"all": {"rows": rows}, "6_plus_tasks": {"rows": dict(rows)}}}
    assert h.verdict(res(0.85, 0.10)) == {"verdict": "SUPPORTED", "failed_cells": []}
    v = h.verdict(res(0.8499, 0.1001))
    assert v["verdict"] == "NOT SUPPORTED" and len(v["failed_cells"]) == 8 and "G1 all 480" in v["failed_cells"] and "G2 6_plus_tasks 1920" in v["failed_cells"]
    low = res(0.95, 0.0, {"120|0.5": {"coverage": 0.1, "lower_above_zero": 1.0}, "120|0.0": {"coverage": 0.0, "lower_above_zero": 1.0}})
    assert h.verdict(low)["verdict"] == "SUPPORTED"           # 120 sessions is reported, not gated
    one = res(0.95, 0.0, {"1920|0.0": {"coverage": 1.0, "lower_above_zero": 0.3}})
    assert h.verdict(one)["failed_cells"] == ["G2 all 1920", "G2 6_plus_tasks 1920"]


def _frame():
    rng = np.random.default_rng(1)
    rows = []
    for u in "abc":
        for k in range(32):
            m = 1 + (k % 8)
            rows.append({"user": u, "session_id": f"{u}{k}", "total": float(np.exp(rng.normal(6, 1))) * m, "m": m})
    for k in range(9):
        rows.append({"user": "few", "session_id": f"f{k}", "total": 5.0, "m": 9})
    for k in range(10):
        rows.append({"user": "edge", "session_id": f"e{k}", "total": 60.0, "m": 6})
    df = pd.DataFrame(rows)
    df["per_task"] = df["total"] / df["m"]
    return df


def test_analyse_shapes_and_user_selection():
    d = h.analyse(_frame(), draws=6, totals=(12, 46), savings=(0.5, 0.0))
    assert d["columns"]["all"]["users"] == 4 and d["columns"]["6_plus_tasks"]["users"] == 4
    assert d["columns"]["all"]["rows"]["12|0.5"]["per_user"] == 3 and d["columns"]["all"]["rows"]["46|0.5"]["per_user"] == 12
    assert d["columns"]["all"]["rows"]["46|0.5"]["total_sessions"] == 48
    assert set(d["columns"]["all"]["rows"]) == {"12|0.5", "12|0.0", "46|0.5", "46|0.0"}
    assert d["level"] == 0.9 and d["bootstrap"] == h.BOOT


def test_analyse_is_reproducible():
    a = h.analyse(_frame(), draws=5, totals=(24,), savings=(0.5,), columns=(("all", 1),))
    assert a == h.analyse(_frame(), draws=5, totals=(24,), savings=(0.5,), columns=(("all", 1),))


@pytest.mark.skipif(not OUT.exists(), reason="the results file is written by the scoring run")
def test_stored_results_are_aggregates_only_and_complete():
    d = json.loads(OUT.read_text())
    txt = OUT.read_text()
    for bad in ("session_id", "/home", "/tmp", "@", "prompt"):
        assert bad not in txt
    assert d["verdict"] in ("SUPPORTED", "NOT SUPPORTED") and set(d["columns"]) == {"all", "6_plus_tasks"}
    for col in d["columns"].values():
        assert len(col["rows"]) == len(h.TOTALS) * len(h.SAVINGS)


@pytest.mark.skipif(not OUT.exists(), reason="the results file is written by the scoring run")
def test_stored_scoring_run_numbers():
    d = json.loads(OUT.read_text())
    assert d["verdict"] == "NOT SUPPORTED" and d["failed_cells"] == ["G1 all 480", "G2 all 480", "G1 all 1920"]
    assert (d["draws"], d["bootstrap"], d["level"]) == (300, 200, 0.9)
    r = d["columns"]["all"]["rows"]
    assert r["480|0.5"]["coverage"] == pytest.approx(0.8233, abs=1e-3) and r["480|0.0"]["lower_above_zero"] == pytest.approx(0.13, abs=1e-3)
    assert r["1920|0.5"]["coverage"] == pytest.approx(0.8233, abs=1e-3) and r["1920|0.5"]["median_half_width"] == pytest.approx(15.6, abs=0.1)
    q = d["columns"]["6_plus_tasks"]["rows"]
    assert q["480|0.5"]["coverage"] == pytest.approx(0.8933, abs=1e-3) and q["1920|0.0"]["lower_above_zero"] == pytest.approx(0.0467, abs=1e-3)
    assert d["columns"]["all"]["users"] == 30 and d["columns"]["6_plus_tasks"]["users"] == 19
