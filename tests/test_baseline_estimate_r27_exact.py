"""Round 27: the randomization range of the holdout estimator on real users' costs (gated in the diary before the run)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.optimizer_lab import baseline_estimate_r27_exact as h
from carpool import saving_holdout as sh

OUT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "baseline-estimate-r27-exact.json"


class FakeRng:
    """integers: 0, 1, 0, 1, ...; normal: its mean."""
    def integers(self, lo, hi, size=None):
        return np.arange(size) % hi if size is not None else hi - 1

    def normal(self, loc=0.0, scale=1.0):
        return loc


def test_reference_values_come_from_item_14():
    ref = h.reference_u()
    assert ref[("all", 480)] == pytest.approx(39.705, abs=1e-3) and ref[("all", 1920)] == pytest.approx(24.987, abs=1e-3)
    assert ref[("6_plus_tasks", 480)] == pytest.approx(10.159, abs=1e-3) and ref[("6_plus_tasks", 1920)] == pytest.approx(5.342, abs=1e-3)


def test_reference_reads_the_mean_based_column_of_the_given_file(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"columns": {"x": {"rows": {"10": {"mean_based": {"u_abs_error_p90": 1.5}, "median_based": {"u_abs_error_p90": 9.0}}}}}}))
    assert h.reference_u(f) == {("x", 10): 1.5}


def test_draw_records_scales_the_carpool_arm_and_spreads_the_saving(monkeypatch):
    monkeypatch.setattr(sh, "assign", lambda salt, key, share=0.5: int(key.split(":")[1]) % 2 == 0)
    users = [("u0", np.array([10.0, 20.0]), np.array([2, 3]))]
    recs = h.draw_records(FakeRng(), users, 4, 0.25, "salt")
    assert [(r["arm"], r["tasks"], r["uncached"]) for r in recs] == [("carpool", 2, 15.0), ("solo", 3, 60.0), ("carpool", 2, 15.0), ("solo", 3, 60.0)]
    spread = h.draw_records(FakeRng(), users, 4, 0.25, "salt", spread=0.5)
    assert spread[0]["uncached"] == pytest.approx(15.0 * np.exp(-0.125)) and spread[1]["uncached"] == 60.0


def test_the_spread_keeps_the_mean_saving():
    users = [("u0", np.ones(5), np.ones(5, int))]
    recs = h.draw_records(np.random.default_rng(1), users, 40000, 0.5, "x", spread=0.5)
    carpool = [r["uncached"] for r in recs if r["arm"] == "carpool"]
    assert np.mean(carpool) == pytest.approx(0.5, rel=0.03) and np.std(carpool) > 0.1


def test_one_draw_passes_the_method_and_the_registered_sizes(monkeypatch):
    seen = []

    def fake(recs, currency, level, draws, seed, method="bootstrap"):
        seen.append((currency, level, draws, method))
        return {"saving_pct": 1.0, "low_pct": 0.0, "high_pct": 2.0}
    monkeypatch.setattr(sh, "estimate_saving", fake)
    users = [("u0", np.array([10.0, 20.0]), np.array([2, 3]))]
    assert h.one_draw(np.random.default_rng(1), users, 4, 0.5, "randomization") == (1.0, 0.0, 2.0)
    h.one_draw(np.random.default_rng(1), users, 4, 0.5, "bootstrap")
    assert seen == [("total", 0.9, 99, "randomization"), ("total", 0.9, 200, "bootstrap")]


def test_one_draw_returns_none_when_no_user_has_both_arms(monkeypatch):
    monkeypatch.setattr(sh, "assign", lambda salt, key, share=0.5: True)
    users = [("u0", np.array([10.0, 20.0]), np.array([2, 3]))]
    assert h.one_draw(np.random.default_rng(1), users, 6, 0.5, "randomization") is None


def test_verdict_gates_and_boundaries():
    ref = {(c, t): 10.0 for c in ("all", "6_plus_tasks") for t in (480, 1920)}

    def res(cov=0.9, fs=0.05, hw=10.0, extra=None):
        rows = {}
        for t in h.TOTALS:
            rows[f"{t}|0.5"] = {"coverage": cov, "median_half_width": hw}
            rows[f"{t}|0.0"] = {"lower_above_zero": fs}
        rows.update(extra or {})
        return {"columns": {"all": {"rows": rows}, "6_plus_tasks": {"rows": dict(rows)}}}
    assert h.verdict(res(0.85, 0.10, 13.0), ref) == {"verdict": "SUPPORTED", "failed_cells": []}
    v = h.verdict(res(0.8499, 0.1001, 13.0001), ref)
    assert v["verdict"] == "NOT SUPPORTED" and len(v["failed_cells"]) == 12
    assert {"G1 all 480", "G2 6_plus_tasks 1920", "G3 all 1920"} <= set(v["failed_cells"])
    ungated = res(extra={"120|0.5": {"coverage": 0.1, "median_half_width": 999.0}, "120|0.0": {"lower_above_zero": 1.0}})
    assert h.verdict(ungated, ref)["verdict"] == "SUPPORTED"
    only_g3 = res(extra={"1920|0.5": {"coverage": 0.9, "median_half_width": 14.0}})
    assert h.verdict(only_g3, ref)["failed_cells"] == ["G3 all 1920", "G3 6_plus_tasks 1920"]
    assert h.verdict(res(hw=5.0), {k: 3.0 for k in ref})["failed_cells"] == [f"G3 {c} {t}" for c in ("all", "6_plus_tasks") for t in (480, 1920)]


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


def test_analyse_shapes_and_stress_rows(monkeypatch):
    monkeypatch.setattr(h, "DRAWS", 4)
    d = h.analyse(_frame(), totals=(12, 46), savings=(0.5, 0.0), stress_totals=(46,))
    col = d["columns"]["all"]
    assert col["users"] == 4 and d["columns"]["6_plus_tasks"]["users"] == 4
    assert set(col["rows"]) == {"12|0.5", "12|0.0", "46|0.5", "46|0.0"}
    assert col["rows"]["12|0.5"]["per_user"] == 3 and col["rows"]["46|0.5"]["per_user"] == 12 and col["rows"]["46|0.5"]["total_sessions"] == 48
    assert set(col["stress"]) == {"bootstrap|46", "randomization|46"}
    assert d["permutations"] == 99 and d["bootstrap"] == 200 and d["stress_spread"] == 0.5
    assert d == (h.analyse(_frame(), totals=(12, 46), savings=(0.5, 0.0), stress_totals=(46,)))


def test_registered_constants():
    assert (h.SEED, h.DRAWS, h.PERMS, h.BOOT, h.LEVEL, h.TOTALS, h.SAVINGS, h.MIN_SESSIONS) == (27001, 300, 99, 200, 0.90, (120, 480, 1920), (0.5, 0.0, 0.05), 10)
    assert (h.STRESS_TOTALS, h.STRESS_SPREAD, h.COLUMNS, h.GATED_TOTALS) == ((480, 1920), 0.5, (("all", 1), ("6_plus_tasks", 6)), (480, 1920))
    assert (h.COVERAGE_FLOOR, h.FALSE_SAVINGS_CEILING, h.WIDTH_FACTOR) == (0.85, 0.10, 1.3)


def test_no_spread_draws_no_random_normal():
    class NoNormal(FakeRng):
        def normal(self, loc=0.0, scale=1.0):
            raise AssertionError("the spread is zero: no normal draw")
    users = [("u0", np.array([10.0, 20.0]), np.array([2, 3]))]
    assert len(h.draw_records(NoNormal(), users, 4, 0.25, "salt")) == 4


def test_rows_report_refused_draws(monkeypatch):
    answers = iter([(1.0, 0.0, 2.0), None, (2.0, 1.0, 3.0), None, None])
    monkeypatch.setattr(h, "DRAWS", 5)
    monkeypatch.setattr(h, "one_draw", lambda *a, **k: next(answers))
    r = h._rows(np.random.default_rng(1), [("u0", np.ones(3), np.ones(3, int))], 4, 0.5, "randomization", 0.0)
    assert r["draws_used"] == 2 and r["refused"] == 3 and r["per_user"] == 4 and r["total_sessions"] == 4


def test_analyse_asks_for_the_registered_rows(monkeypatch):
    calls = []

    def fake(rng, users, per_user, s, method, spread):
        calls.append((per_user, s, method, spread))
        return {"stub": 1}
    monkeypatch.setattr(h, "_rows", fake)
    d = h.analyse(_frame(), totals=(12, 46), savings=(0.5, 0.0), columns=(("all", 1),), stress_totals=(46,))
    assert calls == [(3, 0.5, "randomization", 0.0), (3, 0.0, "randomization", 0.0), (12, 0.5, "randomization", 0.0), (12, 0.0, "randomization", 0.0),
                     (12, 0.5, "bootstrap", 0.5), (12, 0.5, "randomization", 0.5)]
    assert set(d["columns"]["all"]["stress"]) == {"bootstrap|46", "randomization|46"}


def test_the_width_gate_uses_the_reference_of_the_same_total():
    ref = {("all", 480): 10.0, ("all", 1920): 20.0, ("6_plus_tasks", 480): 30.0, ("6_plus_tasks", 1920): 40.0}
    rows = {f"{t}|0.5": {"coverage": 0.9, "median_half_width": hw} for t, hw in ((480, 13.0), (1920, 26.0))}
    rows.update({f"{t}|0.0": {"lower_above_zero": 0.0} for t in (480, 1920)})
    res = {"columns": {"all": {"rows": rows}, "6_plus_tasks": {"rows": {k: dict(v) for k, v in rows.items()}}}}
    assert h.verdict(res, ref) == {"verdict": "SUPPORTED", "failed_cells": []}
    res["columns"]["all"]["rows"]["1920|0.5"]["median_half_width"] = 26.1
    assert h.verdict(res, ref)["failed_cells"] == ["G3 all 1920"]


@pytest.mark.skipif(not OUT.exists(), reason="the results file is written by the scoring run")
def test_stored_scoring_run_numbers_and_privacy():
    txt = OUT.read_text()
    for bad in ("session_id", "/home", "/tmp", "@", "prompt"):
        assert bad not in txt
    d = json.loads(txt)
    assert d["verdict"] == "SUPPORTED" and d["failed_cells"] == [] and (d["draws"], d["permutations"], d["bootstrap"], d["level"]) == (300, 99, 200, 0.9)
    assert d["columns"]["all"]["users"] == 30 and d["columns"]["6_plus_tasks"]["users"] == 19
    r = d["columns"]["all"]["rows"]
    assert r["480|0.5"]["coverage"] == pytest.approx(0.88, abs=1e-3) and r["1920|0.5"]["coverage"] == pytest.approx(0.8833, abs=1e-3)
    assert r["480|0.0"]["lower_above_zero"] == pytest.approx(0.05, abs=1e-3) and r["1920|0.5"]["median_half_width"] == pytest.approx(15.9, abs=0.1)
    q = d["columns"]["6_plus_tasks"]["rows"]
    assert q["1920|0.5"]["coverage"] == pytest.approx(0.92, abs=1e-3) and q["1920|0.5"]["median_half_width"] == pytest.approx(5.0, abs=0.1)
    st = d["columns"]["all"]["stress"]
    assert st["randomization|480"]["coverage"] == pytest.approx(0.9367, abs=1e-3) and st["bootstrap|480"]["coverage"] == pytest.approx(0.8067, abs=1e-3)
    assert set(st) == {"bootstrap|480", "bootstrap|1920", "randomization|480", "randomization|1920"}
    ref = h.reference_u()
    for name, col in d["columns"].items():
        for total in h.GATED_TOTALS:
            assert col["rows"][f"{total}|0.5"]["median_half_width"] <= h.WIDTH_FACTOR * ref[(name, total)]
