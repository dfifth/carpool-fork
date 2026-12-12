"""Round 25 post hoc: how far adding public sessions to a holdout goes (development, nothing gated)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.optimizer_lab import baseline_estimate_r25_pool as q

OUT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "baseline-estimate-r25-pool.json"


def _frame(seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for u, level, n in (("a", 100.0, 60), ("b", 100.0, 60), ("c", 100.0, 60), ("heavy", 1000.0, 120), ("edge", 100.0, 40), ("short", 100.0, 10)):
        for k in range(n):
            m = int(rng.integers(1, 15))
            rows.append({"user": u, "session_id": f"s{k}", "m": m, "per_task": level * math.exp(rng.normal(0, 0.2))})
    d = pd.DataFrame(rows)
    d["total"] = d["per_task"] * d["m"]
    return d


def test_constants():
    assert (q.SEED, q.DRAWS, q.TRUE_SAVING, q.OWN_SIZES, q.CONTROL_SIZES, q.OWN_CONTROL_LARGE) == (25031, 200, 0.5, (24, 96, 384), (10, 30, 100, 300, 1000, 3000), 10000)
    assert (q.MIN_SESSIONS, q.LENGTH_BINS, q.POOLED_GRID) == (40, ((1, 1), (2, 3), (4, 9), (10, 10 ** 9)), (96, 384, 1536, 6144))


def test_length_bin_golden():
    assert list(q.length_bin(np.array([1, 2, 3, 4, 9, 10, 1867]))) == [0, 1, 1, 2, 2, 3, 3]


def test_saving_error_golden():
    assert q.saving_error(50.0, 100.0) == pytest.approx(0.0)
    assert q.saving_error(50.0, 200.0) == pytest.approx(25.0)          # a control twice as costly as the user's own work inflates the saving
    assert q.saving_error(50.0, 50.0) == pytest.approx(-50.0)
    assert q.saving_error(30.0, 100.0, 0.5) == pytest.approx(20.0)


def test_poststratified_mean_golden():
    pool, b = np.array([100.0, 100.0, 1000.0]), np.array([0, 0, 1])
    assert q.poststratified_mean(pool, b, np.array([1.0, 0, 0, 0])) == pytest.approx(100.0)
    assert q.poststratified_mean(pool, b, np.array([0.5, 0.5, 0, 0])) == pytest.approx(550.0)
    assert q.poststratified_mean(pool, b, np.array([0.5, 0, 0, 0.5])) == pytest.approx(100.0)       # bin 3 has no pool session: dropped, shares renormalised


def test_draw_errors_golden():
    own, ob = np.full(20, 100.0), np.zeros(20, dtype=int)
    pool, pb = np.full(50, 200.0), np.zeros(50, dtype=int)
    rng = lambda: np.random.default_rng(3)
    assert q.draw_errors(rng(), own, ob, pool, pb, 10, "own", 5, 8) == pytest.approx(np.zeros(8))
    assert q.draw_errors(rng(), own, ob, pool, pb, 10, "pool", 7, 8) == pytest.approx(np.full(8, 25.0))
    assert q.draw_errors(rng(), own, ob, pool, pb, 10, "pool", None, 8) == pytest.approx(np.full(8, 25.0))
    assert q.draw_errors(rng(), own, ob, pool, pb, 10, "matched", None, 8) == pytest.approx(np.full(8, 25.0))
    # matched: the user's sessions all have one task, the pool's one-task sessions cost 100 and its long sessions 1000
    pool2, pb2 = np.array([100.0, 100.0, 1000.0, 1000.0]), np.array([0, 0, 3, 3])
    assert q.draw_errors(rng(), own, ob, pool2, pb2, 10, "matched", None, 4) == pytest.approx(np.zeros(4))
    assert q.draw_errors(rng(), own, ob, pool2, pb2, 10, "pool", None, 4) == pytest.approx(np.full(4, 100.0 * (1 - 50.0 / 550.0) - 50.0))
    # sampling without replacement: drawing the whole pool gives its exact mean every time
    pool3 = np.array([100.0, 200.0, 300.0, 400.0, 500.0]); pb3 = np.zeros(5, dtype=int)
    e = q.draw_errors(rng(), own, ob, pool3, pb3, 10, "pool", 5, 6)
    assert e == pytest.approx(np.full(6, q.saving_error(50.0, 300.0)))


def test_draw_errors_are_deterministic_and_random_under_resampling():
    o = np.random.default_rng(1).lognormal(0, 1, 40); ob = np.zeros(40, dtype=int)
    p = np.random.default_rng(2).lognormal(0, 1, 300); pb = np.zeros(300, dtype=int)
    a = q.draw_errors(np.random.default_rng(5), o, ob, p, pb, 12, "own", 12, 50)
    assert (a == q.draw_errors(np.random.default_rng(5), o, ob, p, pb, 12, "own", 12, 50)).all() and a.std() > 0


def test_analyse_shapes_cutoff_and_the_floor_of_a_pooled_control():
    d = _frame()
    r = q.analyse(d, draws=40, own_sizes=(24, 96), control_sizes=(10, 30), pooled_grid=(96, 384))
    assert r["users"] == 5 and r["pool_sessions_all_users"] == len(d)          # 'short' (10 sessions) is not a focal user; 'edge' has exactly 40, which counts
    assert set(r["own_control"]["24"]) == {"10", "30", "10000"} and set(r["pooled_control"]["24"]) == {"10", "30", "all"}
    own, pool = r["own_control"], r["pooled_control"]
    assert abs(own["96"]["10000"]["bias_median_over_users"]) < 3.0               # own control: no systematic error
    assert own["96"]["10000"]["abs_error_p90"] < own["96"]["10"]["abs_error_p90"]
    assert own["96"]["10000"]["abs_error_p90"] < own["24"]["10000"]["abs_error_p90"]                 # the floor is the size of the treated arm
    assert 25.0 < pool["96"]["all"]["bias_median_over_users"] < 45.0             # the heavy user lifts the pool mean (per-task cost): the saving is over-stated
    assert pool["96"]["all"]["sd_median_over_users"] < pool["96"]["10"]["sd_median_over_users"]       # more public sessions: less noise
    assert pool["96"]["all"]["abs_error_p90"] > 5 * own["96"]["10000"]["abs_error_p90"]               # ... but the offset stays
    assert r["pooled_control_matched_on_task_count"]["96"]["bias_median_over_users"] > 10.0
    assert r == q.analyse(d, draws=40, own_sizes=(24, 96), control_sizes=(10, 30), pooled_grid=(96, 384))
    assert r != q.analyse(d, seed=3, draws=40, own_sizes=(24, 96), control_sizes=(10, 30), pooled_grid=(96, 384))
    ph = r["population_holdout"]
    assert ph["384"]["mean_based"] < ph["96"]["mean_based"] and ph["96"]["mean_based_times_sqrt_n"] == pytest.approx(ph["96"]["mean_based"] * 96 ** 0.5)


def test_stored_numbers():
    d = json.loads(OUT.read_text())
    assert d["users"] == 20 and d["pool_sessions_all_users"] == 5293 and d["true_saving"] == 0.5
    for n, floor in (("24", 25.6), ("96", 13.4), ("384", 7.0)):
        assert d["own_control"][n]["10000"]["abs_error_p90"] == pytest.approx(floor, abs=1.5)         # own control: the treated arm sets the floor
        assert abs(d["own_control"][n]["10000"]["bias_median_over_users"]) < 1.0
    for n in ("24", "96", "384"):
        a, p = d["pooled_control"][n]["all"], d["pooled_control"][n]["3000"]
        assert 24 < a["bias_median_over_users"] < 30 and 40 < a["abs_error_p90"] < 49 and p["abs_error_p90"] == pytest.approx(a["abs_error_p90"], abs=3)
        assert d["pooled_control_matched_on_task_count"][n]["bias_median_over_users"] == pytest.approx(a["bias_median_over_users"], abs=2.5)
    assert d["pooled_control"]["384"]["all"]["sd_median_over_users"] < 2.0
    ph = d["population_holdout"]
    assert [round(ph[n]["mean_based"], 2) for n in ("96", "384", "1536", "6144")] == pytest.approx([1.14, 0.78, 0.51, 0.26], abs=0.04)
    assert ph["6144"]["mean_based_times_sqrt_n"] == pytest.approx(ph["1536"]["mean_based_times_sqrt_n"], rel=0.1)       # 1/sqrt(N) from about 1,500 sessions on


def test_result_file_holds_aggregates_only():
    txt = OUT.read_text()
    for banned in ("session_id", "/home", "/tmp", "@"):
        assert banned not in txt


def test_treated_cost_factor_uses_the_given_saving():
    own, ob = np.full(20, 100.0), np.zeros(20, dtype=int)
    e = q.draw_errors(np.random.default_rng(3), own, ob, own.copy(), ob.copy(), 10, "pool", None, 4, s=0.2)
    assert e == pytest.approx(np.zeros(4))                                      # treated cost 80, control 100: the printed saving is the true 20%


def test_summary_uses_medians_over_users_and_absolute_errors():
    per_user = [np.array([-10.0, -10.0]), np.array([-20.0, -20.0]), np.array([-60.0, 0.0])]
    s = q._summary(per_user)
    assert s["bias_median_over_users"] == pytest.approx(-20.0) and s["sd_median_over_users"] == pytest.approx(0.0)        # sds 0, 0, 30: the median is 0, the mean would be 10
    assert s["abs_error_p90"] == pytest.approx(float(np.percentile(np.abs(np.concatenate(per_user)), 90)))


def test_control_size_above_the_pool_is_capped_at_the_pool():
    d = _frame()
    r = q.analyse(d, draws=40, own_sizes=(24,), control_sizes=(3000,), pooled_grid=(96,))
    assert r["pooled_control"]["24"]["3000"]["bias_median_over_users"] == pytest.approx(r["pooled_control"]["24"]["all"]["bias_median_over_users"], abs=2.0)


def test_population_holdout_is_sized_on_the_cost_per_task(monkeypatch):
    seen = []
    monkeypatch.setattr(q.est, "half_widths", lambda y, n, rng, draws=0, **k: (seen.append(np.array(y)) or (0.1, 0.1)))
    d = _frame()
    q.analyse(d, draws=5, own_sizes=(24,), control_sizes=(10,), pooled_grid=(96,))
    assert np.allclose(np.sort(seen[0]), np.sort(d["per_task"].values))
