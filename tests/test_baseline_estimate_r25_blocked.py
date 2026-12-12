"""Round 25 post hoc: a holdout randomized within each user, pooled over users, on real users' sessions (development, nothing gated)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.optimizer_lab import baseline_estimate_r25_blocked as b
from bench.optimizer_lab.baseline_estimate_r25_pool import saving_error

OUT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "baseline-estimate-r25-blocked.json"


class FakeRng:
    """First `per_user` indices in order, and an identity permutation: the first per_user // 2 sessions are the treated ones."""
    def integers(self, lo, hi, size):
        return np.arange(size) % hi

    def permutation(self, n):
        return np.arange(n)


def _frame(seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for u, level, n, m0 in (("a", 100.0, 30, 1), ("b", 1000.0, 30, 7), ("c", 300.0, 12, 13), ("edge", 50.0, 10, 1), ("short", 50.0, 9, 1)):
        for k in range(n):
            rows.append({"user": u, "session_id": f"s{k}", "m": m0 + k % 3, "per_task": level * float(np.exp(rng.normal(0, 0.2)))})
    return pd.DataFrame(rows)


def test_constants():
    assert (b.SEED, b.DRAWS, b.TRUE_SAVING, b.TOTALS, b.MIN_SESSIONS) == (25032, 1000, 0.5, (60, 120, 240, 480, 960, 1920, 3840, 7680), 10)
    assert b.COLUMNS == (("all", 1), ("6_plus_tasks", 6), ("12_plus_tasks", 12))


def test_blocking_cancels_the_user_mix():
    arrays = [np.full(20, 100.0), np.full(20, 1000.0)]
    for per_user in (2, 3, 4, 7):
        assert b.blocked_draw(np.random.default_rng(1), arrays, per_user) == pytest.approx((0.0, 0.0))


def test_blocked_draw_golden_split_and_saving():
    arrays = [np.array([100.0, 200.0, 300.0, 400.0])]
    mean_err, med_err = b.blocked_draw(FakeRng(), arrays, 4)                    # treated 100, 200 (cost x 0.5); control 300, 400
    assert mean_err == pytest.approx(saving_error(75.0, 350.0)) and med_err == pytest.approx(saving_error(75.0, 350.0))
    mean3, _ = b.blocked_draw(FakeRng(), arrays, 3)                              # three sessions: one treated (100), two control (200, 300)
    assert mean3 == pytest.approx(saving_error(50.0, 250.0))
    m2, _ = b.blocked_draw(FakeRng(), arrays, 4, s=0.2)                          # a different true saving
    assert m2 == pytest.approx(saving_error(0.8 * 150.0, 350.0, 0.2))


def test_mean_is_over_users_and_median_over_pooled_sessions():
    arrays = [np.array([100.0, 100.0, 100.0, 100.0]), np.array([100.0, 100.0, 1000.0, 1000.0])]
    mean_err, med_err = b.blocked_draw(FakeRng(), arrays, 4)
    t_users = [0.5 * 100.0, 0.5 * 100.0]; c_users = [100.0, 1000.0]
    assert mean_err == pytest.approx(saving_error(np.mean(t_users), np.mean(c_users)))
    assert med_err == pytest.approx(saving_error(float(np.median([50.0, 50.0, 50.0, 50.0])), float(np.median([100.0, 100.0, 1000.0, 1000.0]))))


def test_row_percentiles():
    r = b._row(np.arange(-100.0, 101.0))
    assert r["bias_median"] == 0.0 and r["error_p5"] == pytest.approx(-90.0) and r["error_p95"] == pytest.approx(90.0) and r["u_abs_error_p90"] == pytest.approx(90.0)
    r2 = b._row(np.array([-50.0] * 10 + [10.0] * 90))
    assert r2["error_p5"] == pytest.approx(-50.0) and r2["error_p95"] == pytest.approx(10.0) and r2["u_abs_error_p90"] == pytest.approx(np.percentile(np.abs(np.array([-50.0] * 10 + [10.0] * 90)), 90))


def test_analyse_cutoffs_columns_and_shrinkage():
    d = _frame()
    r = b.analyse(d, draws=150, totals=(20, 80, 320))
    assert r["columns"]["all"]["users"] == 4 and r["columns"]["6_plus_tasks"]["users"] == 2 and r["columns"]["12_plus_tasks"]["users"] == 1     # 'edge' has exactly 10, 'short' 9
    rows = r["columns"]["all"]["rows"]
    assert rows["20"]["per_user"] == 5 and rows["320"]["per_user"] == 80 and rows["20"]["total_sessions"] == 20
    assert b.analyse(d, draws=20, totals=(2,))["columns"]["all"]["rows"]["2"]["per_user"] == 2          # never fewer than two sessions per user
    for est in ("mean_based", "median_based"):
        assert rows["320"][est]["u_abs_error_p90"] < rows["20"][est]["u_abs_error_p90"]
        assert abs(rows["320"][est]["bias_median"]) < 3.0
    assert r == b.analyse(d, draws=150, totals=(20, 80, 320)) and r != b.analyse(d, seed=3, draws=150, totals=(20, 80, 320))


def test_stored_numbers():
    d = json.loads(OUT.read_text())
    assert {k: v["users"] for k, v in d["columns"].items()} == {"all": 30, "6_plus_tasks": 19, "12_plus_tasks": 16} and d["draws"] == 1000
    for name, col in d["columns"].items():
        for est in ("mean_based", "median_based"):
            us = [col["rows"][str(t)][est]["u_abs_error_p90"] for t in d["totals"]]
            assert all(x > y for x, y in zip(us, us[1:])) or (est == "mean_based" and name == "all" and us[0] > us[-1])      # no floor: the range keeps narrowing
            assert all(abs(col["rows"][str(t)][est]["bias_median"]) < 2.0 for t in d["totals"])                          # the randomization cancels the user mix
    r = lambda c, t, e: d["columns"][c]["rows"][str(t)][e]["u_abs_error_p90"]
    assert r("all", 3840, "mean_based") == pytest.approx(19.1, abs=3) and r("all", 960, "median_based") == pytest.approx(9.9, abs=2)
    assert r("6_plus_tasks", 960, "mean_based") == pytest.approx(7.1, abs=1.5) and r("12_plus_tasks", 3840, "median_based") == pytest.approx(1.5, abs=1.0)
    assert r("all", 480, "median_based") < r("all", 480, "mean_based")                                                     # the typical session is pinned down faster


def test_result_file_holds_aggregates_only():
    txt = OUT.read_text()
    for banned in ("session_id", "/home", "/tmp", "@"):
        assert banned not in txt


def test_mean_over_three_users_is_a_mean_not_a_median():
    arrays = [np.array([100.0] * 4), np.array([100.0] * 4), np.array([100.0, 100.0, 1000.0, 1000.0])]
    mean_err, _ = b.blocked_draw(FakeRng(), arrays, 4)       # treated user means 50, 50, 50; control user means 100, 100, 1000
    assert mean_err == pytest.approx(saving_error(50.0, 1200.0 / 3))                  # the mean of the user means is 400 (their median would be 100)


def test_analyse_uses_the_cost_per_task(monkeypatch):
    seen = []
    monkeypatch.setattr(b, "blocked_draw", lambda rng, arrays, per_user, s=0.5: (seen.append([a.copy() for a in arrays]) or (0.0, 0.0)))
    d = _frame()
    b.analyse(d, draws=1, totals=(20,), columns=(("all", 1),))
    want = [np.sort(d.loc[d["user"] == u, "per_task"].values) for u in ("a", "b", "c", "edge")]
    assert len(seen[0]) == 4 and all(np.allclose(np.sort(x), y) for x, y in zip(seen[0], want))


def test_row_bias_is_the_median_and_total_rounds_to_nearest():
    assert b._row(np.array([-50.0] * 10 + [10.0] * 90))["bias_median"] == pytest.approx(10.0)
    assert b.analyse(_frame(), draws=10, totals=(22,))["columns"]["all"]["rows"]["22"]["per_user"] == 6       # 22 / 4 users = 5.5 rounds to 6
