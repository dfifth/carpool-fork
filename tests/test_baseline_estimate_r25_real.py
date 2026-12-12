"""Round 25 post hoc: the range of a holdout on real Carpool-style sessions instead of an injected saving (development, nothing gated)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r25_real as q

OUT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "baseline-estimate-r25-real.json"


class FakeRng:
    def integers(self, lo, hi, size=None):
        return 0 if size is None else np.arange(size) % hi

    def permutation(self, n):
        return np.arange(n)


def _kind():
    return {"fresh": {"a": [{"calls": 2.0, "total": 100.0, "usd": 10.0}, {"calls": 4.0, "total": 300.0, "usd": 30.0}], "b": [{"calls": 6.0, "total": 400.0, "usd": 40.0}]},
            "sessions": [{"tasks": ["a", "b"], "grouped": {"calls": 5.0, "total": 300.0, "usd": 30.0}}, {"tasks": ["a"], "grouped": {"calls": 3.0, "total": 100.0, "usd": 20.0}}]}


def test_constants():
    assert (q.SEED, q.DRAWS_A, q.DRAWS_B, q.TOTALS_A, q.TOTALS_B, q.MIN_SESSIONS) == (25033, 2000, 400, (4, 8, 16, 32, 64, 128, 256), (120, 480, 1920, 7680), 10)
    assert q.CURRENCIES_A == ("calls", "total", "usd") and q.CURRENCIES_B == ("total", "usd") and q.KINDS == ("confirm3", "spread20", "pkgs25")


def test_run_cost_golden():
    c = q.run_cost({"k": 3, "inp": 10, "cw": 20, "cr": 100, "out": 5})
    assert c == {"calls": 3.0, "total": 135.0, "usd": pytest.approx(r13.usd_of(30.0, 100.0, 5.0))}


def test_population_and_session_savings_golden():
    k = _kind()
    assert q.fresh_mean(k, "a", "total") == pytest.approx(200.0)
    # session 1: fresh a + b = 200 + 400 = 600, grouped 300; session 2: fresh a = 200, grouped 100
    assert q.population_saving(k, "total") == pytest.approx(1.0 - 400.0 / 800.0)
    assert list(q.session_savings(k, "total")) == pytest.approx([0.5, 0.5])
    assert q.population_saving(k, "usd") == pytest.approx(1.0 - 50.0 / 80.0)
    assert list(q.session_savings(k, "usd")) == pytest.approx([0.5, 0.0])
    assert q.population_saving(k, "calls") == pytest.approx(1.0 - 8.0 / 12.0)


def test_holdout_draw_split_and_control_sessions():
    k = {"fresh": {"a": [{"calls": 1.0, "total": 100.0, "usd": 1.0}], "b": [{"calls": 1.0, "total": 300.0, "usd": 3.0}]},
         "sessions": [{"tasks": ["a"], "grouped": {"calls": 1.0, "total": 10.0, "usd": 1.0}}, {"tasks": ["b"], "grouped": {"calls": 1.0, "total": 30.0, "usd": 3.0}}]}
    assert q.holdout_draw(FakeRng(), k, 3, "total") == pytest.approx(1.0 - 10.0 / 200.0)        # one treated session (10), two control sessions (100 and 300)
    assert q.holdout_draw(FakeRng(), k, 4, "total") == pytest.approx(1.0 - 20.0 / 200.0)        # two treated sessions (10 and 30)
    const = {"fresh": {"a": [{"calls": 1.0, "total": 100.0, "usd": 1.0}]}, "sessions": [{"tasks": ["a", "a"], "grouped": {"calls": 1.0, "total": 100.0, "usd": 1.0}}]}
    assert q.holdout_draw(np.random.default_rng(1), const, 8, "total") == pytest.approx(0.5)


def test_row_percentiles():
    r = q._row(np.arange(-100.0, 101.0))
    assert r["bias_median"] == 0.0 and r["error_p5"] == pytest.approx(-90.0) and r["error_p95"] == pytest.approx(90.0) and r["u_abs_error_p90"] == pytest.approx(90.0)
    assert q._row(np.array([-50.0] * 10 + [10.0] * 90))["bias_median"] == pytest.approx(10.0)


def test_stored_sessions_and_measured_savings():
    kinds = q.load_kinds()
    assert {fx: len(kinds[fx]["sessions"]) for fx in q.KINDS} == {"confirm3": 34, "spread20": 12, "pkgs25": 6}
    assert {fx: sum(len(v) for v in kinds[fx]["fresh"].values()) for fx in q.KINDS} == {"confirm3": 96, "spread20": 48, "pkgs25": 36}
    got = {fx: {c: round(100 * q.population_saving(kinds[fx], c), 1) for c in q.CURRENCIES_A} for fx in q.KINDS}
    assert got == {"confirm3": {"calls": 21.7, "total": 8.0, "usd": 66.1}, "spread20": {"calls": 2.8, "total": -31.8, "usd": 33.5}, "pkgs25": {"calls": 17.2, "total": -8.2, "usd": 53.5}}


def test_analyse_real_is_deterministic_and_shrinks():
    r = q.analyse_real(draws=60, totals=(4, 64))
    again = q.analyse_real(draws=60, totals=(4, 64))
    assert r == again and r != q.analyse_real(seed=3, draws=60, totals=(4, 64))
    for fx in q.KINDS:
        for cur in q.CURRENCIES_A:
            rows = r[fx]["currencies"][cur]["rows"]
            assert rows["64"]["u_abs_error_p90"] < rows["4"]["u_abs_error_p90"]
    assert r["confirm3"]["currencies"]["usd"]["measured_saving_points"] == pytest.approx(66.1, abs=0.1)
    assert r["confirm3"]["stored_sessions"] == 34 and r["pkgs25"]["fresh_runs"] == 36


def test_hybrid_draw_golden():
    arrays = [np.array([100.0, 200.0, 300.0, 400.0])]
    assert q.hybrid_draw(FakeRng(), arrays, np.array([0.5]), 4) == pytest.approx(1.0 - 75.0 / 350.0)       # treated 100, 200 cost x 0.5; control 300, 400
    assert q.hybrid_draw(FakeRng(), arrays, np.array([0.2]), 3) == pytest.approx(1.0 - 80.0 / 250.0)        # treated 100 x 0.8; control 200, 300
    a2 = [np.array([100.0] * 4), np.array([1000.0] * 4)]
    assert q.hybrid_draw(FakeRng(), a2, np.array([0.3]), 4) == pytest.approx(0.3)                          # the user mix cancels


def test_session_frame_golden():
    t = pd.DataFrame({"user": ["a", "a", "a", "b"], "session_id": ["s1", "s1", "s2", "s3"], "task": [1, 2, 1, 1], "total": [10.0, 30.0, 0.0, 5.0], "usd": [1.0, 3.0, 0.0, 0.5]})
    s = q.session_frame(t).sort_values("session_id").reset_index(drop=True)
    assert list(s["session_id"]) == ["s1", "s3"] and list(s["m"]) == [2, 1]
    assert list(s["total_per_task"]) == [20.0, 5.0] and list(s["usd_per_task"]) == [2.0, 0.5]


def _frame():
    rng = np.random.default_rng(1)
    rows = []
    for u, n in (("a", 30), ("b", 30), ("edge", 10), ("short", 9)):
        for k in range(n):
            m = 1 + k % 8
            rows.append({"user": u, "session_id": f"s{k}", "m": m, "total_per_task": 100.0 * float(np.exp(rng.normal(0, 0.2))), "usd_per_task": 1.0 * float(np.exp(rng.normal(0, 0.2)))})
    return pd.DataFrame(rows)


def test_analyse_hybrid_columns_cutoff_and_cost_column(monkeypatch):
    kinds = q.load_kinds()
    seen = []
    real = q.hybrid_draw
    monkeypatch.setattr(q, "hybrid_draw", lambda rng, arrays, sav, per_user: (seen.append((arrays, per_user)) or real(rng, arrays, sav, per_user)))
    d = _frame()
    r = q.analyse_hybrid(d, kinds, draws=3, totals=(30,), minimum_tasks=(("all", 1), ("6_plus_tasks", 6)))
    assert r["all"]["users"] == 3 and r["6_plus_tasks"]["users"] == 2          # 'edge' has exactly 10 sessions, 'short' 9; sessions of 6 tasks or more: 'a' and 'b' have 9 and 9, 'edge' 3
    assert set(r["all"]["kinds"]) == set(q.KINDS) and set(r["all"]["kinds"]["confirm3"]) == {"total", "usd"}
    first_total = next(a for a, _ in seen)
    assert np.allclose(np.sort(first_total[0]), np.sort(d[d["user"] == "a"]["total_per_task"].values))
    assert any(np.allclose(np.sort(a[0]), np.sort(d[d["user"] == "a"]["usd_per_task"].values)) for a, _ in seen)
    assert r["all"]["kinds"]["confirm3"]["usd"]["rows"]["30"]["bias_median"] == pytest.approx(0.0, abs=15.0)
    per = {p for _, p in seen}
    assert 10 in per and 15 in per                                             # 30 sessions over 3 users, and over 2 users


def test_stored_numbers():
    d = json.loads(OUT.read_text())
    A, B = d["part_a_real_sessions"], d["part_b_real_users_with_measured_savings"]
    assert A["confirm3"]["currencies"]["usd"]["measured_saving_points"] == pytest.approx(66.1, abs=0.1) and A["spread20"]["currencies"]["total"]["measured_saving_points"] == pytest.approx(-31.8, abs=0.1)
    for fx in A:
        for cur in A[fx]["currencies"]:
            us = [A[fx]["currencies"][cur]["rows"][n]["u_abs_error_p90"] for n in ("4", "8", "16", "32", "64", "128", "256")]
            assert all(x > y for x, y in zip(us, us[1:]))                          # the range narrows with every doubling
            assert all(abs(A[fx]["currencies"][cur]["rows"][n]["bias_median"]) < 4.0 for n in A[fx]["currencies"][cur]["rows"])
    r = lambda fx, cur, n: A[fx]["currencies"][cur]["rows"][n]["u_abs_error_p90"]
    assert r("confirm3", "usd", "64") == pytest.approx(5.8, abs=1.0) and r("spread20", "usd", "64") == pytest.approx(8.8, abs=1.5) and r("pkgs25", "usd", "64") == pytest.approx(2.5, abs=0.8)
    assert r("spread20", "total", "64") > 2 * r("spread20", "usd", "64")
    assert B["all"]["users"] == 30 and B["6_plus_tasks"]["users"] == 19
    b = lambda col, fx, cur, n: B[col]["kinds"][fx][cur]["rows"][n]["u_abs_error_p90"]
    assert b("all", "confirm3", "usd", "7680") == pytest.approx(4.2, abs=1.5) and b("all", "spread20", "usd", "480") == pytest.approx(24.2, abs=5)
    assert b("6_plus_tasks", "confirm3", "usd", "480") < b("all", "confirm3", "usd", "480")
    assert b("all", "confirm3", "total", "7680") > 3 * b("all", "confirm3", "usd", "7680")


def test_result_file_holds_aggregates_only():
    txt = OUT.read_text()
    for banned in ("session_id", "/home", "/tmp", "@", "\"task\""):
        assert banned not in txt


class LastRng(FakeRng):
    def integers(self, lo, hi, size=None):
        return hi - 1 if size is None else np.arange(size) % hi


def test_control_session_uses_a_randomly_chosen_fresh_run():
    k = {"fresh": {"a": [{"calls": 1.0, "total": 100.0, "usd": 1.0}, {"calls": 1.0, "total": 300.0, "usd": 3.0}]},
         "sessions": [{"tasks": ["a"], "grouped": {"calls": 1.0, "total": 10.0, "usd": 1.0}}]}
    assert q.holdout_draw(LastRng(), k, 2, "total") == pytest.approx(1.0 - 10.0 / 300.0)         # the last fresh run is the one chosen
    assert q.holdout_draw(FakeRng(), k, 2, "total") == pytest.approx(1.0 - 10.0 / 100.0)         # the first


def test_real_part_errors_are_centred_on_the_measured_saving():
    r = q.analyse_real(draws=60, totals=(64,))
    for fx in q.KINDS:
        for cur in q.CURRENCIES_A:
            assert abs(r[fx]["currencies"][cur]["rows"]["64"]["bias_median"]) < 5.0


def test_hybrid_mean_over_users_truth_and_minimum_per_user(monkeypatch):
    arrays = [np.array([100.0] * 4), np.array([100.0] * 4), np.array([100.0, 100.0, 1000.0, 1000.0])]
    assert q.hybrid_draw(FakeRng(), arrays, np.array([0.3]), 4) == pytest.approx(1.0 - 70.0 / 400.0)      # treated user means 70, 70, 70; control 100, 100, 1000: means, not medians
    kinds = q.load_kinds()
    seen = []
    real = q.hybrid_draw
    monkeypatch.setattr(q, "hybrid_draw", lambda rng, arrays, sav, per_user: (seen.append(per_user) or real(rng, arrays, sav, per_user)))
    r = q.analyse_hybrid(_frame(), kinds, draws=2, totals=(2,), minimum_tasks=(("all", 1),))
    assert set(seen) == {2}                                                                              # 2 sessions over 3 users rounds to 1, never fewer than 2 per user
    sav = q.session_savings(kinds["confirm3"], "usd")
    assert r["all"]["kinds"]["confirm3"]["usd"]["measured_saving_points"] == pytest.approx(100.0 * sav.mean())
    assert abs(sav.mean() - np.median(sav)) > 1e-6
