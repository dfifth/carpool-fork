"""Tests of the round 29 harness (real paired pools, ranges of the average and of one session). Synthetic pools with hand-computed values."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from bench.optimizer_lab import baseline_estimate_r29_real as m
from bench.optimizer_lab import worked_example_r26 as w
from carpool import saving_holdout as sh

STORED = Path(m.RES) / "baseline-estimate-r29-real.json"


def c(calls, total, usd):
    return {"calls": calls, "total": total, "usd": usd}


def pool():
    fresh = {"t1": [c(4, 100, 1.0), c(6, 300, 3.0)], "t2": [c(2, 50, 0.5), c(2, 50, 0.5)], "t3": [c(3, 90, 0.9), c(3, 110, 1.1)]}
    sessions = [{"tasks": ["t1", "t2"], "grouped": c(5, 120, 1.5)}, {"tasks": ["t3"], "grouped": c(2, 40, 0.4)}]
    return {"fresh": fresh, "sessions": sessions}


def test_arrays_are_the_carpool_cost_the_mean_solo_cost_and_the_task_count():
    g, f, mm = m.arrays(pool(), "total")
    assert g.tolist() == [120.0, 40.0] and f.tolist() == [250.0, 100.0] and mm.tolist() == [2.0, 1.0]
    assert m.arrays(pool(), "calls")[1].tolist() == [5 + 2, 3.0]


def test_true_saving_is_one_minus_the_ratio_of_the_mean_costs_per_task():
    # per task: Carpool mean(60, 40) = 50, solo mean(125, 100) = 112.5
    assert m.true_saving([pool()], "total") == pytest.approx(100 * (1 - 50 / 112.5))
    # two users: each mean first, then the mean over users
    p2 = {"fresh": pool()["fresh"], "sessions": [{"tasks": ["t3"], "grouped": c(2, 10, 0.1)}]}
    t = np.mean([50.0, 10.0])
    cc = np.mean([112.5, 100.0])
    assert m.true_saving([pool(), p2], "total") == pytest.approx(100 * (1 - t / cc))


def test_session_savings_are_per_session_in_percent():
    assert m.session_savings(pool(), "total").tolist() == pytest.approx([100 * (1 - 120 / 250), 100 * (1 - 40 / 100)])


def test_demo_pool_uses_judged_turns_and_renames_the_tasks():
    rows = []
    for t, runs in (("a", ((4, 10, 90, 1000, 50), (6, 10, 90, 3000, 150))), ("b", ((2, 0, 100, 400, 100), (2, 0, 100, 600, 100)))):
        for lab, r in zip(("f1", "f2"), runs):
            rows.append({"kind": "fresh", "task": t, "label": lab, "pos": None, "accepted": True, "continues": 0, "k": r[0], "inp": r[1], "cw": r[2], "cr": r[3], "out": r[4]})
    for pos, (t, r) in enumerate((("a", (4, 10, 90, 1000, 50)), ("b", (3, 0, 20, 300, 100))), 1):
        rows.append({"kind": "grouped", "task": t, "label": "session-d1", "pos": pos, "accepted": True, "continues": 0, "k": r[0], "inp": r[1], "cw": r[2], "cr": r[3], "out": r[4]})
    d = m.demo_pool(rows)
    assert sorted(d["fresh"]) == ["demo26:a", "demo26:b"] and len(d["fresh"]["demo26:a"]) == 2
    s = d["sessions"][0]
    assert s["tasks"] == ["demo26:b"] and s["grouped"]["calls"] == 3.0 and s["grouped"]["total"] == 420.0 and set(s["grouped"]) == set(m.CURRENCIES)


def test_the_stored_pools_have_the_registered_sizes():
    pools = m.load_pools()
    assert {k: len(v["sessions"]) for k, v in pools.items()} == {"confirm3": 34, "spread20": 12, "packages": 7}
    assert {len(v) for v in pools["confirm3"]["fresh"].values()} == {4}
    assert {len(v) for v in pools["spread20"]["fresh"].values()} == {2} and {len(v) for v in pools["packages"]["fresh"].values()} == {2}
    assert sum(t.startswith(m.DEMO_PREFIX) for t in pools["packages"]["fresh"]) == 6
    assert all(t.startswith(m.DEMO_PREFIX) for t in pools["packages"]["sessions"][-1]["tasks"]) and len(pools["packages"]["sessions"][-1]["tasks"]) == 5
    assert not any(t.startswith(m.DEMO_PREFIX) for s in pools["packages"]["sessions"][:-1] for t in s["tasks"])


def test_draw_records_follow_the_coin_and_log_counts_only():
    rng = np.random.default_rng(1)
    recs = m.draw_records(rng, [pool()], 40, "salt")
    assert len(recs) == 40 and {r["user"] for r in recs} == {"u0"}
    assert {r["arm"] for r in recs} == {"carpool", "solo"}
    expect = [sh.assign("salt", f"u0:{k}") for k in range(40)]
    assert [r["arm"] == "carpool" for r in recs] == expect
    for r in recs:
        if r["arm"] == "carpool":
            assert (r["calls"], r["uncached"], r["usd"]) in ((5, 120, 1.5), (2, 40, 0.4))
        else:
            assert r["tasks"] in (1, 2) and r["uncached"] >= (90 if r["tasks"] == 1 else 150)
    assert m.draw_records(np.random.default_rng(1), [pool()], 40, "salt") == recs
    three = m.draw_records(np.random.default_rng(2), [pool(), pool(), pool()], 8, "s")
    assert [r["user"] for r in three] == ["u0"] * 8 + ["u1"] * 8 + ["u2"] * 8


def test_a_solo_draw_is_the_sum_of_one_solo_run_per_task():
    p = {"fresh": {"x": [c(2, 10, 0.1)] * 3, "y": [c(3, 20, 0.2)] * 3}, "sessions": [{"tasks": ["x", "y"], "grouped": c(1, 5, 0.05)}]}
    recs = m.draw_records(np.random.default_rng(0), [p], 30, "z")
    solo = [r for r in recs if r["arm"] == "solo"]
    assert solo and all((r["calls"], r["uncached"], r["usd"], r["tasks"]) == (5, 30, pytest.approx(0.3), 2) for r in solo)


def records(tr, co, user=""):
    return [sh.record("carpool", 1, uncached=x, user=user) for x in tr] + [sh.record("solo", 1, uncached=x, user=user) for x in co]


def fieller_by_hand(tr, co, level=0.90):
    tr, co = np.asarray(tr, float), np.asarray(co, float)
    t, cc = tr.mean(), co.mean()
    vt, vc = tr.var(ddof=1) / len(tr), co.var(ddof=1) / len(co)
    q = stats.t.ppf(1 - (1 - level) / 2, min(len(tr), len(co)) - 1)
    r = np.exp(np.linspace(np.log(0.02), np.log(5), 400001))
    inside = (t - r * cc) ** 2 <= q ** 2 * (vt + r ** 2 * vc)
    return 100 * (1 - r[inside].max()), 100 * (1 - r[inside].min())


def test_fieller_matches_a_brute_force_search_of_the_set():
    tr, co = [8, 10, 12, 9, 11], [18, 20, 22, 19, 21]
    out = m.fieller_range(records(tr, co), "total")
    lo, hi = fieller_by_hand(tr, co)
    assert out["saving_pct"] == pytest.approx(50.0)
    assert out["low_pct"] == pytest.approx(lo, abs=0.01) and out["high_pct"] == pytest.approx(hi, abs=0.01)
    assert out["u_pct"] == pytest.approx(max(out["saving_pct"] - out["low_pct"], out["high_pct"] - out["saving_pct"]))


def test_fieller_formula_on_a_small_case():
    out = m.fieller_range(records([8, 10, 12], [18, 20, 22]), "total")
    q = stats.t.ppf(0.95, 2)
    a = 400 - q * q * (4 / 3)
    root = q * math.sqrt((4 / 3) * 400 + (4 / 3) * 100 - q * q * (4 / 3) * (4 / 3))
    assert out["low_pct"] == pytest.approx(100 * (1 - (200 + root) / a)) and out["high_pct"] == pytest.approx(100 * (1 - (200 - root) / a))


def test_fieller_is_unbounded_when_the_solo_arm_is_not_distinguishable_from_zero():
    out = m.fieller_range(records([5, 6, 7], [0.1, 10, 0.2]), "total")
    assert out["low_pct"] == pytest.approx(100 * (1 - 5.0)) and out["high_pct"] == pytest.approx(100 * (1 - 0.02))


def test_fieller_needs_two_sessions_in_each_arm_of_every_user_and_a_solo_cost():
    with pytest.raises(ValueError):
        m.fieller_range(records([8, 10, 12], [18]), "total")
    with pytest.raises(ValueError):
        m.fieller_range(records([8, 10, 12], [18, 20], "a") + records([8], [18, 19, 20], "b"), "total")
    with pytest.raises(ValueError):
        m.fieller_range(records([8, 10], [0, 0]), "total")


def test_fieller_with_two_users_averages_the_users_and_pools_the_degrees_of_freedom():
    a_tr, a_co, b_tr, b_co = [8, 10, 12], [18, 20, 22], [80, 100, 120], [180, 200, 220]
    out = m.fieller_range(records(a_tr, a_co, "a") + records(b_tr, b_co, "b"), "total")
    t, cc = np.mean([10, 100]), np.mean([20, 200])
    vt = (np.var(a_tr, ddof=1) / 3 + np.var(b_tr, ddof=1) / 3) / 4
    vc = (np.var(a_co, ddof=1) / 3 + np.var(b_co, ddof=1) / 3) / 4
    q = stats.t.ppf(0.95, 4)
    a = cc * cc - q * q * vc
    root = q * math.sqrt(vt * cc * cc + vc * t * t - q * q * vt * vc)
    assert out["saving_pct"] == pytest.approx(50.0)
    assert out["low_pct"] == pytest.approx(100 * (1 - (t * cc + root) / a)) and out["high_pct"] == pytest.approx(100 * (1 - (t * cc - root) / a))


def test_fieller_covers_a_saving_that_varies_by_session():
    rng = np.random.default_rng(5)
    hits, n = 0, 400
    for _ in range(n):
        y = rng.lognormal(0.0, 0.6, 60)
        rho = 0.5 * rng.lognormal(-0.5 * 0.5 ** 2, 0.5, 60)       # mean 0.5, varies by session
        truth = 50.0
        out = m.fieller_range(records(y[:30] * rho[:30] * 1.0, y[30:]), "total")
        hits += out["low_pct"] <= truth <= out["high_pct"]
    assert hits / n >= 0.85


def test_the_session_range_is_the_difference_of_the_arm_means_and_variances_of_the_logs():
    tr, co = np.exp([0.0, 1.0, 2.0]), np.exp([0.0, 0.5, 1.0])
    out = m.session_range(records(tr, co), "total")
    mu, sigma = 0.5, math.sqrt(1.0 - 0.25)
    assert out["mu"] == pytest.approx(mu) and out["sigma"] == pytest.approx(sigma) and not out["flat"]
    assert out["low_pct"] == pytest.approx(100 * (1 - math.exp(mu + 1.645 * sigma))) and out["high_pct"] == pytest.approx(100 * (1 - math.exp(mu - 1.645 * sigma)))


def test_the_session_range_is_flat_when_the_carpool_arm_is_not_more_spread_out():
    out = m.session_range(records(np.exp([0.0, 0.1, 0.2]), np.exp([0.0, 1.0, 2.0])), "total")
    assert out["flat"] and out["sigma"] == 0.0 and out["low_pct"] == pytest.approx(out["high_pct"])


def test_the_session_range_needs_one_user_two_sessions_per_arm_and_positive_costs():
    with pytest.raises(ValueError):
        m.session_range(records([1, 2], [3, 4], "a") + records([1, 2], [3, 4], "b"), "total")
    with pytest.raises(ValueError):
        m.session_range(records([1, 2, 3], [4]), "total")
    with pytest.raises(ValueError):
        m.session_range(records([0, 2], [4, 5]), "total")


def test_the_session_range_recovers_a_constant_ratio_and_a_spread():
    rng = np.random.default_rng(3)
    y = rng.lognormal(0.0, 0.7, 4000)
    rho = np.exp(rng.normal(np.log(0.4), 0.3, 4000))
    out = m.session_range(records(y[:2000] * rho[:2000], y[2000:]), "total")
    assert out["mu"] == pytest.approx(math.log(0.4), abs=0.05) and out["sigma"] == pytest.approx(0.3, abs=0.06)


def test_the_oracle_range_uses_the_true_log_ratios():
    p = pool()
    g, f, _ = m.arrays(p, "total")
    lr = np.log(g / f)
    o = m.oracle_range(p, "total")
    assert o["mu"] == pytest.approx(lr.mean()) and o["sigma"] == pytest.approx(lr.std(ddof=1))
    assert o["low_pct"] == pytest.approx(100 * (1 - math.exp(lr.mean() + 1.645 * lr.std(ddof=1))))


def test_share_inside_counts_both_ends():
    assert m.share_inside(np.array([1.0, 2.0, 3.0, 4.0]), 2.0, 3.0) == 0.5


def test_cell_summary_values():
    rows = [(50.0, 40.0, 62.0), (45.0, 41.0, 49.0), (60.0, 52.0, 70.0), (30.0, -5.0, 35.0)]
    s = m.cell_summary(rows, 48.0, 2)
    assert s["draws_used"] == 4 and s["refused"] == 2 and s["coverage"] == 0.5
    assert s["median_u"] == pytest.approx(np.median([12, 4, 10, 35]))
    assert s["error_p90"] == pytest.approx(np.percentile([2, 3, 12, 18], 90)) and s["median_error"] == pytest.approx(np.median([2, -3, 12, -18]))
    assert s["excludes_zero"] == 0.75
    assert m.cell_summary([], 1.0, 5) == {"draws_used": 0, "refused": 5, "coverage": 0.0, "median_u": pytest.approx(float("nan"), nan_ok=True),
                                          "error_p90": pytest.approx(float("nan"), nan_ok=True), "median_error": pytest.approx(float("nan"), nan_ok=True),
                                          "excludes_zero": 0.0}


def test_estimate_refuses_a_draw_a_method_cannot_use():
    rng = np.random.default_rng(0)
    recs = records([8, 10, 12], [18, 20, 22], "a") + records([8, 10], [18], "b")
    assert m.estimate(recs, "total", "fieller", rng) is None            # user b has one solo session
    assert m.estimate(recs, "total", "randomization", rng) is not None
    assert m.estimate(records([8, 10, 12], [18]), "total", "randomization", rng) is None   # one solo session in all
    ok = m.estimate(records([8, 10, 12], [18, 20, 22]), "total", "fieller", rng)
    assert ok[0] == pytest.approx(50.0) and ok[1] < ok[0] < ok[2]


def test_leave_kind_out_uses_the_other_kinds_percentiles():
    pools = {"confirm3": pool(), "spread20": pool(), "packages": pool()}
    out = m.leave_kind_out(pools)
    x = m.session_savings(pool(), "total")
    others = np.concatenate([x, x])
    lo, hi = np.percentile(others, [5, 95])
    assert out["confirm3"]["total"]["low_pct"] == pytest.approx(lo) and out["confirm3"]["total"]["coverage"] == 1.0
    assert set(out) == set(m.KINDS) and set(out["spread20"]) == set(m.CURRENCIES)


def test_t_range_is_the_prediction_range_of_a_new_session():
    x = np.array([10.0, 20.0, 30.0, 40.0])
    lo, hi = m.t_range(x)
    h = stats.t.ppf(0.95, 3) * x.std(ddof=1) * math.sqrt(1.25)
    assert (lo, hi) == (pytest.approx(25 - h), pytest.approx(25 + h))


def test_leave_session_out_scores_each_session_against_the_others():
    p = {"fresh": {f"t{i}": [c(1, 10 * (i + 1), 1.0)] * 2 for i in range(6)},
         "sessions": [{"tasks": [f"t{i}"], "grouped": c(1, 5.0 * (i + 1) + (40 if i == 5 else 0), 0.5)} for i in range(6)]}
    out = m.leave_session_out({"confirm3": p, "spread20": p, "packages": p})
    x = m.session_savings(p, "total")
    inside = [m.t_range(np.delete(x, i))[0] <= x[i] <= m.t_range(np.delete(x, i))[1] for i in range(6)]
    assert out["confirm3"]["total"] == {"coverage": float(np.mean(inside)), "sessions": 6} and not inside[5]


def test_the_example_check_marks_each_range_inside_or_outside():
    pools = m.load_pools()
    ex = m.example_check(pools)
    assert set(ex) == set(m.CURRENCIES)
    assert ex["usd"]["example_pct"] == pytest.approx(65.1636, abs=1e-3) and ex["total"]["example_pct"] == pytest.approx(-53.018, abs=1e-3)
    # the registration said the dollars would be inside this range; the arithmetic was wrong: 65.16 against (43.3, 64.1)
    assert [ex[cur]["t_range_six"]["inside"] for cur in ("usd", "total", "calls")] == [False, False, False]
    for cur in m.CURRENCIES:
        for key in ("t_range_six", "other_kinds", "other_kinds_and_six", "arms_range_six_vs_six"):
            r = ex[cur][key]
            assert r["inside"] == (r["low_pct"] <= ex[cur]["example_pct"] <= r["high_pct"])


def test_diagnostics_hold_the_oracle_range_and_the_independence_correlation():
    d = m.diagnostics({"confirm3": pool(), "spread20": pool(), "packages": pool()})
    cell = d["confirm3"]["total"]
    assert cell["sessions"] == 2 and cell["saving_mean_pct"] == pytest.approx(np.mean(m.session_savings(pool(), "total")))
    assert math.isnan(cell["corr_logcost_logratio"])  # two sessions: no correlation reported


def small_pools():
    return {k: pool() for k in m.KINDS}


def test_analyse_has_every_cell_and_is_reproducible():
    a = m.analyse(small_pools(), seed=5, draws=6, single_totals=(8,), three_totals=(12,), e2_totals=(8,))
    b = m.analyse(small_pools(), seed=5, draws=6, single_totals=(8,), three_totals=(12,), e2_totals=(8,))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)     # NaN-safe: tiny pools give NaN spreads
    assert set(a["e1"]) == set(m.KINDS) | {m.THREE} and set(a["e1"]["confirm3"]["8"]) == set(m.CURRENCIES)
    assert set(a["e1"]["confirm3"]["8"]["usd"]) == set(m.METHODS) and "12" in a["e1"][m.THREE] and "8" in a["e2"]["spread20"]
    assert a["sessions"] == {"confirm3": 2, "spread20": 2, "packages": 2}
    assert a["e1"]["confirm3"]["8"]["usd"]["fieller"]["refused"] + a["e1"]["confirm3"]["8"]["usd"]["fieller"]["draws_used"] == 6
    assert set(a["e3"]) == {"leave_kind_out", "leave_session_out", "example"} and a["truth_pct"]["confirm3"]["total"] == pytest.approx(m.true_saving([pool()], "total"))
    assert a["e2"]["confirm3"]["8"]["total"]["draws_used"] + a["e2"]["confirm3"]["8"]["total"]["refused"] == 6
    c = m.analyse(small_pools(), seed=6, draws=6, single_totals=(8,), three_totals=(12,), e2_totals=(8,))
    assert json.dumps(c, sort_keys=True) != json.dumps(a, sort_keys=True)


def cell(cov=0.9, refused=0, u=10.0, p90=10.0):
    return {"coverage": cov, "refused": refused, "median_u": u, "error_p90": p90}


def fake(cells_override=None, e2_cov=0.9):
    base = {mm: cell() for mm in m.METHODS}
    e1 = {d: {str(t): {cur: {mm: dict(v) for mm, v in base.items()} for cur in m.CURRENCIES} for t in (12, 48, 192)} for d in list(m.KINDS) + [m.THREE]}
    for (d, t, cur, mm), v in (cells_override or {}).items():
        e1[d][str(t)][cur][mm].update(v)
    e2 = {k: {"192": {cur: {"coverage": e2_cov} for cur in m.CURRENCIES}} for k in m.KINDS}
    return {"draws": 300, "e1": e1, "e2": e2}


def test_verdict_passes_when_every_gated_cell_passes():
    v = m.verdict(fake())
    assert all(x["verdict"] == "SUPPORTED" and x["failed_cells"] == [] for x in v["e1"].values()) and v["e2"]["verdict"] == "SUPPORTED"


def test_verdict_flags_g1_coverage_refusals_g2_width_and_g3():
    v = m.verdict(fake({("spread20", 48, "total", "bootstrap"): {"coverage": 0.84},
                        ("confirm3", 192, "usd", "fieller"): {"refused": 31},
                        (m.THREE, 48, "calls", "randomization"): {"median_u": 13.1, "error_p90": 10.0}}, e2_cov=0.79))
    assert v["e1"]["bootstrap"]["failed_cells"] == ["G1 spread20 48 total"]
    assert v["e1"]["fieller"]["failed_cells"] == ["G1 confirm3 192 usd"]
    assert v["e1"]["randomization"]["failed_cells"] == [f"G2 {m.THREE} 48 calls"]
    assert v["e2"]["failed_cells"] == [f"G3 {k} {cur}" for k in m.KINDS for cur in m.CURRENCIES]


def test_verdict_boundaries_are_inclusive_and_the_small_total_is_not_gated():
    v = m.verdict(fake({("confirm3", 48, "usd", "randomization"): {"coverage": 0.85, "refused": 30, "median_u": 13.0, "error_p90": 10.0},
                        ("confirm3", 12, "usd", "randomization"): {"coverage": 0.1}}, e2_cov=0.80))
    assert v["e1"]["randomization"]["failed_cells"] == [] and v["e2"]["verdict"] == "SUPPORTED"


def test_verdict_treats_an_empty_cell_as_a_failure():
    v = m.verdict(fake({("confirm3", 48, "usd", "randomization"): {"coverage": 0.0, "median_u": float("nan"), "error_p90": float("nan")}}))
    assert v["e1"]["randomization"]["failed_cells"] == ["G1 confirm3 48 usd", "G2 confirm3 48 usd"]


# --- tests added after the first injected-fault pass (15 of 69 faults survived) -------------------------------------
def test_a_solo_draw_picks_a_random_run_of_each_task():
    p = {"fresh": {"x": [c(1, 10, 0.1), c(1, 30, 0.3)]}, "sessions": [{"tasks": ["x"], "grouped": c(1, 5, 0.05)}]}
    recs = m.draw_records(np.random.default_rng(4), [p], 200, "pick")
    assert {r["uncached"] for r in recs if r["arm"] == "solo"} == {10, 30}


def test_sessions_are_drawn_at_random_with_replacement():
    p = {"fresh": {t: [c(1, 10, 0.1)] * 2 for t in "xyz"}, "sessions": [{"tasks": list("x"), "grouped": c(1, 1, 0.1)}, {"tasks": list("xy"), "grouped": c(1, 2, 0.2)},
                                                                      {"tasks": list("xyz"), "grouped": c(1, 3, 0.3)}]}
    sizes = [r["tasks"] for r in m.draw_records(np.random.default_rng(4), [p], 60, "r")]
    assert set(sizes) == {1, 2, 3} and any(sizes[i] != sizes[i + 3] for i in range(len(sizes) - 3))   # a cycle through the sessions has period 3


def test_the_coverage_of_a_cell_counts_the_ends():
    assert m.cell_summary([(50.0, 40.0, 60.0)], 60.0, 0)["coverage"] == 1.0 and m.cell_summary([(50.0, 40.0, 60.0)], 40.0, 0)["coverage"] == 1.0
    assert m.cell_summary([(50.0, 40.0, 60.0)], 60.5, 0)["coverage"] == 0.0


def test_estimate_gives_the_bootstrap_its_resamples_and_the_randomization_its_permutations(monkeypatch):
    seen = []

    def fake_est(recs, currency, level, draws, seed, method):
        seen.append((method, draws, level))
        return {"saving_pct": 1.0, "low_pct": 0.0, "high_pct": 2.0}

    monkeypatch.setattr(m.sh, "estimate_saving", fake_est)
    rng = np.random.default_rng(0)
    m.estimate([], "total", "randomization", rng)
    m.estimate([], "total", "bootstrap", rng)
    assert seen == [("randomization", 99, 0.90), ("bootstrap", 200, 0.90)]


def test_a_total_is_split_evenly_between_the_users_with_at_least_two_each(monkeypatch):
    sizes = []
    real_draw = m.draw_records

    def spy(rng, plist, per_user, salt):
        sizes.append((len(plist), per_user))
        return real_draw(rng, plist, per_user, salt)

    monkeypatch.setattr(m, "draw_records", spy)
    m.run_design([pool()] * 3, (12, 2), np.random.default_rng(0), 1)
    m.run_design([pool()], (12,), np.random.default_rng(0), 1)
    assert sizes == [(3, 4), (3, 2), (1, 12)]


def test_refused_draws_are_counted_and_an_empty_cell_has_zero_coverage(monkeypatch):
    real_est = m.estimate
    monkeypatch.setattr(m, "estimate", lambda recs, cur, meth, rng: None if meth == "fieller" else real_est(recs, cur, meth, rng))
    out = m.run_design([pool()], (12,), np.random.default_rng(0), 5)
    cell = out["e1"]["12"]["usd"]["fieller"]
    assert (cell["draws_used"], cell["refused"], cell["coverage"]) == (0, 5, 0.0)
    other = out["e1"]["12"]["usd"]["bootstrap"]
    assert other["draws_used"] + other["refused"] == 5


def test_e2_is_scored_only_at_the_registered_totals_and_reports_flat_draws_and_coverage(monkeypatch):
    out = m.run_design([pool()], (8, 16), np.random.default_rng(0), 3, e2_totals=(8,))
    assert set(out["e2"]) == {"8"} and set(out["e1"]) == {"8", "16"}
    p = {"fresh": {f"t{i}": [c(1, 10, 1.0)] * 2 for i in range(4)}, "sessions": [{"tasks": [f"t{i}"], "grouped": c(1, 5, 0.5 * (i + 1))} for i in range(4)]}
    flat = m.run_design([p], (20,), np.random.default_rng(1), 4, e2_totals=(20,))["e2"]["20"]["usd"]
    assert flat["draws_used"] + flat["refused"] == 4 and flat["draws_used"] > 0
    monkeypatch.setattr(m, "session_range", lambda recs, cur: {"low_pct": -60.0, "high_pct": 60.0, "flat": True, "mu": 0.0, "sigma": 0.0})
    # per-session savings of this pool in usd: 1 - 0.5 (i + 1) / 1.0 = 50, 0, -50, -100 percent
    got = m.run_design([p], (20,), np.random.default_rng(1), 4, e2_totals=(20,))["e2"]["20"]["usd"]
    assert got["coverage"] == 0.75 and got["flat_share"] == 1.0 and got["median_width"] == 120.0 and got["refused"] == 0


def test_leave_kind_out_leaves_the_held_out_kind_out_and_uses_the_5th_and_95th_percentiles():
    def mk(scale):
        return {"fresh": {f"t{i}": [c(1, 100, 1.0)] * 2 for i in range(8)},
                "sessions": [{"tasks": [f"t{i}"], "grouped": c(1, 10.0 * scale * (i + 1), 1.0)} for i in range(8)]}
    pools = {"confirm3": mk(1.0), "spread20": mk(0.5), "packages": mk(0.2)}
    out = m.leave_kind_out(pools)
    others = np.concatenate([m.session_savings(pools["spread20"], "total"), m.session_savings(pools["packages"], "total")])
    lo, hi = np.percentile(others, [5, 95])
    assert out["confirm3"]["total"]["low_pct"] == pytest.approx(lo) and out["confirm3"]["total"]["high_pct"] == pytest.approx(hi)
    held = m.session_savings(pools["confirm3"], "total")
    assert out["confirm3"]["total"]["coverage"] == pytest.approx(float(np.mean((held >= lo) & (held <= hi))))
    assert out["confirm3"]["total"]["coverage"] < 1.0


def test_the_example_check_builds_each_range_from_the_registered_sets():
    pools = m.load_pools()
    ex = m.example_check(pools)
    six = {"fresh": pools["packages"]["fresh"], "sessions": pools["packages"]["sessions"][:-1]}
    for cur in m.CURRENCIES:
        others = np.concatenate([m.session_savings(pools[k], cur) for k in ("confirm3", "spread20")])
        lo, hi = np.percentile(others, [5, 95])
        assert ex[cur]["other_kinds"]["low_pct"] == pytest.approx(lo) and ex[cur]["other_kinds"]["high_pct"] == pytest.approx(hi)
        both = np.concatenate([others, m.session_savings(six, cur)])
        assert ex[cur]["other_kinds_and_six"]["low_pct"] == pytest.approx(np.percentile(both, 5))
        arms = m.session_range(w.holdout_records(six, w.SEED), cur)
        assert ex[cur]["arms_range_six_vs_six"]["low_pct"] == pytest.approx(arms["low_pct"]) and ex[cur]["arms_range_six_vs_six"]["high_pct"] == pytest.approx(arms["high_pct"])


def test_the_diagnostic_correlation_is_between_log_cost_per_task_and_the_log_saving_ratio():
    p = {"fresh": {f"t{i}": [c(1, 10.0 * (i + 2), 1.0)] * 2 for i in range(5)},
         "sessions": [{"tasks": [f"t{j}" for j in range(i % 3 + 1)], "grouped": c(1, 7.0 + 3 * i * i, 1.0)} for i in range(5)]}
    g, f, mm = m.arrays(p, "total")
    expect = float(np.corrcoef(np.log(f / mm), np.log(g / f))[0, 1])
    got = m.diagnostics({"confirm3": p, "spread20": p, "packages": p})["confirm3"]["total"]["corr_logcost_logratio"]
    assert got == pytest.approx(expect) and abs(got - float(np.corrcoef(np.log(f), np.log(g / f))[0, 1])) > 1e-6


def test_the_three_user_design_uses_all_three_kinds_as_users(monkeypatch):
    seen = []

    def stub(plist, totals, rng, draws, e2_totals=()):
        seen.append(len(plist))
        return {"e1": {}, "e2": {}, "truth_pct": {}}

    monkeypatch.setattr(m, "run_design", stub)
    monkeypatch.setattr(m, "example_check", lambda pools: {})
    monkeypatch.setattr(m, "diagnostics", lambda pools: {})
    monkeypatch.setattr(m, "leave_kind_out", lambda pools: {})
    monkeypatch.setattr(m, "leave_session_out", lambda pools: {})
    m.analyse(small_pools(), seed=1, draws=1)
    assert seen == [1, 1, 1, 3]


# --- the stored round ------------------------------------------------------------------------------------------
def test_the_registered_constants():
    assert (m.SEED, m.DRAWS, m.PERMS, m.BOOT, m.LEVEL) == (29001, 300, 99, 200, 0.90)
    assert (m.SINGLE_TOTALS, m.THREE_TOTALS, m.GATED_TOTALS, m.E2_GATED_TOTAL) == ((12, 48, 192), (48, 192), (48, 192), 192)
    assert (m.COVERAGE_FLOOR, m.REFUSED_CEILING, m.WIDTH_FACTOR, m.E2_FLOOR, m.Z90) == (0.85, 0.10, 1.3, 0.80, 1.645)
    assert m.METHODS == ("randomization", "bootstrap", "fieller") and m.KINDS == ("confirm3", "spread20", "packages")


@pytest.mark.skipif(not STORED.exists(), reason="the scoring run has not been stored yet")
def test_the_stored_results_are_complete_and_their_verdict_is_the_one_the_gates_give():
    d = json.loads(STORED.read_text())
    assert d["draws"] == 300 and d["sessions"] == {"confirm3": 34, "spread20": 12, "packages": 7}
    assert set(d["e1"]) == set(m.KINDS) | {m.THREE}
    again = json.loads(json.dumps(m.verdict(d)))        # the stored file is key-sorted, so the order of the failed cells can differ
    for part in (again["e1"], {"e2": again["e2"]}):
        for x in part.values():
            x["failed_cells"].sort()
    stored = json.loads(json.dumps(d["verdict"]))
    for part in (stored["e1"], {"e2": stored["e2"]}):
        for x in part.values():
            x["failed_cells"].sort()
    assert again == stored
    for design, by_total in d["e1"].items():
        assert set(by_total) == ({"12", "48", "192"} if design != m.THREE else {"48", "192"})
        for total in by_total.values():
            for cur in total.values():
                for meth in cur.values():
                    assert meth["draws_used"] + meth["refused"] == 300
    text = STORED.read_text()
    for needle in ("session_id", "/home", "/tmp", "agent-", "transcript", "prompt"):
        assert needle not in text


@pytest.mark.skipif(not STORED.exists(), reason="the scoring run has not been stored yet")
def test_findings_item_19_quotes_the_stored_verdicts_and_gated_numbers():
    d = json.loads(STORED.read_text())
    text = (Path(m.RES).parent / "FINDINGS-baseline-estimate.md").read_text()
    item = next(p for p in text.split("\n") if p.startswith("19. *Whether the range of the average holds"))
    v = d["verdict"]
    assert v["e1"]["randomization"]["verdict"] == "SUPPORTED" and "Randomization **SUPPORTED**" in item
    assert v["e1"]["fieller"]["verdict"] == "SUPPORTED" and "Fieller **SUPPORTED**" in item
    assert v["e1"]["bootstrap"]["verdict"] == "NOT SUPPORTED" and "**NOT SUPPORTED**" in item and len(v["e1"]["bootstrap"]["failed_cells"]) == 3
    assert v["e2"]["verdict"] == "NOT SUPPORTED" and len(v["e2"]["failed_cells"]) == 5 and "5 of 9 gated cells" in item
    cov = [d["e1"][g][t][c]["randomization"]["coverage"] for g in d["e1"] for t in ("48", "192") for c in m.CURRENCIES]
    assert len(cov) == 24 and f"{100 * min(cov):.1f}" in item and f"{100 * max(cov):.1f}" in item
    for g, by in d["e1"].items():
        for t in ("48", "192"):
            for c in m.CURRENCIES:
                assert by[t][c]["randomization"]["refused"] == 0
    for kind in m.KINDS:
        for c in m.CURRENCIES:
            assert f"{100 * d['e2'][kind]['192'][c]['coverage']:.1f}" in item
