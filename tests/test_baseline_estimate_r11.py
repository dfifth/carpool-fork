"""Synthetic tests for round 11 (addendum L). No public data is read here."""
from __future__ import annotations

import csv
import itertools
import json
import math
import random
from collections import Counter

import numpy as np
import pytest
from scipy import stats

from bench.optimizer_lab import baseline_estimate_r11 as r11

POLICIES = (1, 2, 3, 4, 6, 12)


# --- helpers -------------------------------------------------------------------------
def make_rows(noise=0.0, seed=0, a=72000.0, b=15000.0, out=45000.0, cr0=3.5e6, cr_slope=8e4):
    """Rows as load_d1 returns them. unc = a + b s (linear in sessions), cr linear in p."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in POLICIES:
        s = 12 // p
        for rep in range(1, 7):
            f = lambda: float(math.exp(rng.normal(0.0, noise))) if noise else 1.0
            unc = (a + b * s) * f()
            o = out * f()
            cr = (cr0 + cr_slope * (p - 1)) * f()
            total = unc + o + cr
            rows.append({"p": p, "rep": rep, "sessions": s, "calls": float(100 - p) * f(),
                         "out": o, "cr": cr, "unc": unc, "total": total,
                         "usd": r11.usd_of(200, o, cr, unc - 200)})
    return rows


def write_d1(path, rows, wrong_cost=True, shuffle_seed=None):
    rows = list(rows)
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(rows)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "tasks_per_session", "replicate", "sessions", "model_calls", "input_tokens",
                    "output_tokens", "cache_write_tokens", "cache_read_tokens", "total_tokens",
                    "modeled_cost_usd", "wall_clock_s", "tests_total", "tests_passed", "tests_failed"])
        for i, r in enumerate(rows):
            inp = 200
            cw = round(r["unc"]) - inp
            o, cr = round(r["out"]), round(r["cr"])
            w.writerow([f"x{i}", r["p"], r["rep"], r["sessions"], round(r["calls"]), inp, o, cw, cr,
                        inp + o + cw + cr, 99.0 if wrong_cost else 0.0, 1, 1, 1, 0])


def write_d2(path, n_cond=7, n_run=5, seed=1):
    rng = np.random.default_rng(seed)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "run", "input_tokens", "cache_read_tokens", "output_tokens", "api_cost_usd",
                    "seconds", "tool_calls", "subagent_tool_calls", "used_subagent", "used_skill",
                    "file_chars", "works", "tools", "subagent_tools"])
        for c in range(n_cond):
            for r in range(1, n_run + 1):
                w.writerow([f"c{c}", r, int(80000 * math.exp(rng.normal(0, .05))), 50000,
                            int(7000 * math.exp(rng.normal(0, .05))), round(0.36 * math.exp(rng.normal(0, .08)), 3),
                            60, 1, 0, "False", "False", 12000, "True", "{}", "{}"])


def series_of(rows, q):
    return r11.by_policy(rows, q)


# --- loading and prices ----------------------------------------------------------------
def test_usd_of_uses_the_corrected_prices():
    assert r11.usd_of(1e6, 0, 0, 0) == pytest.approx(2.0)
    assert r11.usd_of(0, 1e6, 0, 0) == pytest.approx(10.0)
    assert r11.usd_of(0, 0, 1e6, 0) == pytest.approx(0.2)
    assert r11.usd_of(0, 0, 0, 1e6) == pytest.approx(4.0)


def test_load_d1_derives_quantities_and_ignores_the_cost_column(tmp_path):
    p = tmp_path / "d1.csv"
    write_d1(p, make_rows())
    rows = r11.load_d1(p)
    assert len(rows) == 36
    r = rows[0]
    assert r["unc"] == 200 + (round(make_rows()[0]["unc"]) - 200)       # input + cache write
    assert r["total"] == r["unc"] + r["out"] + r["cr"]
    assert r["usd"] == pytest.approx(r11.usd_of(200, r["out"], r["cr"], r["unc"] - 200))
    assert all(x["usd"] < 50 for x in rows)                              # not the 99.0 of the file


def test_load_d1_rejects_an_inconsistent_total(tmp_path):
    p = tmp_path / "d1.csv"
    write_d1(p, make_rows())
    text = p.read_text().splitlines()
    cells = text[1].split(",")
    cells[9] = str(int(cells[9]) + 1)
    text[1] = ",".join(cells)
    p.write_text("\n".join(text) + "\n")
    with pytest.raises(ValueError):
        r11.load_d1(p)


def test_load_d2_total_is_input_plus_output_and_cost_is_the_reported_one(tmp_path):
    p = tmp_path / "d2.csv"
    write_d2(p)
    rows = r11.load_d2(p)
    assert len(rows) == 35
    with open(p, newline="") as fh:
        first = next(csv.DictReader(fh))
    assert rows[0]["total"] == int(first["input_tokens"]) + int(first["output_tokens"])
    assert rows[0]["usd"] == float(first["api_cost_usd"])
    assert rows[0]["out"] == int(first["output_tokens"])


def test_check_design_requires_six_runs_per_policy():
    rows = make_rows()
    r11.check_design(rows)
    with pytest.raises(ValueError):
        r11.check_design([r for r in rows if not (r["p"] == 3 and r["rep"] == 6)])


def test_by_policy_orders_by_replicate_number():
    rows = make_rows(noise=0.1, seed=2)
    shuffled = list(rows)
    random.Random(5).shuffle(shuffled)
    for q in ("usd", "unc"):
        a, b = r11.by_policy(rows, q), r11.by_policy(shuffled, q)
        for p in POLICIES:
            assert np.array_equal(a[p], b[p])
    assert r11.by_policy(rows, "unc")[1][0] == [r for r in rows if r["p"] == 1 and r["rep"] == 1][0]["unc"]


# --- L0 ---------------------------------------------------------------------------------
def rows_with_policy_cost(costs):
    rows = []
    for p in POLICIES:
        for rep in range(1, 7):
            rows.append({"p": p, "rep": rep, "sessions": 12 // p, "usd": costs[p]})
    return rows


def test_l0_tolerance_is_one_cent():
    ok = r11.l0(rows_with_policy_cost({p: c + 0.0099 for p, c in r11.CARD_COST.items()}))
    assert ok["all_ok"]
    bad_costs = dict(r11.CARD_COST)
    bad_costs[6] += 0.0101
    bad = r11.l0(rows_with_policy_cost(bad_costs))
    assert not bad["all_ok"] and not bad["per_policy"]["6"]["ok"]
    assert all(v["ok"] for k, v in bad["per_policy"].items() if k != "6")


# --- L1 ---------------------------------------------------------------------------------
def test_pair_stats_small_example():
    logs, flags = r11.pair_stats(np.array([1.0, 2.0, 4.0]))
    assert sorted(round(x, 9) for x in logs) == sorted(round(x, 9) for x in
                                                       (math.log(2), math.log(4), math.log(2)))
    assert sum(flags) == 3 and len(flags) == 6       # (1,2) (1,4) (2,4) read as savings


def test_pair_stats_boundary_is_inclusive_and_threshold_is_85_percent():
    assert 0.85 * 100.0 == 85.0                      # exact in floating point
    _, flags = r11.pair_stats(np.array([85.0, 100.0]))
    assert flags == [True, False]                    # 85 <= 0.85 * 100 prints a saving
    _, flags = r11.pair_stats(np.array([88.0, 100.0]))
    assert flags == [False, False]                   # 12% lower is not a printed 15% saving
    _, flags = r11.pair_stats(np.array([84.0, 100.0]))
    assert flags == [True, False]


def test_floor_of_identical_values_has_zero_floor_and_no_false_saving():
    res = r11.floor_of({p: np.full(6, 5.0) for p in POLICIES})
    assert res["median_abs_log"] == 0 and res["false_saving_share"] == 0
    assert res["pairs"] == 90 and res["ordered_pairs"] == 180


def test_floor_of_d2_shape_gives_seventy_pairs():
    res = r11.floor_of({c: np.arange(1, 6) * 1.0 for c in "abcdefg"})
    assert res["pairs"] == 70 and res["ordered_pairs"] == 140


def test_floor_median_ratio_error_is_expm1_of_median_log():
    g = {1: np.array([1.0, 1.1, 1.2, 1.0, 1.3, 1.05])}
    res = r11.floor_of(g)
    logs, _ = r11.pair_stats(g[1])
    assert res["median_abs_log"] == pytest.approx(float(np.median(logs)), abs=1e-6)
    assert res["median_ratio_error"] == pytest.approx(math.expm1(float(np.median(logs))), abs=1e-6)


def test_floor_cv_uses_the_sample_standard_deviation():
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    res = r11.floor_of({1: v})
    assert res["by_group"]["1"]["cv"] == pytest.approx(np.std(v, ddof=1) / np.mean(v), abs=1e-6)


def test_l1_verdict_thresholds():
    def d1(med, f_usd, f_tot):
        return {"usd": {"median_abs_log": med, "false_saving_share": f_usd},
                "total": {"median_abs_log": 0.0, "false_saving_share": f_tot}}
    assert r11.l1_verdict(d1(0.13, 0.10, 0.10))["L1a"] == "SUPPORTED"
    assert r11.l1_verdict(d1(0.13, 0.10, 0.10))["L1b"] == "SUPPORTED"
    assert r11.l1_verdict(d1(0.1301, 0.0, 0.0))["L1a"] == "NOT SUPPORTED"
    assert r11.l1_verdict(d1(0.0, 0.1001, 0.0))["L1b"] == "NOT SUPPORTED"
    assert r11.l1_verdict(d1(0.0, 0.0, 0.1001))["L1b"] == "NOT SUPPORTED"    # both quantities must hold


# --- L2 ---------------------------------------------------------------------------------
def test_ratio_range_matches_a_loop_reimplementation():
    base = np.array([10.0, 12.0, 11.0, 13.0, 9.0, 12.5])
    grp = np.array([8.0, 9.0, 7.5, 9.5, 8.5, 8.8])
    rr = r11.ratio_range(base, grp, level=0.90)
    mb, mg = base.mean(), grp.mean()
    vb = (base.std(ddof=1) / mb) ** 2 / 6
    vg = (grp.std(ddof=1) / mg) ** 2 / 6
    df = (vb + vg) ** 2 / (vb ** 2 / 5 + vg ** 2 / 5)
    t = stats.t.ppf(0.95, df)
    se = math.sqrt(vb + vg)
    assert rr["ratio"] == pytest.approx(mg / mb)
    assert rr["lo"] == pytest.approx(math.exp(math.log(mg / mb) - t * se))
    assert rr["hi"] == pytest.approx(math.exp(math.log(mg / mb) + t * se))
    assert rr["saving"] == pytest.approx(1 - mg / mb)
    assert rr["saving_lo"] == pytest.approx(1 - rr["hi"]) and rr["saving_hi"] == pytest.approx(1 - rr["lo"])


def test_ratio_range_level_and_degenerate_case():
    base = np.array([10.0, 12.0, 11.0, 13.0, 9.0, 12.5])
    grp = np.array([8.0, 9.0, 7.5, 9.5, 8.5, 8.8])
    narrow = r11.ratio_range(base, grp, 0.80)
    wide = r11.ratio_range(base, grp, 0.95)
    assert wide["hi"] - wide["lo"] > narrow["hi"] - narrow["lo"]
    flat = r11.ratio_range(np.full(6, 2.0), np.full(6, 1.0))
    assert flat["lo"] == flat["hi"] == pytest.approx(0.5)


def test_l2_flags_a_sign_disagreement_and_a_near_zero_policy():
    rows = make_rows()
    # make policy 12: total tokens up, usd down relative to policy 1, by editing the counters
    for r in rows:
        if r["p"] == 12:
            r["cr"] = r["cr"] * 1.5
            r["unc"] = r["unc"] * 0.1
            r["out"] = r["out"] * 0.5
            r["total"] = r["unc"] + r["out"] + r["cr"]
            r["usd"] = r11.usd_of(0, r["out"], r["cr"], r["unc"])
    res = r11.l2(rows)
    cell = res["12"]
    assert cell["total"]["saving"] < 0 < cell["usd"]["saving"]          # tokens up, dollars down
    assert cell["sign_total_vs_usd_differ"] is True
    flat_reads = r11.l2(make_rows(cr_slope=0.0))["12"]                       # reads do not grow with p
    assert flat_reads["total"]["saving"] > 0 and flat_reads["usd"]["saving"] > 0
    assert flat_reads["sign_total_vs_usd_differ"] is False
    same = make_rows()
    for r in same:
        if r["p"] == 2:
            twin = next(x for x in same if x["p"] == 1 and x["rep"] == r["rep"])
            for q in ("out", "cr", "unc", "total", "usd", "calls"):
                r[q] = twin[q] * 1.01
    z = r11.l2(same)["2"]
    assert z["usd_near_zero"] and z["usd"]["saving"] == pytest.approx(-0.01, abs=1e-6)


# --- L3 ---------------------------------------------------------------------------------
def test_next_policy_is_cyclic():
    assert r11.next_policy(2) == 3 and r11.next_policy(6) == 12 and r11.next_policy(12) == 2


def loop_l3(series):
    errs, p1, p2 = [], [], []
    for g in (2, 3, 4, 6, 12):
        nxt = {2: 3, 3: 4, 4: 6, 6: 12, 12: 2}[g]
        for calib in itertools.combinations(range(6), 3):
            test = [i for i in range(6) if i not in calib]
            kb = sum(series[1][i] for i in calib) / 3.0
            kappa = kb / (sum(series[g][i] for i in calib) / 3.0)
            kappa_n = kb / (sum(series[nxt][i] for i in calib) / 3.0)
            truth = sum(series[1][i] for i in test) / 3.0
            for r in test:
                errs.append(kappa * series[g][r] / truth - 1)
                p1.append(series[g][r] / truth - 1)
                p2.append(kappa_n * series[g][r] / truth - 1)
    return errs, p1, p2


def test_l3_errors_match_a_loop_reimplementation_and_count():
    rows = make_rows(noise=0.15, seed=7)
    for q in ("usd", "unc", "cr"):
        s = series_of(rows, q)
        got = r11.l3_errors(s)
        e, p1, p2 = loop_l3(s)
        assert len(got["e"]) == 300
        assert np.allclose(got["e"], e) and np.allclose(got["placebo1"], p1) and np.allclose(got["placebo2"], p2)
        assert {g: len(v) for g, v in got["by_policy"].items()} == {g: 60 for g in (2, 3, 4, 6, 12)}


def test_l3_calibration_never_contains_the_test_runs_hand_computed_case():
    series = {p: np.full(6, 100.0 if p == 1 else 50.0) for p in POLICIES}
    for g in (2, 3, 4, 6, 12):
        series[g] = np.array([50.0] * 5 + [500.0])
    res = r11.l3_errors(series)
    first = [e for e in res["by_policy"][2]]
    counts = Counter(round(e, 6) for e in first)
    assert counts == {-0.75: 30, 9.0: 10, 0.0: 20}


def test_l3_noise_free_proportional_data_is_exact_and_placebo_is_the_saving():
    series = {1: np.full(6, 100.0)}
    for g in (2, 3, 4, 6, 12):
        series[g] = np.full(6, 50.0)
    res = r11.l3_errors(series)
    assert np.allclose(res["e"], 0.0)
    assert np.allclose(res["placebo1"], -0.5)
    assert np.allclose(res["placebo2"], 0.0)             # next policy has the same ratio


def test_summarize_abs_uses_linear_p90_and_absolute_values():
    s = r11.summarize_abs([-1, 2, -3, 4, -5])
    assert s["median"] == 3 and s["max"] == 5 and s["n"] == 5
    assert s["p90"] == pytest.approx(4.6)                # linear interpolation, not nearest rank
    assert r11.summarize_abs(list(range(0, 11)))["p90"] == pytest.approx(9.0)


def build_scaled(kappa_by_policy, noise, seed):
    """Policy 1 value 100; policy g has 100 / kappa_g; lognormal run noise."""
    rng = np.random.default_rng(seed)
    out = {}
    for p in POLICIES:
        base = 100.0 if p == 1 else 100.0 / kappa_by_policy[p]
        out[p] = np.array([base * math.exp(rng.normal(0, noise)) for _ in range(6)])
    return out


def rows_from_series(per_q):
    rows = []
    for p in POLICIES:
        for i in range(6):
            r = {"p": p, "rep": i + 1, "sessions": 12 // p}
            for q, s in per_q.items():
                r[q] = float(s[p][i])
            rows.append(r)
    return rows


def l3_verdict_for(kappa, noise, seed, q="usd"):
    rows = rows_from_series({q: build_scaled(kappa, noise, seed)})
    # only quantity q is needed
    s = r11.by_policy(rows, q)
    e = r11.l3_errors(s)
    est, pl = r11.summarize_abs(e["e"]), r11.summarize_abs(e["placebo1"])
    lim_med, lim_p90 = r11.L3_LIMITS[q]
    informative = pl["median"] > lim_med
    passes = est["median"] <= lim_med and est["p90"] <= lim_p90
    return est, pl, informative, passes


def test_l3_function_verdicts_informative_supported_and_not_informative():
    ks = {g: 1.3 for g in (2, 3, 4, 6, 12)}
    per_q = {q: build_scaled(ks, 0.03, 3) for q in r11.L3_LIMITS}
    rows = rows_from_series(per_q)
    res = r11.l3(rows)
    assert res["usd"]["verdict"] == "SUPPORTED" and res["usd"]["placebo_informative"]
    # no saving at all: the placebo kappa = 1 is as good as the estimator -> not informative
    flat = {q: build_scaled({g: 1.0 for g in (2, 3, 4, 6, 12)}, 0.03, 3) for q in r11.L3_LIMITS}
    res2 = r11.l3(rows_from_series(flat))
    assert all(v["verdict"] == "NOT INFORMATIVE" for v in res2.values())
    # a real saving buried in large noise: informative but fails
    noisy = {q: build_scaled(ks, 0.35, 4) for q in r11.L3_LIMITS}
    res3 = r11.l3(rows_from_series(noisy))
    assert res3["usd"]["verdict"] == "NOT SUPPORTED" and not res3["usd"]["gate_passes"]


def test_l3_limits_are_the_registered_ones():
    assert r11.L3_LIMITS == {"unc": (0.10, 0.20), "out": (0.15, 0.30), "cr": (0.10, 0.20),
                             "total": (0.10, 0.20), "usd": (0.12, 0.25)}


# --- L4 ---------------------------------------------------------------------------------
def test_fit_launch_ignores_the_baseline_and_the_left_out_policy():
    rows = make_rows()                                   # unc = 72000 + 15000 s exactly
    clean = r11.fit_launch(rows, "unc", 6)
    assert clean[0] == pytest.approx(15000.0) and clean[1] == pytest.approx(72000.0)
    for r in rows:
        if r["p"] == 1:
            r["unc"] = 1e9                               # wild baseline values must not enter the fit
        if r["p"] == 6:
            r["unc"] = -5e8                              # nor the left-out policy
    again = r11.fit_launch(rows, "unc", 6)
    assert again[0] == pytest.approx(15000.0) and again[1] == pytest.approx(72000.0)


def test_l4_noise_free_linear_world_is_exact_and_the_placebo_is_large():
    rows = make_rows()
    res = r11.l4_for(rows, "unc")
    assert res["estimator"]["max"] < 1e-9
    truth = 72000 + 15000 * 12
    expected = [abs((72000 + 15000 * (12 // p)) / truth - 1) for p in (2, 3, 4, 6, 12) for _ in range(6)]
    assert res["placebo_no_launch"]["median"] == pytest.approx(float(np.median(expected)), abs=1e-6)
    assert all(abs(v) > 0 for v in res["slope_by_leave_out"].values())


def test_l4_adds_the_missing_sessions_not_a_constant():
    rows = make_rows()
    pred = {}
    for g in (2, 12):
        slope, _ = r11.fit_launch(rows, "unc", g)
        r = next(x for x in rows if x["p"] == g and x["rep"] == 1)
        pred[g] = r["unc"] + slope * (12 - r["sessions"])
    assert pred[12] == pytest.approx(72000 + 15000 * 12) and pred[2] == pytest.approx(72000 + 15000 * 12)


def test_l4_verdicts():
    rows = make_rows(noise=0.02, seed=1)
    res = r11.l4(rows)
    assert res["verdict"] == "SUPPORTED" and res["placebo_informative"]
    flat = make_rows()
    for r in flat:
        r["unc"] = 150000.0                              # no launch effect: slope 0, placebo = estimator
    assert r11.l4(flat)["verdict"] == "NOT INFORMATIVE"
    noisy = r11.l4(make_rows(noise=0.4, seed=2))
    assert noisy["verdict"] in ("NOT SUPPORTED", "NOT INFORMATIVE")
    assert set(res["reported_not_gated"]) == {"cr", "calls"}


# --- verdict and run ---------------------------------------------------------------------
def v3(usd, total, unc):
    return {"usd": {"verdict": usd}, "total": {"verdict": total}, "unc": {"verdict": unc}}


def test_overall_verdict_table():
    S, N = "SUPPORTED", "NOT SUPPORTED"
    assert r11.overall(v3(S, S, S), {"verdict": S}) == "SUPPORTED AND USABLE ON THIS SUITE"
    assert r11.overall(v3(S, N, S), {"verdict": S}) == "CANDIDATE"       # total fails: not usable
    assert r11.overall(v3(N, N, N), {"verdict": S}) == "CANDIDATE"
    assert r11.overall(v3(N, N, S), {"verdict": N}) == "CANDIDATE"
    assert r11.overall(v3(S, S, N), {"verdict": N}) == "NOT SUPPORTED"
    assert r11.overall(v3(N, N, N), {"verdict": "NOT INFORMATIVE"}) == "NOT SUPPORTED"
    assert r11.overall(v3("NOT INFORMATIVE", S, N), {"verdict": S}) == "CANDIDATE"


def test_run_end_to_end_is_deterministic_and_order_invariant(tmp_path):
    rows = make_rows(noise=0.1, seed=3)
    cost = {p: float(np.mean([r["usd"] for r in rows if r["p"] == p])) for p in POLICIES}
    for p in POLICIES:                                                       # let the L0 card check pass
        r11.CARD_COST[p] = round(cost[p], 2)
    try:
        d2 = tmp_path / "d2.csv"
        write_d2(d2)
        outs = []
        for i, seed in enumerate((None, 11)):
            d1 = tmp_path / f"d1_{i}.csv"
            write_d1(d1, rows, shuffle_seed=seed)
            outs.append(json.dumps(r11.run(d1, d2), sort_keys=True))
        assert outs[0] == outs[1]
        res = json.loads(outs[0])
        assert set(res) >= {"l0", "l1", "l2", "l3", "l4", "verdict", "data"}
        assert res["data"] == {"d1_runs": 36, "d2_runs": 35}
        assert res["l1"]["d1"]["usd"]["pairs"] == 90 and res["l1"]["d2"]["usd"]["pairs"] == 70
    finally:
        r11.CARD_COST.update({1: 2.17, 2: 1.85, 3: 1.62, 4: 1.70, 6: 1.68, 12: 1.78})


def test_run_stops_when_the_cost_check_fails(tmp_path):
    d1, d2 = tmp_path / "d1.csv", tmp_path / "d2.csv"
    write_d1(d1, make_rows())                           # costs far from the card's table
    write_d2(d2)
    res = r11.run(d1, d2)
    assert not res["l0"]["all_ok"]
    assert "l3" not in res and "l4" not in res and res["verdict"] == "NOT SCORED: L0 failed"
    assert "l1" in res and "l2" in res


def test_main_writes_json_without_paths_or_run_ids(tmp_path, monkeypatch):
    d1, d2, out = tmp_path / "d1.csv", tmp_path / "d2.csv", tmp_path / "o.json"
    write_d1(d1, make_rows(noise=0.05, seed=1))
    write_d2(d2)
    monkeypatch.setattr("sys.argv", ["x", "--arsentev", str(d1), "--harness", str(d2), "--out", str(out)])
    r11.main()
    text = out.read_text()
    assert str(tmp_path) not in text and "/tmp" not in text and "/home" not in text
    assert "x0" not in json.loads(text)["data"]
    assert json.loads(text)["verdict"].startswith(("NOT SCORED", "NOT", "CANDIDATE", "SUPPORTED"))


# --- gate boundaries (added after the first mutation check) -------------------------------
def est(med, p90):
    return {"median": med, "p90": p90}


def test_gate_l3_boundaries_and_both_conditions_are_needed():
    g = lambda e, pl: r11.gate_l3(e, pl, 0.12, 0.25)
    assert g(est(0.12, 0.25), est(0.1201, 0))[2] == "SUPPORTED"                  # limits are inclusive
    assert g(est(0.1201, 0.25), est(0.2, 0))[2] == "NOT SUPPORTED"
    assert g(est(0.12, 0.2501), est(0.2, 0))[2] == "NOT SUPPORTED"
    assert g(est(0.20, 0.10), est(0.2, 0))[2] == "NOT SUPPORTED"                 # median fails, p90 passes
    assert g(est(0.05, 0.30), est(0.2, 0))[2] == "NOT SUPPORTED"                 # median passes, p90 fails
    assert g(est(0.05, 0.10), est(0.12, 0))[2] == "NOT INFORMATIVE"              # placebo at the limit
    assert g(est(0.30, 0.90), est(0.12, 0))[2] == "NOT INFORMATIVE"              # even when the gate fails
    assert g(est(0.05, 0.10), est(0.2, 0)) == (True, True, "SUPPORTED")


def test_gate_l4_boundaries_and_both_conditions_are_needed():
    assert r11.gate_l4(est(0.10, 0.20), est(0.25, 0)) == (True, True, "SUPPORTED")
    assert r11.gate_l4(est(0.1001, 0.20), est(0.25, 0))[2] == "NOT SUPPORTED"
    assert r11.gate_l4(est(0.10, 0.2001), est(0.25, 0))[2] == "NOT SUPPORTED"
    assert r11.gate_l4(est(0.30, 0.10), est(0.25, 0))[2] == "NOT SUPPORTED"
    assert r11.gate_l4(est(0.05, 0.30), est(0.25, 0))[2] == "NOT SUPPORTED"
    assert r11.gate_l4(est(0.05, 0.10), est(0.2499, 0))[2] == "NOT INFORMATIVE"    # placebo below 25%
    assert r11.gate_l4(est(0.05, 0.10), est(0.25, 0))[0] is True                   # at 25% it is informative


def test_l3_and_l4_use_the_gate_functions_end_to_end():
    ks = {g: 1.3 for g in (2, 3, 4, 6, 12)}
    rows = rows_from_series({q: build_scaled(ks, 0.03, 3) for q in r11.L3_LIMITS})
    res = r11.l3(rows)
    for q, (lm, lp) in r11.L3_LIMITS.items():
        want = r11.gate_l3(res[q]["estimator"], res[q]["placebo_kappa_1"], lm, lp)
        assert (res[q]["placebo_informative"], res[q]["gate_passes"], res[q]["verdict"]) == want
    r4 = r11.l4(make_rows(noise=0.02, seed=1))
    want4 = r11.gate_l4(r4["unc"]["estimator"], r4["unc"]["placebo_no_launch"])
    assert (r4["placebo_informative"], r4["gate_passes"], r4["verdict"]) == want4


def test_ratio_range_default_level_is_ninety_percent_and_l2_uses_it():
    base = np.array([10.0, 12.0, 11.0, 13.0, 9.0, 12.5])
    grp = np.array([8.0, 9.0, 7.5, 9.5, 8.5, 8.8])
    assert r11.RANGE_LEVEL == 0.90
    default = r11.ratio_range(base, grp)
    explicit = r11.ratio_range(base, grp, level=0.90)
    assert default == explicit
    rows = make_rows(noise=0.1, seed=5)
    cell = r11.l2(rows)["3"]["usd"]
    want = r11.ratio_range(series_of(rows, "usd")[1], series_of(rows, "usd")[3], level=0.90)
    assert cell["lo"] == pytest.approx(want["lo"], abs=1e-6) and cell["hi"] == pytest.approx(want["hi"], abs=1e-6)


def test_l2_a_zero_total_saving_is_not_a_sign_disagreement():
    rows = make_rows()
    for r in rows:
        if r["p"] == 4:
            twin = next(x for x in rows if x["p"] == 1 and x["rep"] == r["rep"])
            r["total"] = twin["total"]                       # total saving exactly zero
            r["usd"] = twin["usd"] * 0.7                     # dollars clearly down
    cell = r11.l2(rows)["4"]
    assert cell["total"]["saving"] == pytest.approx(0.0, abs=1e-9) and cell["usd"]["saving"] > 0.2
    assert cell["sign_total_vs_usd_differ"] is False


def test_l2_near_zero_band_is_two_points():
    def world(factor):
        rows = make_rows()
        for r in rows:
            if r["p"] == 2:
                twin = next(x for x in rows if x["p"] == 1 and x["rep"] == r["rep"])
                r["usd"] = twin["usd"] * factor
        return r11.l2(rows)["2"]
    assert world(0.985)["usd_near_zero"] is True
    assert world(0.97)["usd_near_zero"] is False             # a 3% saving is not near zero
    assert world(1.03)["usd_near_zero"] is False


def test_l4_truth_is_the_mean_of_the_baseline_runs():
    rows = make_rows()
    base = [r for r in rows if r["p"] == 1]
    for r, v in zip(base, (1e5, 2e5, 2e5, 2e5, 2e5, 9e5)):    # mean 2.1e5 differs from the median 2e5
        r["unc"] = v
    truth = float(np.mean([r["unc"] for r in base]))
    res = r11.l4_for(rows, "unc")
    expected = []
    for g in (2, 3, 4, 6, 12):
        slope, _ = r11.fit_launch(rows, "unc", g)
        for r in rows:
            if r["p"] == g:
                expected.append(abs((r["unc"] + slope * (12 - r["sessions"])) / truth - 1))
    assert res["estimator"]["median"] == pytest.approx(round(float(np.median(expected)), 6), abs=1e-6)
    assert res["placebo_no_launch"]["median"] == pytest.approx(
        round(float(np.median([abs(r["unc"] / truth - 1) for r in rows if r["p"] != 1])), 6), abs=1e-6)


# --- report script ---------------------------------------------------------------------
def test_report_prints_the_five_tables_from_a_synthetic_result(tmp_path, capsys, monkeypatch):
    from bench.optimizer_lab import baseline_estimate_r11_report as rep
    rows = make_rows(noise=0.08, seed=9)
    for p in POLICIES:
        r11.CARD_COST[p] = round(float(np.mean([r["usd"] for r in rows if r["p"] == p])), 2)
    try:
        d1, d2, out = tmp_path / "d1.csv", tmp_path / "d2.csv", tmp_path / "o.json"
        write_d1(d1, rows)
        write_d2(d2)
        out.write_text(json.dumps(r11.run(d1, d2)))
    finally:
        r11.CARD_COST.update({1: 2.17, 2: 1.85, 3: 1.62, 4: 1.70, 6: 1.68, 12: 1.78})
    monkeypatch.setattr("sys.argv", ["x", str(out)])
    rep.main()
    text = capsys.readouterr().out
    for tag in ("R11-1", "R11-2", "R11-3", "R11-4", "R11-5"):
        assert tag in text
    assert "L1a" in text and "Overall verdict" in text and "placebo" in text
    assert str(tmp_path) not in text


def test_report_handles_a_result_that_stopped_at_l0(tmp_path, capsys, monkeypatch):
    from bench.optimizer_lab import baseline_estimate_r11_report as rep
    d1, d2, out = tmp_path / "d1.csv", tmp_path / "d2.csv", tmp_path / "o.json"
    write_d1(d1, make_rows())
    write_d2(d2)
    out.write_text(json.dumps(r11.run(d1, d2)))
    monkeypatch.setattr("sys.argv", ["x", str(out)])
    rep.main()
    text = capsys.readouterr().out
    assert "Not scored (L0 failed)" in text and "R11-1" in text
