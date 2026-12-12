"""Round 18 module on synthetic run tables (no HarnessTax row is used): loader, cells, noise measures, session sums, verdicts, privacy."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.optimizer_lab import baseline_estimate_r18 as m


def runs_frame(cells, harness="cc", model="opus55", benchmark="swe", included=1):
    """cells: list of (task, [(calls, unc, cr, out) x 3])."""
    rows = []
    for task, three in cells:
        for r, (k, unc, cr, out) in enumerate(three, start=1):
            rows.append({"benchmark": benchmark, "harness": harness, "model": model, "task": task, "replicate": r, "included": included,
                         "cost_usd": 1.0 + r, "calls": k, "uncached_input": unc, "cache_write": 0.0, "cache_read": cr, "output": out})
    return pd.DataFrame(rows)


def flat(total, k=10):
    return (k, total * 0.1, total * 0.85, total * 0.05)


def test_loader_keeps_included_runs_with_tokens_and_builds_the_quantities():
    d = runs_frame([("a", [flat(100), flat(200), flat(300)])])
    d.loc[0, "included"] = 0
    d.loc[1, "cache_write"] = 20.0
    z = pd.DataFrame([{"benchmark": "swe", "harness": "cc", "model": "opus55", "task": "z", "replicate": 1, "included": 1, "cost_usd": 0.0, "calls": 0,
                       "uncached_input": 0.0, "cache_write": 0.0, "cache_read": 0.0, "output": 0.0}])
    out = m.load(pd.concat([d, z], ignore_index=True))
    assert list(out["replicate"]) == [2, 3]                              # the excluded run and the empty run are gone
    r = out.iloc[0]
    assert r["unc"] == pytest.approx(20.0 + 20.0) and r["total"] == pytest.approx(r["unc"] + r["cr"] + r["out"])
    assert r["usd_fix"] == pytest.approx(4e-6 * (1.25 * r["unc"] + 0.05 * r["cr"] + 5 * r["out"])) and r["recorded"] == 3.0


def test_cells_need_exactly_the_replicates_one_two_three_and_a_scored_benchmark():
    a = runs_frame([("a", [flat(1), flat(2), flat(3)]), ("short", [flat(1), flat(2), flat(3)])])
    a = a[~((a["task"] == "short") & (a["replicate"] == 3))]
    b = runs_frame([("tb4cell", [flat(1), flat(2), flat(3)])], benchmark="tb4")
    dup = runs_frame([("dup", [flat(1), flat(2), flat(3)])])
    dup.loc[2, "replicate"] = 2
    c = m.three_run_cells(m.load(pd.concat([a, b, dup], ignore_index=True)))
    assert list(c["task"]) == ["a"] and c["total"].shape == (1, 3)


def test_leave_one_out_error_has_hand_values():
    y = np.array([[100.0, 200.0, 300.0], [50.0, 50.0, 50.0]])
    e = m.loo_error(y)
    assert e == pytest.approx([1.5, 0.0, 0.5, 0.0, 0.0, 0.0])
    assert m.loo_error(np.array([[0.0, 10.0, 10.0]])) == pytest.approx([0.5, 0.5])   # the run with y = 0 is not scored; each 10 has the other two averaging 5


def test_pair_share_counts_ordered_pairs_below_the_ratio():
    y = np.array([[100.0, 200.0, 300.0]])
    assert m.pair_share(y, 0.85) == pytest.approx(3 / 6)                # (200,100), (300,100), (300,200)
    assert m.pair_share(y, 0.5) == pytest.approx(2 / 6)                 # (200,100) is exactly half and counts, (300,100) too; (300,200) does not
    assert m.pair_share(np.array([[5.0, 5.0, 5.0]]), 0.85) == 0.0


def test_structural_error_is_zero_when_cost_is_proportional_to_calls():
    k = np.array([[3.0, 6.0, 9.0], [10.0, 10.0, 10.0]])
    y = 100.0 * k
    assert m.structural_error(y, k) == pytest.approx(np.zeros(6))
    noisy = y * np.array([[1.0, 1.2, 0.8], [1.0, 1.0, 1.0]])
    e = m.structural_error(noisy, k)
    assert e[1] > 0 and e[4] == pytest.approx(0.0)                       # the second cell has equal calls and equal cost per call
    flat_cost = np.full((1, 3), 500.0)                                   # cost independent of calls: the structure adds error
    assert m.structural_error(flat_cost, np.array([[2.0, 4.0, 8.0]])).min() > 0.2


def test_within_r2_and_icc():
    rng = np.random.default_rng(1)
    k = np.exp(rng.normal(2, 0.5, size=(200, 3)))
    assert m.within_r2(50.0 * k, k) == pytest.approx(1.0)
    assert m.within_r2(np.exp(rng.normal(0, 1, size=(200, 3))), k) < 0.05
    y_between = np.exp(rng.normal(0, 2.0, size=(300, 1)) + 0.05 * rng.normal(size=(300, 3)))
    assert m.icc(y_between) > 0.95
    y_within = np.exp(rng.normal(0, 1.0, size=(300, 3)))
    assert m.icc(y_within) < 0.15


def synthetic_runs(rng, n_tasks=40, sigma=0.3, between=1.5, harness="cc", models=("opus55", "sonnet"), benchmark="swe"):
    rows = []
    for mod in models:
        for t in range(n_tasks):
            base = np.exp(rng.normal(14, between))
            k0 = max(2, int(np.exp(rng.normal(2.5, 0.8))))
            for r in (1, 2, 3):
                noise = np.exp(sigma * rng.normal())
                k = max(1, int(round(k0 * noise)))
                tot = base * noise
                rows.append({"benchmark": benchmark, "harness": harness, "model": mod, "task": f"{benchmark}-task-{t}", "replicate": r, "included": 1,
                             "cost_usd": tot * 1e-6, "calls": k, "uncached_input": tot * 0.05, "cache_write": tot * 0.03, "cache_read": tot * 0.9, "output": tot * 0.02})
    return pd.DataFrame(rows)


def test_noise_block_on_a_known_noise_level():
    rng = np.random.default_rng(2)
    quiet = m.noise_block(m.three_run_cells(m.load(synthetic_runs(rng, 60, 0.05))))
    loud = m.noise_block(m.three_run_cells(m.load(synthetic_runs(rng, 60, 0.6))))
    assert quiet["S1"]["total"]["median"] < 0.12 < 0.35 < loud["S1"]["total"]["median"]
    assert quiet["S2"]["at_0.85"] < 0.03 < 0.2 < loud["S2"]["at_0.85"] and loud["S2"]["at_0.95"] > loud["S2"]["at_0.85"]
    assert loud["S3"]["total"]["median"] < loud["S1"]["total"]["median"]    # the calls carry the noise in this generator
    assert loud["S3_ratio_to_S1"] < 1.0 and 0.8 < loud["S3_within_r2_calls"] <= 1.0
    assert loud["S4"]["sd_cell_mean_log_total"] == pytest.approx(1.5, abs=0.25) and loud["S4"]["icc"] > 0.8
    assert 0 <= loud["S5"]["share_cells_calls_within_20pct"] < quiet["S5"]["share_cells_calls_within_20pct"] <= 1.0
    assert m.noise_block({"total": np.ones((2, 3))}) == {"cells": 2}        # too few cells to say anything


def test_session_sums_average_out_the_noise_with_the_number_of_tasks():
    rng = np.random.default_rng(3)
    cells = m.three_run_cells(m.load(synthetic_runs(rng, 80, 0.5, between=0.5)))
    s = m.sessions(cells, np.random.default_rng(4), draws=600)
    meds = [s[str(k)]["median"] for k in m.M_GRID]
    assert meds == sorted(meds, reverse=True) and meds[0] > 2 * meds[-1] and s["1"]["p90"] > s["1"]["median"]
    assert all(s[str(k)]["draws"] == 600 for k in m.M_GRID)
    calm = m.three_run_cells(m.load(synthetic_runs(rng, 80, 0.0, between=0.5)))
    assert m.sessions(calm, np.random.default_rng(4), draws=100)["6"]["median"] == pytest.approx(0.0, abs=1e-9)


def test_verdicts_follow_their_limits():
    base = {"S1": {"total": {"median": 0.25}}, "S2": {"at_0.85": 0.12}, "S3_ratio_to_S1": 0.4, "S4": {"sd_cell_mean_log_total": 1.2}}
    assert m.verdicts(base) == {"S1": True, "S2": True, "S3": True, "S4": True}
    low = {"S1": {"total": {"median": 0.19}}, "S2": {"at_0.85": 0.09}, "S3_ratio_to_S1": 0.51, "S4": {"sd_cell_mean_log_total": 0.9}}
    assert m.verdicts(low) == {"S1": False, "S2": False, "S3": False, "S4": False}
    edge = {"S1": {"total": {"median": 0.20}}, "S2": {"at_0.85": 0.10}, "S3_ratio_to_S1": 0.5, "S4": {"sd_cell_mean_log_total": 1.0}}
    assert all(m.verdicts(edge).values())                                   # limits are inclusive


def test_score_end_to_end_selects_the_primary_set_and_leaks_no_task_id():
    rng = np.random.default_rng(5)
    runs = pd.concat([synthetic_runs(rng, 30, 0.3, models=m.CLAUDE), synthetic_runs(rng, 30, 0.3, harness="pi", models=("opus55",)),
                      synthetic_runs(rng, 30, 0.3, models=("sol",)), synthetic_runs(rng, 30, 0.3, benchmark="tb2", models=("haiku",))], ignore_index=True)
    res = m._clean(m.score(runs, draws=50))
    assert res["data"]["primary_cells"] == 30 * 5 + 30 and res["data"]["primary_tasks"] == 60 and res["data"]["primary_by_benchmark"] == {"swe": 150, "tb2": 30}
    assert res["secondary"]["pi_claude"]["cells"] == 30 and res["secondary"]["cc_other_models"]["cells"] == 30 and res["secondary"]["codex_claude"] == {"cells": 0}
    assert set(res["verdicts"]) == {"S1", "S2", "S3", "S4"} and set(res["by_model"]) == set(m.CLAUDE)
    text = json.dumps(res)
    assert "task-" not in text and "NaN" not in text and res["registered"]["seed"] == 20264282
    assert json.dumps(res, sort_keys=True) == json.dumps(m._clean(m.score(runs, draws=50)), sort_keys=True)     # reproducible


def test_registered_constants_match_the_plan():
    assert (m.SEED, m.S_DRAWS, m.M_GRID) == (20264282, 2000, (1, 3, 6, 12))
    assert (m.S1_LIMIT, m.S2_LIMIT, m.S2_RATIO, m.S3_RATIO, m.S4_SD, m.S6_LIMIT, m.S5_BAND) == (0.20, 0.10, 0.85, 0.5, 1.0, 0.10, 0.20)
    assert m.CLAUDE == ("opus48", "opus55", "sonnet", "haiku", "fable") and m.OTHER == ("sol", "luna", "kimi") and m.BENCHMARKS == ("swe", "tb2") and m.HARNESS == "cc"
    plan = (Path(__file__).resolve().parents[1] / "bench/optimizer_lab/PLAN-baseline-estimate.md").read_text()
    section = plan[plan.index("## Addendum S (round 18)"):]
    for needle in ("seed 20264282", "at least 0.20", "at least 0.10", "at most 0.85 times", "at most half", "at least 1.0", "{1, 3, 6, 12}", "2,000 random sessions"):
        assert needle in section, needle


def test_icc_has_its_hand_value():
    y = np.exp(np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]))             # MSB = 13.5, MSW = 1.0, so (13.5 - 1) / (13.5 + 2 x 1)
    assert m.icc(y) == pytest.approx(12.5 / 15.5)


def crafted_cells(totals, calls):
    totals, calls = np.array(totals, float), np.array(calls, float)
    n = len(totals)
    return {"total": totals, "unc": totals * 0.1, "cr": totals * 0.85, "out": totals * 0.05, "calls": calls, "usd_fix": totals * 1e-6, "recorded": totals * 1e-6,
            "model": np.array(["opus55"] * n, dtype=object), "benchmark": np.array(["swe"] * n, dtype=object)}


def test_the_call_stability_share_and_the_spread_have_hand_values():
    totals = [[np.e ** j] * 3 for j in range(4)]                         # four cells with no noise: log means 0, 1, 2, 3
    calls = [[10, 10, 10], [10, 12, 14], [10, 15, 20], [8, 8, 8]]        # the third cell's runs are 33% from the mean, the second's 17%
    b = m.noise_block(crafted_cells(totals, calls))
    assert b["S5"]["share_cells_calls_within_20pct"] == pytest.approx(3 / 4)
    assert b["S4"]["sd_cell_mean_log_total"] == pytest.approx(np.sqrt(5 / 3))   # the sample standard deviation (n - 1) of 0, 1, 2, 3
    assert b["S5"]["median_within_cell_cv_calls"] == pytest.approx(np.median([0.0, 2 / 12, 5 / 15, 0.0]))


def test_session_error_for_one_task_matches_the_leave_one_out_error():
    rng = np.random.default_rng(6)
    cells = m.three_run_cells(m.load(synthetic_runs(rng, 80, 0.5, models=("opus55",))))
    s = m.sessions(cells, np.random.default_rng(7), draws=6000)
    assert s["1"]["median"] == pytest.approx(float(np.median(m.loo_error(cells["total"]))), rel=0.08)   # the truth is the mean of the other two runs
    assert s["3"]["median"] < s["1"]["median"]


def test_sessions_use_distinct_cells():
    """Three cells and m = 3: each cell enters once. Two cells are noise-free, so the whole error comes from the third, [1, 1, 100]; a repeated cell would show as zero-error draws."""
    y = np.array([[10.0, 10.0, 10.0], [10.0, 10.0, 10.0], [1.0, 1.0, 100.0]])
    cells = {"total": y, "model": np.array(["opus55"] * 3, dtype=object)}
    s = m.sessions(cells, np.random.default_rng(8), m_grid=(3,), draws=900)
    # run 1 or 2 of the third cell (probability 2/3): 21 against 20 + 50.5; run 3: 120 against 20 + 1
    assert s["3"]["median"] == pytest.approx(abs(21 - 70.5) / 21, abs=1e-9) and s["3"]["draws"] == 900
    assert s["3"]["p90"] == pytest.approx(abs(21 - 70.5) / 21, abs=1e-9)


def test_smallest_m_uses_an_inclusive_limit():
    s6 = {"1": {"median": 0.4}, "3": {"median": 0.22}, "6": {"median": 0.10}, "12": {"median": 0.05}}
    assert m.smallest_m_within(s6) == 6                                  # 0.10 counts
    assert m.smallest_m_within(s6, 0.04) is None and m.smallest_m_within(s6, 0.5) == 1


def test_by_benchmark_blocks_split_the_primary_cells():
    rng = np.random.default_rng(9)
    runs = pd.concat([synthetic_runs(rng, 30, 0.3, models=("opus55",)), synthetic_runs(rng, 20, 0.3, benchmark="tb2", models=("opus55",))], ignore_index=True)
    res = m.score(runs, draws=20)
    assert res["by_benchmark"]["swe"]["cells"] == 30 and res["by_benchmark"]["tb2"]["cells"] == 20
