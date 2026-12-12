"""Round 25 post hoc (descriptive only, chosen after the registered result): the functions on constructed rows, and the stored numbers recomputed from
the committed rows."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from _recompute import same

from bench.optimizer_lab import baseline_estimate_r25 as m
from bench.optimizer_lab import baseline_estimate_r25_posthoc as ph
from tests.test_baseline_estimate_r25 import all_rows

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench/optimizer_lab/results"
POSTHOC = RES / "baseline-estimate-r25-posthoc.json"
needs = pytest.mark.skipif(not POSTHOC.exists(), reason="post hoc diagnostics not made yet")


def _norm(x):
    return json.loads(json.dumps(x, sort_keys=True, default=float))


def test_judged_turns_are_positions_2_to_6_and_avoided_is_truth_minus_grouped_calls():
    jt = ph.judged_turns(all_rows(k_fn=lambda lab, pos: 3 + pos % 2))
    assert len(jt) == 30 and {t["pos"] for t in jt} == {2, 3, 4, 5, 6}
    assert all(t["avoided"] == pytest.approx(t["truth"] - t["k"]) for t in jt) and {t["package"] for t in jt} == {"joblib", "jsonschema", "mpmath"}


def test_aggregate_saving_on_constant_rows():
    rows = all_rows(k_fn=lambda lab, pos: 3)          # grouped turns of 3 calls; the fresh runs of a task average 4 to 6
    a = ph.aggregate_saving(rows)
    assert a["turns"] == 30 and a["grouped_calls_mean"] == 3.0 and a["truth_calls_mean"] == pytest.approx(a["avoided_per_turn"] + 3.0)
    assert a["relative_saving"] == pytest.approx(a["avoided_per_turn"] / a["truth_calls_mean"])
    lo, hi = a["avoided_per_turn_interval90_over_sessions"]
    assert lo <= a["avoided_per_turn"] <= hi
    assert sum(v["turns"] for v in a["by_package"].values()) == 30 and a["position_1"]["grouped_calls_mean"] == 3.0
    assert ph.aggregate_saving(rows) == a                 # seeded: the same rows give the same interval


def test_session_spread_sees_the_difference_between_sessions():
    rows = all_rows(k_fn=lambda lab, pos: 2 if lab == "p1a" else 4, fresh_k=lambda t, rep: 5)
    s = ph.session_spread(rows)
    per = s["avoided_per_turn_by_session"]
    assert sorted(per) == list(m.LABELS) and per["p1a"] - per["p1b"] == pytest.approx(2.0)
    assert s["mean"] == pytest.approx(np.mean(list(per.values()))) and s["sd"] == pytest.approx(np.std(list(per.values()), ddof=1))


def test_fresh_noise_counts_identical_pairs_and_the_within_task_spread():
    same = ph.fresh_noise(all_rows(fresh_k=lambda t, rep: 5))
    assert same["identical_pairs"] == same["tasks"] == 18 and same["within_task_sd"] == 0.0 and same["mean_calls"] == 5.0
    apart = ph.fresh_noise(all_rows(fresh_k=lambda t, rep: 4 + 2 * rep))
    assert apart["identical_pairs"] == 0
    assert apart["within_task_sd"] == pytest.approx(np.sqrt(2.0)) and apart["within_task_cv"] == pytest.approx(np.sqrt(2.0) / 5.0)


def test_leave_one_package_out_never_uses_the_held_out_package_for_its_own_constant():
    rows = all_rows(k_fn=lambda lab, pos: 3)
    lo = ph.leave_one_package_out(rows)
    jt = ph.judged_turns(rows)
    for s, v in lo["sessions"].items():
        want = np.mean([t["avoided"] for t in jt if t["package"] != v["package"]])
        assert v["c_from_other_packages"] == pytest.approx(want)
        assert v["LOPO_constant"]["calls_error"] == pytest.approx((3 + want) * 5 / v["truth_calls"] - 1)
        assert v["K0"]["calls_error"] == pytest.approx(15 / v["truth_calls"] - 1)
    assert set(lo["summary"]) == {"K0", "K6", "LOPO_constant"}


def test_launch_passing_sessions_split_on_the_call_2_context():
    rows = all_rows()
    for r in rows:
        if r["kind"] == "grouped" and r["pos"] == 1 and r["session"] == "p3b":
            r["ctx2"] = int(r["ctx2"] * 1.2)
    out = ph.launch_passing_sessions(rows)
    assert out["failing"] == ["p3b"] and out["passing"] == ["p1a", "p1b", "p2a", "p2b", "p3a"]


def test_fresh_launch_noise_is_an_a_a_reading_of_the_registered_tolerances():
    rows = all_rows()
    for r in rows:
        if r["kind"] == "fresh" and r["label"] == "f2" and r["task"] == "mpmath_linalg_a":
            r["ctx2"] = int(r["ctx2"] * 1.10)
        if r["kind"] == "fresh" and r["label"] == "f2" and r["task"] == "mpmath_linalg_b":
            r["ctx1"] = int(r["ctx1"] * 1.02)
            r["cw1"] = int(r["cw1"] * 1.03)
    out = ph.fresh_launch_noise(rows)
    assert out["tasks"] == 18 and out["tolerance"] == {"ctx1": 0.01, "cw1": 0.02, "ctx2": 0.025}
    assert out["tasks_over_tolerance"] == {"ctx1": 1, "cw1": 1, "ctx2": 1}
    assert out["deviation_max"]["ctx2"] == pytest.approx(0.10, abs=1e-3) and out["deviation_max"]["ctx1"] == pytest.approx(0.02, abs=1e-3)
    assert ph.fresh_launch_noise(all_rows())["tasks_over_tolerance"] == {"ctx1": 0, "cw1": 0, "ctx2": 0}


@needs
def test_posthoc_is_recomputed_from_the_repository():
    assert same(_norm(ph.analyse()), json.loads(POSTHOC.read_text()))


@needs
def test_posthoc_states_what_it_is():
    label = json.loads(POSTHOC.read_text())["label"]
    assert "descriptive" in label and "not registered" in label and "leads" in label and "sealed test" in label


@needs
def test_the_numbers_the_findings_text_quotes_from_the_posthoc_file():
    d = json.loads(POSTHOC.read_text())
    a = d["aggregate_saving"]
    assert (a["turns"], round(a["truth_calls_mean"], 2), round(a["grouped_calls_mean"], 2), round(a["avoided_per_turn"], 2), round(a["relative_saving"], 3)) == (30, 5.03, 4.17, 0.87, 0.172)
    assert [round(x, 2) for x in a["avoided_per_turn_interval90_over_sessions"]] == [0.48, 1.30]
    assert {p: round(v["avoided_per_turn"], 2) for p, v in a["by_package"].items()} == {"joblib": 0.85, "jsonschema": 0.65, "mpmath": 1.10}
    s = d["session_spread"]
    assert {k: round(v, 1) for k, v in s["avoided_per_turn_by_session"].items()} == {"p1a": 0.3, "p1b": 1.4, "p2a": 0.4, "p2b": 0.9, "p3a": 0.3, "p3b": 1.9}
    assert round(s["sd"], 2) == 0.67
    n = d["fresh_noise"]
    assert (n["identical_pairs"], n["tasks"], round(n["within_task_cv"], 3)) == (9, 18, 0.115)
    sm = d["leave_one_package_out"]["summary"]
    assert round(sm["LOPO_constant"]["calls_error"]["median_abs"], 3) == 0.117 and round(sm["LOPO_constant"]["calls_error"]["max_abs"], 3) == 0.189
    assert round(sm["K0"]["usd_error"]["median_abs"], 3) == 0.078 and round(sm["K0"]["usd_error"]["max_abs"], 3) == 0.102
    assert round(sm["K6"]["usd_error"]["max_abs"], 3) == 0.119 and round(sm["LOPO_constant"]["usd_error"]["max_abs"], 3) == 0.156
    lp = d["launch_passing_sessions"]
    assert lp["failing"] == ["p1b", "p3b"] and lp["passing"] == ["p1a", "p2a", "p2b", "p3a"]
    assert (round(lp["k6_abs_error"]["median"], 3), round(lp["k6_abs_error"]["max"], 3)) == (0.103, 0.135)
    fl = d["fresh_launch_noise"]
    assert fl["tasks"] == 18 and fl["tasks_over_tolerance"] == {"ctx1": 0, "cw1": 0, "ctx2": 1} and round(fl["deviation_max"]["ctx2"], 3) == 0.077


def test_bootstrap_constants():
    assert (ph.SEED, ph.N_BOOT) == (25026, 5000)


@needs
def test_cross_fixture_saving_is_consistent_and_the_numbers_the_findings_quote():
    c = json.loads(POSTHOC.read_text())["cross_fixture_saving"]
    assert _norm(ph.cross_fixture_saving()) == c
    assert sorted(c["batches"]) == sorted(["A", "B", "C", "D", "r22E1", "r22E2", "r22F", "r23G1", "r23G2", "r23H", "r24L", "r25S"])
    for fx, f in c["fixtures"].items():
        mine = [b for b in c["batches"].values() if b["fixture"] == fx]
        assert f["turns"] == sum(b["turns"] for b in mine) and f["sessions"] == sum(b["sessions"] for b in mine)
        assert f["batch_saving_min"] == min(b["saving"] for b in mine) and f["batch_saving_max"] == max(b["saving"] for b in mine)
        assert f["batch_saving_min"] <= f["pooled_saving"] <= f["batch_saving_max"]
        weights = [b["turns"] * b["fresh_calls_mean"] for b in mine]
        pooled = 1.0 - sum(b["turns"] * b["grouped_calls_mean"] for b in mine) / sum(weights)
        assert f["pooled_saving"] == pytest.approx(pooled)
    fx = c["fixtures"]
    assert {k: (v["turns"], v["sessions"], round(v["pooled_saving"], 3), round(v["session_saving_sd"], 3)) for k, v in fx.items()} == {
        "confirm3": (206, 34, 0.217, 0.129), "spread20": (60, 12, 0.028, 0.105), "pkgs25": (30, 6, 0.172, 0.121)}
    assert (round(fx["spread20"]["batch_saving_min"], 3), round(fx["spread20"]["batch_saving_max"], 3)) == (-0.082, 0.087)
    assert (round(fx["confirm3"]["batch_saving_min"], 3), round(fx["confirm3"]["batch_saving_max"], 3)) == (0.102, 0.330)
    assert round(c["interval90_half_width_at_the_largest_session_sd"], 3) == 0.237


def test_before_first_edit_counts_the_calls_ahead_of_the_first_edit_and_is_undefined_without_one():
    assert ph.before_first_edit(["RS", "R", "E", "T", "O"]) == 2
    assert ph.before_first_edit(["R", "ET", "O"]) == 1 and ph.before_first_edit(["E", "T"]) == 0 and ph.before_first_edit(["B", "RS", "EB"]) == 2
    assert ph.before_first_edit(["R", "S", "T"]) is None and ph.before_first_edit([]) is None     # a run that never calls an edit tool has no orientation phase


@needs
def test_call_composition_is_consistent_and_the_numbers_the_findings_quote():
    o = json.loads(POSTHOC.read_text())["call_composition"]
    assert _norm(ph.call_composition()) == o and sorted(o) == ["confirm3", "pkgs25", "spread20"]
    for v in o.values():
        assert v["saved"]["calls"] == pytest.approx(v["fresh"]["calls"] - v["session_later"]["calls"])
        for k in ph.SIGNATURE_CATEGORIES:
            assert v["saved"]["calls_with_category"][k] == pytest.approx(v["fresh"]["calls_with_category"][k] - v["session_later"]["calls_with_category"][k])
    n = {fx: (v["fresh"]["n"], v["session_first"]["n"], v["session_later"]["n"]) for fx, v in o.items()}
    assert n == {"confirm3": (96, 26, 166), "spread20": (48, 12, 60), "pkgs25": (36, 6, 30)}
    sv = {fx: (round(v["saved"]["calls"], 2), round(v["saved"]["calls_before_first_edit_among_editing_runs"], 2)) for fx, v in o.items()}
    assert sv == {"confirm3": (0.91, 0.75), "spread20": (0.28, 0.20), "pkgs25": (0.83, 0.19)}
    cat = {fx: {k: round(x, 2) for k, x in v["saved"]["calls_with_category"].items() if k in "RBT"} for fx, v in o.items()}
    assert cat == {"confirm3": {"R": 1.26, "T": 0.0, "B": -0.05}, "spread20": {"R": 0.86, "T": -0.02, "B": -0.64}, "pkgs25": {"R": -0.11, "T": 0.16, "B": 0.41}}
    assert (o["pkgs25"]["fresh"]["share_with_edit_call"], o["pkgs25"]["session_later"]["share_with_edit_call"]) == (0.75, 1.0)
    assert (o["spread20"]["fresh"]["share_with_edit_call"], o["spread20"]["session_later"]["share_with_edit_call"]) == (pytest.approx(35 / 48), 0.5)


@needs
def test_holdout_sessions_needed_follows_the_normal_approximation_and_the_stored_spreads():
    h = json.loads(POSTHOC.read_text())["holdout_sessions_needed"]
    c = json.loads(POSTHOC.read_text())["cross_fixture_saving"]["fixtures"]
    assert _norm(ph.holdout_sessions_needed()) == h and h["half_widths"] == [0.05, 0.10] and h["z90"] == 1.645
    for fx, v in h["sessions"].items():
        assert v["session_saving_sd"] == c[fx]["session_saving_sd"]
        assert v["half_width_5_points"] == int(np.ceil((1.645 * v["session_saving_sd"] / 0.05) ** 2))
        assert v["half_width_10_points"] == int(np.ceil((1.645 * v["session_saving_sd"] / 0.10) ** 2))
    assert {fx: (v["half_width_5_points"], v["half_width_10_points"]) for fx, v in h["sessions"].items()} == {"confirm3": (19, 5), "pkgs25": (16, 4), "spread20": (12, 3)}


def _turns(rows):
    """rows: (session, pos, k, t)"""
    return [{"sess": s, "pos": p, "k": float(k), "t": float(t)} for s, p, k, t in rows]


def test_head_start_models_recover_their_own_structure():
    add = _turns([("a", 2, 3, 4), ("a", 3, 5, 6), ("b", 2, 4, 5), ("b", 5, 6, 7)])           # saved exactly 1 call per turn
    p = ph.head_start_fit(add)
    assert p["c"] == pytest.approx(1.0) and p["c_median"] == pytest.approx(1.0) and p["b"] == pytest.approx(0.0, abs=1e-9)
    sess = [r for r in add if r["sess"] == "a"]
    assert ph.head_start_estimate("M0", sess, p) == 8 and ph.head_start_estimate("M1", sess, p) == 10 and ph.head_start_estimate("M5", sess, p) == 10
    assert ph.head_start_estimate("M3", sess, p) == pytest.approx(10) and ph.head_start_estimate("M4", sess, p) == pytest.approx(10)
    prop = _turns([("a", 2, 2, 4), ("a", 3, 3, 6), ("b", 2, 5, 10), ("b", 5, 4, 8)])         # truth = 2 x grouped
    q = ph.head_start_fit(prop)
    assert q["rho"] == pytest.approx(0.5)
    assert ph.head_start_estimate("M2", [r for r in prop if r["sess"] == "a"], q) == pytest.approx(10)
    assert ph.head_start_estimate("M3", [r for r in prop if r["sess"] == "a"], q) == pytest.approx(10)      # saved = k exactly: a = 0, b = 1
    pos = _turns([("a", 2, 3, 6), ("a", 3, 3, 4), ("a", 5, 3, 3), ("b", 2, 3, 6), ("b", 4, 3, 4), ("b", 6, 3, 3)])
    r = ph.head_start_fit(pos)
    assert r["bins"][(2, 2)] == pytest.approx(3.0) and r["bins"][(3, 4)] == pytest.approx(1.0) and r["bins"][(5, 10 ** 6)] == pytest.approx(0.0)
    assert ph.head_start_estimate("M4", [x for x in pos if x["sess"] == "a"], r) == pytest.approx(9 + 4)
    with pytest.raises(ValueError):
        ph.head_start_estimate("M9", sess, p)


def test_makarov_bounds_on_the_share_that_saved():
    assert ph.makarov_share_saved(np.array([5.0, 6.0, 7.0]), np.array([1.0, 2.0, 3.0])) == (1.0, 1.0)      # disjoint marginals: everyone saved
    assert ph.makarov_share_saved(np.array([1.0, 2.0, 3.0]), np.array([5.0, 6.0, 7.0])) == (0.0, 0.0)      # grouped always larger: nobody saved
    assert ph.makarov_share_saved(np.array([2.0, 2.0]), np.array([2.0, 2.0])) == (0.0, 0.0)               # equal constants
    lo, hi = ph.makarov_share_saved(np.array([0.0, 1.0]), np.array([0.0, 1.0]))                           # same marginals: between none and half
    assert (lo, hi) == (0.0, 0.5)
    rng = np.random.default_rng(3)
    for _ in range(30):                                                                                    # any coupling must lie inside the bounds
        a, b = rng.normal(1.0, 1.0, 12), rng.normal(0.0, 1.0, 12)
        lo, hi = ph.makarov_share_saved(a, b)
        for _ in range(20):
            share = float(np.mean(a > rng.permutation(b)))
            assert lo - 1e-12 <= share <= hi + 1e-12
    assert ph.SCREEN_SEED == 25027 and ph.SCREEN_PERMUTATIONS == 200 and ph.SCREEN_METHODS == ("M0", "M1", "M2", "M3", "M4", "M5")


@needs
def test_development_screen_stored_numbers_and_recompute():
    d = json.loads(POSTHOC.read_text())["development_screen"]
    assert same(_norm(ph.development_screen()), d)
    meth, mak, spr = d["methods"], d["makarov"], d["spread"]
    assert {fx: v["sessions"] for fx, v in meth.items()} == {"confirm3": 34, "pkgs25": 6, "spread20": 12}
    med = {fx: {k: round(v[k]["median_abs_error"], 3) for k in ph.SCREEN_METHODS} for fx, v in meth.items()}
    assert med["confirm3"] == {"M0": 0.279, "M1": 0.189, "M2": 0.232, "M3": 0.094, "M4": 0.187, "M5": 0.176}
    assert med["pkgs25"] == {"M0": 0.132, "M1": 0.104, "M2": 0.104, "M3": 0.075, "M4": 0.099, "M5": 0.124}
    assert med["spread20"] == {"M0": 0.080, "M1": 0.122, "M2": 0.246, "M3": 0.319, "M4": 0.122, "M5": 0.122}
    assert round(meth["spread20"]["M0"]["placebo_median_abs_error"], 3) == 0.269 and round(meth["confirm3"]["M3"]["placebo_median_abs_error"], 3) == 0.086
    assert round(meth["spread20"]["M3"]["worst_abs_error"], 3) == 0.551
    assert {fx: round(v["fitted"]["slope_on_own_calls"], 2) for fx, v in meth.items()} == {"confirm3": -0.17, "pkgs25": -0.18, "spread20": -0.77}
    assert {fx: round(v["paired_share_saved"], 2) for fx, v in mak.items()} == {"confirm3": 0.97, "pkgs25": 1.0, "spread20": 0.5}
    assert {fx: (round(v["share_saved_lower"], 2), round(v["share_saved_upper"], 2)) for fx, v in mak.items()} == {"confirm3": (0.94, 0.97), "pkgs25": (0.67, 1.0), "spread20": (0.17, 0.83)}
    assert all(v["share_saved_lower"] - 1e-9 <= v["paired_share_saved"] <= v["share_saved_upper"] + 1e-9 for v in mak.values())
    assert {fx: v["sessions_per_arm_for_10_points_independent_arms"] for fx, v in spr.items()} == {"confirm3": 5, "pkgs25": 10, "spread20": 57}
    assert {fx: round(v["cv_solo_calls_per_turn"], 2) for fx, v in spr.items()} == {"confirm3": 0.04, "pkgs25": 0.14, "spread20": 0.34}
