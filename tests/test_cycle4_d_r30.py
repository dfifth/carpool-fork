"""Candidate D (round 30, cycle 4): synthetic checks of the re-priced replay, the elasticity, the structural variance and the range."""
import math

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r14 as r14
from bench.optimizer_lab import cycle3_c_r30 as c3
from bench.optimizer_lab import cycle4_d_r30 as c4

LAUNCH = {"W1": 3500.0, "W2": 1000.0, "L1": 17000.0, "L2": 18000.0}


def turn(k, inp=100, cw=900, cr=60000, out=500, task="p_a", carried=0, pos=2):
    return {"kind": "grouped", "task": task, "k": k, "carried": carried, "inp": inp, "cw": cw, "cr": cr, "out": out, "pos": pos}


def test_priced_sums_the_replayed_turns():
    judged = [turn(4), turn(6, out=800)]
    got = c4.priced(judged, LAUNCH, [4.0, 7.5])
    want = [r13.assemble(r14.e8_components(r, LAUNCH, k)) for r, k in zip(judged, [4.0, 7.5])]
    assert got["total"] == pytest.approx(sum(w["total"] for w in want))
    assert got["usd"] == pytest.approx(sum(w["usd"] for w in want))


def test_more_calls_cost_more_and_total_tokens_move_faster_than_dollars():
    judged = [turn(5), turn(5)]
    t = {"judged": judged, "launch": LAUNCH, "k6": np.array([5.0, 5.0])}
    est = c4.estimate(t, f_c=10.0, v_c=0.0, v_s={"total": 0.0, "usd": 0.0})
    assert est["total"]["lambda"] == pytest.approx(1.0)
    assert est["total"]["eps"] > est["usd"]["eps"] > 0
    assert est["total"]["f_d"] == pytest.approx(c4.priced(judged, LAUNCH, [5.0, 5.0])["total"])


def test_the_call_count_is_scaled_to_cs_estimate():
    judged = [turn(4), turn(6)]
    t = {"judged": judged, "launch": LAUNCH, "k6": np.array([4.0, 6.0])}
    est = c4.estimate(t, f_c=12.0, v_c=0.0, v_s={"total": 0.0, "usd": 0.0})
    assert est["usd"]["lambda"] == pytest.approx(1.2)
    assert est["usd"]["f_d"] == pytest.approx(c4.priced(judged, LAUNCH, [4.8, 7.2])["usd"])


def test_the_variance_adds_the_carried_call_error_and_the_structural_error():
    judged = [turn(5)]
    t = {"judged": judged, "launch": LAUNCH, "k6": np.array([5.0])}
    est = c4.estimate(t, f_c=5.0, v_c=0.04, v_s={"total": 0.01, "usd": 0.002})
    for q in c4.CURRENCIES:
        assert est[q]["v_d"] == pytest.approx(est[q]["eps"] ** 2 * 0.04 + {"total": 0.01, "usd": 0.002}[q])


def test_the_elasticity_is_a_central_difference_in_log_lambda():
    judged = [turn(5)]
    t = {"judged": judged, "launch": LAUNCH, "k6": np.array([5.0])}
    est = c4.estimate(t, f_c=5.0, v_c=0.0, v_s={"total": 0.0, "usd": 0.0}, step=0.05)
    up = c4.priced(judged, LAUNCH, [5.0 * math.exp(0.05)])
    dn = c4.priced(judged, LAUNCH, [5.0 * math.exp(-0.05)])
    assert est["usd"]["eps"] == pytest.approx((math.log(up["usd"]) - math.log(dn["usd"])) / 0.1)


def test_structural_variance_uses_true_calls_and_skips_the_held_family():
    judged = [turn(5)]
    star = c4.priced(judged, LAUNCH, [6.0])
    turns = {("a", "s1"): {"family": "a", "judged": judged, "launch": LAUNCH, "k_true": np.array([6.0])},
             ("b", "s2"): {"family": "b", "judged": judged, "launch": LAUNCH, "k_true": np.array([6.0])}}
    sessions = {("a", "s1"): {"f": {q: star[q] * math.e for q in c4.CURRENCIES}},
                ("b", "s2"): {"f": {q: star[q] * math.e ** 3 for q in c4.CURRENCIES}}}
    assert c4.structural_var(sessions, turns, "b") == pytest.approx({"total": 1.0, "usd": 1.0})
    assert c4.structural_var(sessions, turns, "a") == pytest.approx({"total": 9.0, "usd": 9.0})


def fake(n_per_family=3):
    sessions, turns = [], []
    for i, fam in enumerate(c3.FAMILIES * n_per_family):
        judged = [turn(5, task=f"p_{i}_{j}") for j in range(3)]
        f = c4.priced(judged, LAUNCH, [5.5, 5.5, 5.5])
        rep = c4.priced(judged, LAUNCH, [5.0, 5.0, 5.0])
        sessions.append({"family": fam, "session": f"s{i}", "n_j": 3, "g": {"calls": 15.0, "total": f["total"] * 1.4, "usd": f["usd"] * 0.7},
                         "f": {"calls": 16.5, **f}, "f_replay": {"calls": 15.0, **rep}, "h": {"calls": [5.5, 5.4, 5.6]}})
        turns.append({"family": fam, "session": f"s{i}", "judged": judged, "launch": LAUNCH, "k6": np.array([5.0, 5.0, 5.0]),
                      "k_true": np.array([5.5, 5.5, 5.5])})
    logs = {fam: {f"p:{q}": [0.0, 0.3, -0.3] for q in c3.CURRENCIES} for fam in c3.FAMILIES}
    return sessions, logs, turns


def test_scoring_reports_both_currencies_with_consistent_rows():
    sessions, logs, turns = fake()
    res = c4.score(sessions, logs, turns)
    assert res["sessions"] == 12 and set(res["currencies"]) == {"total", "usd"}
    for v in res["currencies"].values():
        assert len(v["rows"]) == 12
        assert v["inside"] == sum(r["inside"] for r in v["rows"])
        for r in v["rows"]:
            assert r["low_pct"] <= r["point_pct"] <= r["high_pct"]
            assert r["inside"] == (r["low_pct"] <= r["truth_pct"] <= r["high_pct"])
    assert res["params"]["pkgs30"]["v_s"]["usd"] == pytest.approx(0.0, abs=1e-20)


def test_scoring_refuses_mismatched_inputs():
    sessions, logs, turns = fake()
    with pytest.raises(ValueError):
        c4.score(sessions, logs, turns[:-1])


def test_the_verdict_uses_the_registered_limits():
    res = {"currencies": {"total": {"coverage": 0.9, "median_half_width": 25.0}, "usd": {"coverage": 0.849, "median_half_width": 5.0}}}
    assert c4.verdict(res) == {"go": ["total"], "failed": ["coverage usd"]}
    res["currencies"]["total"]["median_half_width"] = 25.01
    assert c4.verdict(res)["failed"] == ["coverage usd", "width total"]


def test_registered_constants():
    assert c4.CURRENCIES == ("total", "usd") and c4.STEP == 0.05 and c4.Z == 1.645
    assert c4.LIMITS == {"total": 25.0, "usd": 15.0} and c4.COVERAGE_FLOOR == 0.85


def test_rows_carry_the_measured_truth_and_the_left_out_parameters():
    sessions, logs, turns = fake()
    for fam, shift in zip(c3.FAMILIES, (0.1, 0.5, 0.9, 1.3)):
        logs[fam] = {f"p:{q}": [0.0, shift, -shift] for q in c3.CURRENCIES}
    res = c4.score(sessions, logs, turns)
    by = {(s["family"], s["session"]): s for s in sessions}
    for q in c4.CURRENCIES:
        for r in res["currencies"][q]["rows"]:
            s = by[(r["family"], r["session"])]
            assert r["truth_pct"] == pytest.approx(100 * (1 - s["g"][q] / s["f"][q]))
    for fam in c3.FAMILIES:
        assert res["params"][fam]["calls"] == pytest.approx(c3.params(sessions, logs, fam)["calls"])
        assert res["params"][fam]["calls"]["s0"] != pytest.approx(c3.params(sessions, logs, "none")["calls"]["s0"])


def test_a_session_judges_positions_two_on_with_true_calls_from_the_solo_runs():
    rows = [{"kind": "fresh", "task": "p_a", "k": 4, "label": "f1"}, {"kind": "fresh", "task": "p_a", "k": 6, "label": "f2"},
            {"kind": "fresh", "task": "p_b", "k": 3, "label": "f1"}, {"kind": "fresh", "task": "p_b", "k": 5, "label": "f2"},
            dict(turn(5, task="p_a", pos=1), session="s", cw1=3500, cw2=1000, ctx1=17000, ctx2=18000),
            dict(turn(2, task="p_b", pos=2, carried=1), session="s", cw1=3500, cw2=1000, ctx1=17000, ctx2=18000)]
    [t] = c4.batch_turns("pkgs30", rows)
    assert [r["task"] for r in t["judged"]] == ["p_b"]
    assert list(t["k6"]) == pytest.approx([3.3]) and list(t["k_true"]) == pytest.approx([4.0])
    assert t["launch"] == {"W1": 3500.0, "W2": 1000.0, "L1": 17000.0, "L2": 18000.0}


def test_coverage_at_the_floor_passes():
    res = {"currencies": {"total": {"coverage": 0.85, "median_half_width": 1.0}, "usd": {"coverage": 0.85, "median_half_width": 15.0}}}
    assert c4.verdict(res) == {"go": ["total", "usd"], "failed": []}
