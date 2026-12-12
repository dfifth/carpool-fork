"""Candidate E (cycle 5): synthetic checks of the history parts, the solo-run pricing, the call scaling, the variance and the verdict."""
import math

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r14 as r14
from bench.optimizer_lab import cycle3_c_r30 as c3
from bench.optimizer_lab import cycle5_e_r31 as c5

LAUNCH = {"W1": 3500.0, "W2": 1100.0, "L1": 17000.0, "L2": 18100.0}


def fresh(task, label, k, inp=10, cw=5600, out=800):
    return {"kind": "fresh", "task": task, "label": label, "k": k, "inp": inp, "cw": cw, "cr": 20000 * k, "out": out, "cw1": 3500, "cw2": 1100,
            "ctx1": 17000, "ctx2": 18100, "session": None, "pos": None}


def grouped(task, session, pos, k, carried=0):
    return {"kind": "grouped", "task": task, "session": session, "pos": pos, "k": k, "carried": carried, "inp": 10, "cw": 3000, "cr": 40000 * k,
            "out": 600, "cw1": 3500, "cw2": 1100, "ctx1": 17000, "ctx2": 18100, "label": f"session-{session}"}


def test_history_parts_use_f1_runs_of_the_package_outside_the_judged_tasks():
    rows = [fresh("p_a", "f1", 4, cw=5600), fresh("p_a", "f2", 9, cw=9000), fresh("p_b", "f1", 5, cw=6600, out=1000),
            fresh("p_c", "f1", 3, cw=9999), fresh("q_z", "f1", 2, cw=20000), grouped("p_a", "s", 1, 3)]
    parts = c5.history_parts(rows, {"p_c"}, "p")
    nl = [10 + 5600 - 4600, 10 + 6600 - 4600]
    assert parts["n"] == 2 and parts["u"] == pytest.approx(np.mean(nl)) and parts["o"] == pytest.approx(900.0)
    assert parts["gamma"] == pytest.approx(np.mean([nl[0] / 4, nl[1] / 5]))
    with pytest.raises(ValueError):
        c5.history_parts(rows, {"p_a", "p_b", "p_c"}, "p")
    three = rows + [fresh("p_d", "f1", 4, out=4000)]
    assert c5.history_parts(three, {"p_c"}, "p")["o"] == pytest.approx((800 + 1000 + 4000) / 3)


def test_a_solo_run_is_priced_from_the_launch_the_history_and_the_call_count():
    parts = {"u": 1000.0, "o": 800.0, "gamma": 250.0}
    got = c5.priced(LAUNCH, parts, [4.0, 5.5])
    want = [r13.assemble({"unc": 3500 + 1100 + 1000, "cr": r14.fresh_cr(k, 17000, 3500, 18100, 250.0), "out": 800}) for k in (4.0, 5.5)]
    assert got["usd"] == pytest.approx(sum(w["usd"] for w in want)) and got["total"] == pytest.approx(sum(w["total"] for w in want))


def session(k6=(4.0, 4.0), f_scale=1.0):
    parts = {"u": 1000.0, "o": 800.0, "gamma": 250.0}
    true_k = np.array([5.0, 5.0])
    f = {q: v * f_scale for q, v in c5.priced(LAUNCH, parts, true_k).items()}
    return {"session": "s", "package": "p", "launch": LAUNCH, "k6": np.array(k6), "k_true": true_k, "parts": parts,
            "g": {"total": f["total"] * 1.5, "usd": f["usd"] * 0.7}, "f": f, "n_j": 2, "h_calls": [5.0, 5.0, 5.0], "f_replay_calls": float(sum(k6))}


def test_structural_variance_is_the_mean_squared_log_error_at_true_calls():
    a, b = session(f_scale=math.e), session(f_scale=math.e ** 3)
    assert c5.structural_var([a, b]) == pytest.approx({"total": 5.0, "usd": 5.0})
    assert c5.structural_var([session()]) == pytest.approx({"total": 0.0, "usd": 0.0}, abs=1e-24)


def test_the_call_counts_follow_candidate_c_with_the_frozen_parameters():
    s = session()
    c = c3.estimate(2, [5.0, 5.0, 5.0], 8.0, 0.320874, 0.023220)
    est = c5.estimate(s, {"total": 0.0, "usd": 0.0})
    lam = c["f_c"] / 8.0
    assert est["usd"]["lambda"] == pytest.approx(lam)
    assert est["usd"]["f_e"] == pytest.approx(c5.priced(LAUNCH, s["parts"], lam * s["k6"])["usd"])
    up = c5.priced(LAUNCH, s["parts"], lam * math.exp(0.05) * s["k6"])["usd"]
    dn = c5.priced(LAUNCH, s["parts"], lam * math.exp(-0.05) * s["k6"])["usd"]
    eps = (math.log(up) - math.log(dn)) / 0.1
    assert est["usd"]["eps"] == pytest.approx(eps) and est["usd"]["v_e"] == pytest.approx(eps ** 2 * c["v_c"])
    assert 0 < est["usd"]["eps"] < est["total"]["eps"]
    assert c5.estimate(s, {"total": 0.01, "usd": 0.02})["usd"]["v_e"] == pytest.approx(eps ** 2 * c["v_c"] + 0.02)


def test_scoring_rows_are_consistent_and_use_the_measured_truth():
    res = c5.score([session(), session(f_scale=3.0)], {"total": 0.01, "usd": 0.01})
    for q in c5.CURRENCIES:
        v = res["currencies"][q]
        assert len(v["rows"]) == 2 and v["inside"] == sum(r["inside"] for r in v["rows"])
        for r, s in zip(v["rows"], [session(), session(f_scale=3.0)]):
            assert r["low_pct"] <= r["point_pct"] <= r["high_pct"]
            assert r["truth_pct"] == pytest.approx(100 * (1 - s["g"][q] / s["f"][q]))
            assert r["inside"] == (r["low_pct"] <= r["truth_pct"] <= r["high_pct"])
    assert res["currencies"]["usd"]["rows"][1]["inside"] is False


def test_the_verdict_needs_validity_and_uses_the_registered_limits():
    res = {"currencies": {"total": {"coverage": 0.875, "median_half_width": 25.0}, "usd": {"coverage": 0.85, "median_half_width": 15.01}}}
    assert c5.verdict(res, True) == {"valid": True, "go": ["total"], "failed": ["width usd"]}
    assert c5.verdict(res, False) == {"valid": False, "go": [], "failed": ["total", "usd"]}
    res["currencies"]["total"]["coverage"] = 0.84
    assert c5.verdict(res, True)["failed"] == ["coverage total", "width usd"]


def test_inputs_join_candidate_cs_sessions_with_the_turns_and_exclude_the_judged_tasks_from_history(monkeypatch):
    rows = [fresh("p_a", "f1", 4, cw=5000), fresh("p_b", "f1", 5, cw=6000), fresh("p_c", "f1", 6, cw=7000), fresh("q_a", "f1", 3, cw=9000)]
    sess = [{"session": "s1", "package": "p", "g": {"total": 1.0, "usd": 2.0}, "f": {"total": 3.0, "usd": 4.0}, "n_j": 2,
             "h": {"calls": [6.0, 3.0], "total": [], "usd": []}, "f_replay": {"calls": 9.0, "total": 0.0, "usd": 0.0}},
            {"session": "s2", "package": "q", "g": {}, "f": {}, "n_j": 1, "h": {"calls": [2.0]}, "f_replay": {"calls": 4.0}}]
    turns = [{"session": "s1", "judged": [{"task": "p_a"}, {"task": "p_b"}], "launch": LAUNCH, "k6": np.array([4.0, 5.0]), "k_true": np.array([4.0, 5.0])},
             {"session": "s2", "judged": [{"task": "q_b"}], "launch": LAUNCH, "k6": np.array([2.0]), "k_true": np.array([3.0])}]
    seen = {}
    monkeypatch.setattr(c5.c3, "batch_sessions", lambda fam, rs, pkg: seen.setdefault("pkg", pkg) and sess)
    monkeypatch.setattr(c5.c4, "batch_turns", lambda fam, rs: turns)
    s1, s2 = c5.inputs("pkgs31", rows)
    assert seen["pkg"]("glom_matching_a") == "glom"
    assert s1["parts"]["n"] == 1 and s1["parts"]["u"] == pytest.approx(10 + 7000 - 4600) and s1["h_calls"] == [6.0, 3.0]
    assert s1["f_replay_calls"] == 9.0 and s1["g"] == sess[0]["g"] and s1["f"] == sess[0]["f"] and s1["n_j"] == 2 and s1["launch"] is LAUNCH
    assert s2["package"] == "q" and s2["parts"]["u"] == pytest.approx(10 + 9000 - 4600)


def test_registered_constants():
    assert (c5.STEP, c5.Z, c5.COVERAGE_FLOOR, c5.S0, c5.V_R) == (0.05, 1.645, 0.85, 0.320874, 0.023220)
    assert c5.LIMITS == {"total": 25.0, "usd": 15.0} and c5.CURRENCIES == ("total", "usd")
