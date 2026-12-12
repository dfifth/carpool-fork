"""Candidate F (cycle 6): synthetic checks of the per-turn pricing, the calibration, the call scaling, the variance and the verdict."""
import math

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r14 as r14
from bench.optimizer_lab import cycle3_c_r30 as c3
from bench.optimizer_lab import cycle6_f_r31 as c6

LAUNCH = {"W1": 3500.0, "L1": 17000.0}


def turn(k, inp=10, cw=3000, cw1=900, cw2=700, out=600, task="p_a"):
    return {"kind": "grouped", "task": task, "k": k, "inp": inp, "cw": cw, "cw1": cw1, "cw2": cw2, "cr": 99999, "out": out, "pos": 2, "carried": 0}


def test_turn_parts_take_the_second_write_and_the_later_writes():
    assert c6.turn_parts(turn(4)) == (700.0, 10 + 3000 - 900 - 700)
    assert c6.turn_parts(turn(4, cw=1000, cw1=900, cw2=700)) == (700.0, 0.0)
    assert c6.turn_parts(turn(1, cw2=None)) == (0.0, 10 + 3000 - 900)


def test_pricing_uses_the_turns_own_second_write_in_uncached_and_in_the_context():
    judged = [turn(4), turn(6, cw=5000, cw2=2500, out=900)]
    got = c6.priced(judged, LAUNCH, [4.0, 5.5])
    want = []
    for r, k in zip(judged, [4.0, 5.5]):
        w2, n = r["cw2"], r["inp"] + r["cw"] - r["cw1"] - r["cw2"]
        want.append(r13.assemble({"unc": 3500 + w2 + n, "cr": r14.fresh_cr(k, 17000, 3500, 17000 + w2, n / r["k"]), "out": r["out"]}))
    assert got["usd"] == pytest.approx(sum(w["usd"] for w in want)) and got["total"] == pytest.approx(sum(w["total"] for w in want))
    assert c6.priced([turn(4, cw2=2500)], LAUNCH, [4.0])["total"] > c6.priced([turn(4, cw2=700, cw=1200)], LAUNCH, [4.0])["total"]


def session(scale=1.0, k6=(4.0, 4.0), name="s"):
    judged = [turn(4), turn(4, cw2=1500)]
    k_true = np.array([5.0, 5.0])
    f = {q: v * scale for q, v in c6.priced(judged, LAUNCH, k_true).items()}
    return {"session": name, "package": "p", "judged": judged, "launch": LAUNCH, "k6": np.array(k6), "k_true": k_true, "g": {"total": f["total"] * 1.5, "usd": f["usd"] * 0.8},
            "f": f, "n_j": 2, "h_calls": [5.0, 5.0, 5.0], "f_replay_calls": float(sum(k6))}


def test_calibration_is_the_mean_log_error_and_the_spread_around_it():
    cal = c6.calibrate([session(math.e), session(math.e ** 3), session(math.e ** 2)])
    assert cal["b"] == pytest.approx({"total": 2.0, "usd": 2.0}) and cal["v_s"] == pytest.approx({"total": 2 / 3, "usd": 2 / 3}) and cal["n_cal"] == 3


def test_the_estimate_scales_calls_by_candidate_c_and_adds_the_bias():
    s = session()
    cal = {"b": {"total": 0.1, "usd": 0.2}, "v_s": {"total": 0.01, "usd": 0.04}, "n_cal": 4}
    c = c3.estimate(2, [5.0, 5.0, 5.0], 8.0, 0.320874, 0.023220)
    lam = c["f_c"] / 8.0
    est = c6.estimate(s, cal)
    assert est["usd"]["lambda"] == pytest.approx(lam)
    assert est["usd"]["f_f"] == pytest.approx(c6.priced(s["judged"], LAUNCH, lam * s["k6"])["usd"] * math.exp(0.2))
    up = c6.priced(s["judged"], LAUNCH, lam * math.exp(0.05) * s["k6"])["usd"]
    dn = c6.priced(s["judged"], LAUNCH, lam * math.exp(-0.05) * s["k6"])["usd"]
    eps = (math.log(up) - math.log(dn)) / 0.1
    assert est["usd"]["eps"] == pytest.approx(eps) and est["usd"]["v_f"] == pytest.approx(eps ** 2 * c["v_c"] + 0.04 * 1.25)
    assert 0 < est["usd"]["eps"] < est["total"]["eps"]


def test_scoring_rows_use_the_measured_truth_and_count_coverage():
    cal = c6.calibrate([session(1.0), session(1.1), session(0.9)])
    test = [session(1.0, name="a"), session(5.0, name="b")]
    res = c6.score(test, cal)
    for q in c6.CURRENCIES:
        v = res["currencies"][q]
        assert v["inside"] == sum(r["inside"] for r in v["rows"]) and len(v["rows"]) == 2
        for r, s in zip(v["rows"], test):
            assert r["low_pct"] <= r["point_pct"] <= r["high_pct"]
            assert r["truth_pct"] == pytest.approx(100 * (1 - s["g"][q] / s["f"][q]))
            assert r["inside"] == (r["low_pct"] <= r["truth_pct"] <= r["high_pct"])
        assert v["rows"][1]["inside"] is False


def test_the_verdict_uses_the_registered_floor_and_limits():
    res = {"currencies": {"total": {"coverage": 0.875, "median_half_width": 25.0}, "usd": {"coverage": 0.85, "median_half_width": 15.01}}}
    assert c6.verdict(res) == {"go": ["total"], "failed": ["width usd"]}
    res["currencies"]["total"]["coverage"] = 0.84
    res["currencies"]["usd"]["median_half_width"] = 15.0
    assert c6.verdict(res) == {"go": ["usd"], "failed": ["coverage total"]}


def test_inputs_keep_only_w1_and_l1_from_the_first_turn(monkeypatch):
    sess = [{"session": "s1", "package": "p", "g": {"total": 1.0, "usd": 2.0}, "f": {"total": 3.0, "usd": 4.0}, "n_j": 2,
             "h": {"calls": [6.0, 3.0]}, "f_replay": {"calls": 9.0}}]
    turns = [{"session": "s1", "judged": [turn(4)], "launch": {"W1": 1.0, "W2": 2.0, "L1": 3.0, "L2": 4.0}, "k6": np.array([4.0]), "k_true": np.array([5.0])}]
    seen = {}
    monkeypatch.setattr(c6.c3, "batch_sessions", lambda fam, rs, pkg: seen.setdefault("pkg", pkg) and sess)
    monkeypatch.setattr(c6.c4, "batch_turns", lambda fam, rs: turns)
    [s] = c6.inputs("pkgs31", [])
    assert s["launch"] == {"W1": 1.0, "L1": 3.0} and seen["pkg"]("toolz_dicttoolz_a") == "toolz"
    assert s["h_calls"] == [6.0, 3.0] and s["f_replay_calls"] == 9.0 and s["g"] == sess[0]["g"] and s["f"] == sess[0]["f"] and s["n_j"] == 2


def test_registered_constants():
    assert (c6.STEP, c6.Z, c6.COVERAGE_FLOOR, c6.S0, c6.V_R) == (0.05, 1.645, 0.85, 0.320874, 0.023220)
    assert c6.LIMITS == {"total": 25.0, "usd": 15.0} and c6.CURRENCIES == ("total", "usd")
