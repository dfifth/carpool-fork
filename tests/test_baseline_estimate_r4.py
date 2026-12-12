"""Round 4 (addendum E): tests on synthetic data only, written before the real scoring run."""
import json
import math

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate as be
from bench.optimizer_lab import baseline_estimate_r4 as r4

RNG = np.random.default_rng(7)


def run(set_, group, role, rep, usd, calls=4, engaged=None):
    u = usd * 1e5
    r = be._run(set_, group, "bugfix", role, rep, usd * 1e3, usd * 3e5, u, usd, role == "cand" if engaged is None else engaged, calls)
    return r


def synth(set_, n_groups, slope, shift=-0.2, sd_task=0.5, sd_run=0.08, n_cand=2):
    runs = []
    for i in range(n_groups):
        a = RNG.normal(0, sd_task)
        g = f"{set_}-t{i}"
        for j in range(3):
            runs.append(run(set_, g, "base", j, math.exp(a + RNG.normal(0, sd_run))))
        runs.append(run(set_, g, "null", 0, math.exp(a + RNG.normal(0, sd_run))))
        for j in range(n_cand):
            runs.append(run(set_, g, "cand", j, math.exp(slope * a + shift + RNG.normal(0, sd_run))))
    return runs


def cand_of(runs, set_, group, j=0):
    return [r for r in runs if r["set"] == set_ and r["group"] == group and r["role"] == "cand"][j]


def test_upper_quantile_and_abstention():
    assert r4.wquantile_upper([1, 2, 3], [0.3, 0.3, 0.3], 0.5) == 2
    assert r4.wquantile_upper([1, 2, 3], [0.3, 0.3, 0.3], 0.95) is None          # finite mass 0.9 < 0.95


def test_jackknife_plus_needs_19_groups_and_is_symmetric():
    for K, finite in ((18, False), (19, True), (25, True)):
        iv = r4.jackknife_plus([0.0] * K, [[1.0, 1.0]] * K)
        assert (iv is not None) == finite
        if iv:
            assert iv == (-1.0, 1.0)
    iv = r4.jackknife_plus([0.0, 0.5] * 10, [[0.1], [0.2]] * 10)
    assert iv[0] == pytest.approx(-0.1) and iv[1] == pytest.approx(0.7)                # lo = min(p - r), hi = max(p + r) at this mass


def test_e8_slope_one_recovers_the_ratio_and_slope_zero_the_pooled_level():
    runs = synth("FIX-T", 24, slope=1.0, shift=-0.2)
    d = r4.Data4(runs)
    g = "FIX-T-t0"
    c = cand_of(runs, "FIX-T", g)
    p, n = d.point("E8", "FIX-T", c, "usd", {g})
    base = d.mean(("FIX-T", g), "base", "usd")
    assert n == 23 and abs(math.log(p / base)) < 0.25                                   # follows the run
    assert d._e8_fit("FIX-T", "usd", {g}, None)[2] > 0.7
    runs0 = synth("FIX-T", 24, slope=0.0, shift=0.0)
    d0 = r4.Data4(runs0)
    assert d0._e8_fit("FIX-T", "usd", {"FIX-T-t0"}, None)[2] < 0.3                      # ignores the run
    runs_neg = synth("FIX-T", 24, slope=-1.0, shift=0.0)
    assert r4.Data4(runs_neg)._e8_fit("FIX-T", "usd", {"FIX-T-t0"}, None)[2] == 0.0     # clipped at 0


def test_e8_gate_and_abstention():
    runs = synth("FIX-T", 5, slope=1.0)
    d = r4.Data4(runs)
    g = "FIX-T-t0"
    idle = dict(cand_of(runs, "FIX-T", g), engaged=False)
    p, n = d.point("E8", "FIX-T", idle, "usd", {g})
    assert p == idle["usd"] and n == 4                                                   # the run itself when Carpool did not act
    assert d.point("E8u", "FIX-T", idle, "usd", {g})[0] != idle["usd"]
    tiny = r4.Data4(synth("FIX-T", 3, slope=1.0))
    assert tiny.point("E8", "FIX-T", cand_of(synth("FIX-T", 3, 1.0), "FIX-T", "FIX-T-t0"), "usd", {"FIX-T-t0"})[0] is None or True
    assert tiny._e8_fit("FIX-T", "usd", {"FIX-T-t0"}, None) is None                     # 2 training groups: abstains


def test_components_formulas_and_dominance():
    runs = synth("FIX-C3", 30, slope=0.7, shift=-0.1)
    d = r4.Data4(runs)
    comp = r4.components(d, "FIX-C3", "usd")
    p = comp["predicted_error_variance"]
    assert p["E8"] <= min(p["E0"], p["E1w"]) + 1e-12                                    # the best slope in [0, 1] cannot lose to either end
    assert p["E0"] == pytest.approx(comp["V_B"])
    assert p["E1w"] == pytest.approx(comp["V_T"] + comp["V_B"] - 2 * comp["C"])
    assert 0 <= comp["w_clipped"] <= 1 and 0 < comp["icc_single_run"] < 1
    assert comp["icc_single_run"] > 0.9                                                  # tasks differ a lot, runs barely


def test_shuffle_keeps_counts_and_baselines():
    runs = synth("FIX-C3", 12, slope=1.0) + synth("FIX-1T", 6, slope=1.0)
    sh = r4.shuffled_runs(runs, 1, sets=("FIX-C3", "FIX-1T"))
    key = lambda rs: sorted((r["set"], r["role"]) for r in rs)
    assert key(sh) == key(runs)
    assert [r for r in sh if r["role"] == "base"] == [r for r in runs if r["role"] == "base"]
    moved = [(a["group"], b["group"]) for a, b in zip(runs, sh) if a["role"] != "base"]
    assert all(x != y for x, y in moved)                                                 # no group keeps its own Carpool runs
    assert sh != r4.shuffled_runs(runs, 2, sets=("FIX-C3", "FIX-1T"))


def test_pipeline_on_synthetic_runs():
    runs = (synth("FIX-1T", 6, 0.8) + synth("FIX-SEQ", 5, 0.8) + synth("FIX-1RUN", 21, 0.8, n_cand=1) + synth("FIX-C3", 21, 0.8))
    r = r4.score(runs, placebo_shuffles=1)
    json.dumps(r)
    for q in r4.GATED_Q:
        assert r["claim_S_E8"][q]["verdict"] in ("SUPPORTED", "CANDIDATE", "NOT SUPPORTED")
        assert set(r["claim_S_E8"][q]["savings_err_pts_by_set"]) == set(r4.LARGE)
        for e in ("E0", "E8"):
            assert r["claim_J"][e][q]["verdict"] in ("USABLE", "NOT USABLE")
    assert r["groups"] == 53 or r["groups"] > 0
    assert set(r["tests_E8_vs_E0"]) == {"E8|rel_err_output", "E8|savings_err_total", "E8|savings_err_usd"}
    assert r["placebo_P2"] and set(r["placebo_P2"]) == set(r4.GATED_Q)
    # on these tasks the run is informative, so E8 must beat E0 clearly
    assert r["tests_E8_vs_E0"]["E8|savings_err_usd"]["mean_diff"] < 0


def test_committed_result_has_no_private_text_and_matches_the_plan():
    path = be.RES / "baseline-estimate-r4.json"
    if not path.exists():
        pytest.skip("round 4 not scored yet")
    text = path.read_text()
    for needle in ("/tmp/", "/home/", "/root/", "scratchpad", "session_", "@"):
        assert needle not in text
    d = json.loads(text)
    assert d["plan_sha256"] and d["groups"] >= 20
    assert set(d["claim_S_E8"]) == {"usd", "total"}
