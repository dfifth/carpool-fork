"""Round 5 (addendum F): tests on synthetic data only, written before the real scoring run."""
import json
import math

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate as be
from bench.optimizer_lab import baseline_estimate_r5 as r5

RNG = np.random.default_rng(11)


def run(set_, group, role, rep, usd):
    u = usd * 1e5
    return be._run(set_, group, "bugfix", role, rep, usd * 1e3, usd * 3e5, u, usd, role == "cand", 4)


def synth(set_, n_groups, ratio=0.8, beta=0.6, sd_task=0.1, sd_run=0.08, n_base=3, n_cand=3, n_null=2):
    """Task mean exp(beta * x1 + task noise): x1 is the 'log lines' feature, so a model of x1 predicts the cost."""
    runs, feats = [], {}
    for i in range(n_groups):
        g = f"{set_}-t{i}"
        x1, x2 = RNG.normal(), RNG.normal()
        feats[g] = (x1, x2)
        a = beta * x1 + RNG.normal(0, sd_task)
        for j in range(n_base):
            runs.append(run(set_, g, "base", j, math.exp(a + RNG.normal(0, sd_run))))
        for j in range(n_cand):
            runs.append(run(set_, g, "cand", j, ratio * math.exp(a + RNG.normal(0, sd_run))))
        for j in range(n_null):
            runs.append(run(set_, g, "null", j, math.exp(a + RNG.normal(0, sd_run))))
    return runs, feats


def pool_of(sets):
    runs, feats = [], {}
    for s, k, kw in sets:
        r, f = synth(s, k, **kw)
        runs += r
        feats |= f
    return r5.Pool(runs, feats)


def test_loo_ols_matches_brute_force():
    x = RNG.normal(size=9)
    Y = np.abs(RNG.normal(size=(9, 5))) + 1
    in_arm = np.array([True, False, True, True, False, True, True, False, True])
    out = r5.loo_ols_predictions(x, Y, in_arm)
    idx = np.flatnonzero(in_arm)
    for i in idx:                                                       # leave-one-out for members
        rest = [j for j in idx if j != i]
        for q in range(5):
            b, a = np.polyfit(x[rest], Y[rest, q], 1)
            assert out[i, q] == pytest.approx(max(a + b * x[i], 0.0), abs=1e-8)
    for j in np.flatnonzero(~in_arm):                                  # full fit for non-members
        for q in range(5):
            b, a = np.polyfit(x[idx], Y[idx, q], 1)
            assert out[j, q] == pytest.approx(max(a + b * x[j], 0.0), abs=1e-8)
    few = r5.loo_ols_predictions(x, Y, np.array([True, True, False, False, False, False, False, False, False]))
    assert np.allclose(few[2:], Y[:2].mean(0))                         # fewer than 4 fitting units: the arm mean


def test_h0_abstains_with_fewer_than_three_units_per_arm_and_gives_the_ratio():
    Y = np.abs(RNG.normal(size=(10, 5))) + 1
    assert r5.h0_all(Y, np.array([True, True] + [False] * 8)) is None
    is_t = np.array([True] * 5 + [False] * 5)
    r = r5.h0_all(Y, is_t)
    assert r["s"] == pytest.approx(1 - Y[is_t].mean(0) / Y[~is_t].mean(0))
    assert (r["lo"] < r["s"]).all() and (r["s"] < r["hi"]).all()


def test_h0_covers_and_aa_is_silent_on_synthetic_tasks():
    pool = pool_of([("FIX-1RUN", 24, {})])
    out = r5.run_cell(pool, "FIX-1RUN", 24, 0.5, "real", np.random.default_rng(1), 800)
    c = out["cells"]["H0"]["usd"]
    assert c["n_ok"] == 800 and 0.82 <= c["n_cov"] / c["n_ok"] <= 0.99
    aa = r5.run_cell(pool, "FIX-1RUN", 24, 0.5, "aa", np.random.default_rng(2), 800)["cells"]["H0"]["usd"]
    assert 0.82 <= aa["n_cov"] / aa["n_ok"] <= 0.99 and aa["n_false"] / aa["n_ok"] <= 0.12   # one-sided false saving near 5%
    rep = r5.run_cell(pool, "FIX-1RUN", 24, 0.5, "repeat", np.random.default_rng(3), 400)["cells"]["H0"]["usd"]
    assert rep["n_false"] / rep["n_ok"] <= 0.15


def test_analytic_half_width_matches_simulation_when_units_are_fresh():
    pool = pool_of([("FIX-1T", 60, {"beta": 0.0, "sd_task": 0.3})])
    out = r5.run_cell(pool, "FIX-1T", 48, 0.5, "real", np.random.default_rng(4), 600)["cells"]["H0"]["usd"]
    R = pool.set_ratio("FIX-1T", "usd")
    h = r5.analytic_half(R, pool.run_cv("FIX-1T", "cand", "usd"), pool.run_cv("FIX-1T", "base", "usd"), 48, 0.5)
    assert abs(h / out["median_half"] - 1) < 0.25


def test_tasks_needed_inverts_the_half_width():
    n = r5.tasks_needed(0.8, 0.2, 0.2, 0.5, 0.10)
    h = r5.analytic_half(0.8, 0.2, 0.2, int(round(n)), 0.5, t=r5.PLAN_Z)
    assert h == pytest.approx(0.10, rel=0.05)


def test_adjustment_with_an_informative_predictor_narrows_and_keeps_coverage():
    sets = [("FIX-1T", 20, {}), ("FIX-SEQ", 20, {}), ("FIX-1RUN", 24, {}), ("FIX-C3", 24, {})]
    pool = pool_of(sets)
    fm = {"base": r5.ridge_predictions(pool, "FIX-C3", "base"), "cand": r5.ridge_predictions(pool, "FIX-C3", "cand")}
    assert fm["base"] and set(fm["base"]) == set(pool.v["FIX-C3"])
    out = r5.run_cell(pool, "FIX-C3", 24, 0.5, "real", np.random.default_rng(5), 600, fm)
    assert out["ratio_vs_h0"]["H1a"]["usd"] < 0.85                       # features predict the cost: the range shrinks
    for k in ("H1a", "H1b"):
        c = out["cells"][k]["usd"]
        assert c["n_cov"] / c["n_ok"] >= 0.82


def test_adjustment_with_a_useless_predictor_stays_valid():
    pool = pool_of([("FIX-1T", 24, {})])
    gs = pool.groups("FIX-1T", ("base", "cand"))
    junk = {g: np.abs(RNG.normal(size=len(r5.Q))) * 5 + 0.01 for g in gs}      # arbitrary, wrong predictions
    out = r5.run_cell(pool, "FIX-1T", 24, 0.5, "real", np.random.default_rng(6), 600, {"base": junk, "cand": junk})
    c = out["cells"]["H1a"]["usd"]
    assert c["n_cov"] / c["n_ok"] >= 0.82                                      # AIPW is valid whatever the model
    assert out["ratio_vs_h0"]["H1a"]["usd"] > 0.9                              # and gives no gain


def test_dersimonian_laird_tau_zero_for_equal_effects_and_positive_for_spread():
    mu, tau2 = r5.dersimonian_laird([(-0.2, 0.05)] * 5)
    assert mu == pytest.approx(-0.2) and tau2 == 0
    mu, tau2 = r5.dersimonian_laird([(-0.6, 0.05), (-0.2, 0.05), (0.0, 0.05), (-0.4, 0.05), (-0.1, 0.05)])
    assert tau2 > 0.02


def test_ridge_skips_task_names_that_appear_in_the_evaluation_set():
    runs1, f1 = synth("FIX-1T", 6)
    runs2, f2 = synth("FIX-SEQ", 6)
    runs3, f3 = synth("FIX-1RUN", 12)
    for r in runs2:                                                             # FIX-SEQ shares every task name with FIX-1T
        r["group"] = r["group"].replace("FIX-SEQ", "FIX-1T")
    f2 = {g.replace("FIX-SEQ", "FIX-1T"): v for g, v in f2.items()}
    feats = {**f1, **f2, **f3}
    base = r5.ridge_predictions(r5.Pool(runs1 + runs2 + runs3, feats), "FIX-1T", "base")
    for r in runs2:                                                             # make the shared-name rows absurd
        r["usd"] *= 1000
    moved = r5.ridge_predictions(r5.Pool(runs1 + runs2 + runs3, feats), "FIX-1T", "base")
    assert base is not None
    for g in base:
        assert np.allclose(base[g], moved[g])                                   # they are not used for the evaluation set FIX-1T
    other = r5.ridge_predictions(r5.Pool(runs1 + runs2 + runs3, feats), "FIX-1RUN", "base")
    assert not np.allclose(other[next(iter(other))], r5.ridge_predictions(r5.Pool(runs1 + [dict(r, usd=r["usd"] / 1000) for r in runs2] + runs3, feats), "FIX-1RUN", "base")[next(iter(other))])


def test_pipeline_on_synthetic_runs_and_claim_structure():
    sets = [("PUB-HELP", 2, {"n_base": 4, "n_cand": 4, "n_null": 0, "sd_task": 0.3}), ("PUB-NULL", 2, {"ratio": 1.0, "n_base": 4, "n_cand": 4, "n_null": 0}),
            ("FIX-1T", 12, {}), ("FIX-SEQ", 6, {}), ("FIX-1RUN", 24, {}), ("FIX-C3", 24, {})]
    runs, feats = [], {}
    for s, k, kw in sets:
        r, f = synth(s, k, **kw)
        runs += r
        feats |= f
    saved = be.task_features
    be.task_features = lambda *a, **k: feats
    try:
        res = r5.score(runs, draws=60, ns=(12, 24), ps=(0.5,))
    finally:
        be.task_features = saved
    res = r5._clean(res)
    json.dumps(res)
    assert set(res["claims"]) == {"H", "A", "V"}
    for q in r5.GATED_Q:
        assert res["claims"]["H"][q]["verdict"] in ("SUPPORTED", "SUPPORTED AND USABLE AT 24 TASKS", "CANDIDATE", "NOT SUPPORTED")
        assert set(res["claims"]["A"]) == {"H1a", "H1b"}
        assert res["claims"]["V"][q]["verdict"] in ("SUPPORTED", "NOT SUPPORTED")
    assert res["planning"]["FIX-C3"]["usd"]["tasks_for_10pts_p50"] > res["planning"]["FIX-C3"]["usd"]["tasks_for_5pts_p50"] / 5   # 1/h^2 scaling
    assert abs(res["set_saving"]["PUB-NULL"]["usd"]) < 0.2


def test_committed_result_has_no_private_text():
    path = be.RES / "baseline-estimate-r5.json"
    if not path.exists():
        pytest.skip("round 5 not scored yet")
    text = path.read_text()
    for needle in ("/tmp/", "/home/", "/root/", "scratchpad", "session_", "@"):
        assert needle not in text
    d = json.loads(text)
    assert d["plan_sha256"] and d["draws"] >= 1000
    assert set(d["claims"]) == {"H", "A", "V"}
