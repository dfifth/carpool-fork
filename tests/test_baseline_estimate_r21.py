"""Round 21 (addendum V): the call-count estimators on synthetic rows with a known arm shift and a known task effect.

Nothing here reads the stored batches or runs the scoring: the registered scoring run is a separate step."""
from __future__ import annotations

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r21 as r21


def make_rows(shift=1.5, n_tasks=24, runs=2, session_size=6, noise=0.0, seed=0, base=lambda i: 4.0 + 2.0 * (i % 5)):
    """24 tasks, `runs` fresh runs each, four sessions of six tasks; grouped calls = fresh level x shift (+ noise in logs)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_tasks):
        lvl = base(i)
        for j in range(runs):
            rows.append({"kind": "fresh", "task": f"t{i}", "label": f"u{j}", "session": None, "pos": None,
                         "k": max(1, round(lvl * float(np.exp(noise * rng.standard_normal())))),
                         "inp": 10, "cw": 100, "cr": 1000, "out": 50, "ctx1": 70, "cw1": 20, "ctx2": 80, "cw2": 10, "ctx_last": 120})
    order = rng.permutation(n_tasks)
    for s in range(n_tasks // session_size):
        for p in range(session_size):
            i = int(order[s * session_size + p])
            rows.append({"kind": "grouped", "task": f"t{i}", "label": f"s{s}", "session": f"s{s}", "pos": p + 1,
                         "k": max(1, round(base(i) * shift * float(np.exp(noise * rng.standard_normal())))),
                         "inp": 10, "cw": 100, "cr": 1000, "out": 50, "ctx1": 70, "cw1": 20, "ctx2": 80, "cw2": 10, "ctx_last": 120})
    return rows


def test_local_delta_recovers_the_shift_and_its_variance():
    f = np.log(np.array([4.0, 6.0, 8.0, 5.0]))
    g = f + 0.3
    d, v = r21.local_delta(g, f)
    assert d == pytest.approx(0.3)
    assert v == pytest.approx(2 * np.var(f, ddof=1) / 4)
    with pytest.raises(ValueError):
        r21.local_delta(g[:1], f)


def test_identical_counts_hit_the_variance_floor():
    d, v = r21.local_delta(np.log([4.0, 4.0, 4.0]), np.log([5.0, 5.0, 5.0]))
    assert d == pytest.approx(np.log(4 / 5)) and v == r21.VAR_FLOOR


def test_pool_is_a_precision_weighted_mean():
    d, v = r21.pool(0.2, 0.04, -0.4, 0.2)
    assert d == pytest.approx(-0.1)
    assert v == pytest.approx(0.02)
    d, v = r21.pool(0.2, 1e-12, -0.4, 0.2)
    assert d == pytest.approx(0.2, abs=1e-6)
    d, v = r21.pool(0.2, 1.0, -0.4, 1e-6)
    assert d == pytest.approx(-0.4, abs=1e-6)
    with pytest.raises(ValueError):
        r21.pool(0.0, 0.0, 0.0, 0.1)


def test_prior_leaves_the_held_out_fixture_out():
    draws = {"a": 0.5, "b": 0.8, "c": 1.0, "own": 3.0}
    p = r21.prior_of(draws, "own")
    logs = np.log([0.5, 0.8, 1.0])
    assert p["n"] == 3 and p["mu"] == pytest.approx(logs.mean()) and p["theta"] == pytest.approx(logs.std(ddof=1))
    assert r21.prior_of(draws, "a")["n"] == 3


def test_ratio_of_sums_uses_positions_two_and_up():
    rows = make_rows(shift=2.0, noise=0.0)
    assert r21.ratio_of_sums([rows]) == pytest.approx(2.0, rel=0.02)
    only_first = [r for r in rows if r["kind"] == "fresh" or r["pos"] == 1]
    with pytest.raises(ZeroDivisionError):
        r21.ratio_of_sums([only_first])


def test_calibration_arms_hold_different_tasks_and_never_the_own_session():
    rows = make_rows()
    sess = r21.r13.session_rows(rows)
    fresh = r21.fresh_by_task(rows)
    own = {r["task"] for r in sess["s0"]}
    others = [r for u in sorted(sess) if u != "s0" for r in sess[u]]
    rng = np.random.default_rng(1)
    for _ in range(50):
        g_rows, f_tasks, f_idx = r21.draw_calibration(others, fresh, rng)
        assert len(g_rows) == len(f_tasks) == r21.N_CAL
        assert all(r["pos"] >= 2 for r in g_rows)
        g_tasks = {r["task"] for r in g_rows}
        assert len(g_tasks) == r21.N_CAL and not g_tasks & set(f_tasks) and len(set(f_tasks)) == r21.N_CAL
        assert not (g_tasks | set(f_tasks)) & own
        assert all(0 <= i < len(fresh[t]) for t, i in zip(f_tasks, f_idx))
    with pytest.raises(ValueError):
        r21.draw_calibration(others[:5], fresh, rng)


def test_estimators_on_an_exact_shift():
    f = np.array([4.0, 6.0, 8.0, 5.0, 7.0, 9.0, 4.0, 6.0, 8.0])
    g = 1.5 * f
    prior = {"mu": np.log(1.0), "theta": 0.2, "n": 8}
    e = r21.estimates(g[:5], float(g[:5].mean()), np.log(g), np.log(f), prior)
    est = e["est"]
    assert est["K0"] == pytest.approx(g[:5])
    assert est["K2"] == pytest.approx(f[:5], rel=1e-9)
    assert est["K1"] == pytest.approx(g[:5])
    assert est["K3"] == pytest.approx(np.exp(np.log(f).mean() + 0.8 * (np.log(g[:5]) - np.log(g).mean())))
    assert est["E0h"] == pytest.approx(np.full(5, np.exp(np.log(f).mean())))
    # K4 lies between the local (1.5) and prior (1.0) ratios, and its variance is below both
    r4 = float(np.exp(e["d_post"]))
    assert 1.0 < r4 < 1.5
    assert e["v_post"] < min(e["v_loc"], prior["theta"] ** 2)
    assert est["E10"] == pytest.approx([r21.r14.khat(float(x), float(g[:5].mean()), 0.72, 0.8) for x in g[:5]])


def test_sample_size_matches_the_formula():
    assert r21.sample_size(0.5, 0.10) == 23
    assert r21.sample_size(1.124, 0.10) == 115
    assert r21.sample_size(0.18, 0.10) == 3
    assert r21.sample_size(0.5, 0.20) < r21.sample_size(0.5, 0.10)


def test_session_cases_are_deterministic_and_unbiased_without_noise():
    rows = make_rows(shift=1.5, noise=0.0, runs=2, base=lambda i: 8.0 + (i % 3))
    prior = {"mu": np.log(1.5), "theta": 0.2, "n": 8}
    a = r21.session_cases(rows, prior, np.random.default_rng(5))
    b = r21.session_cases(rows, prior, np.random.default_rng(5))
    assert len(a) == 4 * r21.N_DRAWS
    assert [c["est"]["K2"].sum() for c in a[:20]] == [c["est"]["K2"].sum() for c in b[:20]]
    errs = r21.session_errors(a)
    # exact structure: the local ratio finds the shift up to rounding of calls to integers
    assert np.median(np.abs(errs["K2"])) < 0.10
    assert np.median(np.abs(errs["K0"])) == pytest.approx(0.5, abs=0.06)
    assert set(a[0]["by_n"]) == set(r21.N_GRID)
    assert all(c["half"] > 0 for c in a)
    # more holdout tasks, smaller error
    med = {n: np.median(np.abs([c["by_n"][n] for c in a])) for n in r21.N_GRID}
    assert med[3] > med[9]


def test_the_aa_cases_have_a_true_ratio_of_one():
    rows = make_rows(shift=1.5, noise=0.3, runs=4, seed=3)
    prior = {"mu": np.log(0.8), "theta": 0.2, "n": 8}
    cases = r21.session_cases(rows, prior, np.random.default_rng(7), aa=True)
    errs = r21.session_errors(cases)
    # the grouped calls are fresh runs, so the placebo with ratio 1 is unbiased
    assert abs(np.median(errs["K0"])) < 0.08
    # the local ratio centres on 1 as well (a signed median near 0)
    assert abs(np.median(errs["K2"])) < 0.10
    assert abs(np.median([c["d_loc"] for c in cases])) < 0.15


def test_priced_chain_returns_the_registered_estimators():
    rows = make_rows(shift=1.2, noise=0.0)
    prior = {"mu": np.log(1.2), "theta": 0.2, "n": 8}
    cases = r21.session_cases(rows, prior, np.random.default_rng(2), priced=True)
    assert set(cases[0]["priced"]) == set(r21.PRICED)
    assert set(cases[0]["priced"]["K2"]) == {"total", "usd"}


def test_formula_median_and_noise_floor():
    rows = make_rows(shift=1.5, noise=0.3, runs=4, seed=4)
    form = r21.formula_median([rows])
    assert form["m_f"] == 4 and form["median"] > 0
    sig2, m = r21.noise_var(rows)
    assert sig2 > 0 and m == 4
    med, p90 = r21.aa_floor(rows)
    assert 0 < med < p90


def test_loo_table_excludes_each_draw_from_its_own_prior():
    draws = {"a": 0.5, "b": 0.7, "c": 0.8, "d": 0.9, "e": 1.0, "f": 0.6, "g": 0.75, "h": 0.85, "far": 3.0}
    t = r21.loo_table(draws)
    assert t["draws"]["far"]["covered"] is False
    assert t["draws"]["a"]["prior_ratio"] == pytest.approx(np.exp(np.mean(np.log([v for k, v in draws.items() if k != "a"]))))
    assert 0 < t["coverage"] < 1


def _block(p1="SUPPORTED", others=True, d1=True):
    return {"P1": {"verdict": p1}, "P2": {"passes": others}, "P3": {"passes": others}, "P4": {"passes": others},
            "P5": {"passes": others}, "D1": {"passes": d1}}


def test_verdict_rules():
    ok, bad = _block(), _block(p1="NOT SUPPORTED")
    assert r21.verdicts({"confirm3": ok, "spread20": ok}, True)["estimator"] == "SUPPORTED"
    assert r21.verdicts({"confirm3": ok, "spread20": bad}, True)["estimator"] == "CANDIDATE"
    assert r21.verdicts({"confirm3": ok, "spread20": _block(p1="NOT INFORMATIVE")}, True)["estimator"] == "CANDIDATE"
    assert r21.verdicts({"confirm3": bad, "spread20": ok}, True)["estimator"] == "NOT SUPPORTED"
    assert r21.verdicts({"confirm3": ok, "spread20": ok}, False)["estimator"] == "NOT SUPPORTED"
    assert r21.verdicts({"confirm3": ok, "spread20": _block(d1=False)}, True)["derivation"] == "DOES NOT HOLD"
    assert r21.verdicts({"confirm3": _block(others=False), "spread20": ok}, True)["estimator"] == "NOT SUPPORTED"


def test_a_fixture_block_runs_end_to_end_on_synthetic_batches():
    batches = {b: make_rows(shift=1.2, noise=0.25, runs=4 if b != "D" else 2, seed=ord(b)) for b in "ABCD"}
    draws = {"x1": 0.6, "x2": 0.7, "x3": 0.8, "x4": 0.9, "x5": 1.0, "x6": 0.65, "x7": 0.75,
             "confirm3": r21.ratio_of_sums([batches[b] for b in "ABC"]), "spread20": r21.ratio_of_sums([batches["D"]])}
    blk = r21.fixture_block("spread20", batches, ("D",), draws, np.random.default_rng(9))
    assert blk["n_cases"] == 4 * r21.N_DRAWS and blk["n_sessions"] == 4
    assert set(blk["session"]) == set(r21.ESTIMATORS)
    for key in ("P1", "P2", "P3", "P4", "P5", "D1", "D2"):
        assert key in blk
    assert 0.0 <= blk["P4"]["coverage"] <= 1.0


def test_registered_constants():
    assert (r21.SEED, r21.N_CAL, r21.N_DRAWS, r21.N_GRID) == (21021, 9, 200, (3, 6, 9))
    assert (r21.W_SHRINK, r21.RHO_E10, r21.LAMBDA_E10, r21.VAR_FLOOR) == (0.8, 0.72, 0.8, 0.0025)
    assert (r21.T90_DF8, r21.T90_DF7, r21.Z_MEDIAN) == (1.8595, 1.8946, 0.6745)
    assert (r21.P1_LIMITS, r21.P2_BASE, r21.SAVE_PRINT, r21.FALSE_MAX) == ((0.10, 0.20), (0.15, 0.35), 0.15, 0.10)
    assert (r21.COVER_MIN, r21.HALF_WIDTH_MAX, r21.D1_FACTOR, r21.D2_TOL) == (0.85, 0.25, 1.3, 0.25)
    assert r21.ESTIMATORS == ("K0", "K1", "K2", "K3", "K4", "E0h", "E10") and r21.PRIMARY == "K4"
    assert r21.FIXTURE_OF == {"A": "confirm3", "B": "confirm3", "C": "confirm3", "D": "spread20"}
    assert set(r21.BATCHES) == set("ABCD")
    assert r21.POOL_IDS == ("noreset-opus", "noreset-gpt", "noreset-deepseek", "study-arsentev-later", "codeunlimited-run",
                            "study-mpeker-later", "study-kenseii-later")
    assert r21.PRICED == ("K0", "K2", "K4", "E10")


def _draws(batches, own=1.5):
    ratios = {f"x{i}": own * (1 + 0.02 * (i - 4)) for i in range(1, 8)}
    return ratios | {"confirm3": r21.ratio_of_sums([batches[b] for b in "ABC"]), "spread20": r21.ratio_of_sums([batches["D"]])}


def _alike(shift, noise=0.0, seed=1):
    base = lambda i: 8.0 + (i % 2)           # noqa: E731
    return {b: make_rows(shift=shift, noise=noise, runs=4 if b != "D" else 2, seed=seed + ord(b), base=base) for b in "ABCD"}


def test_a_good_prior_and_alike_tasks_pass_the_session_gate_and_the_placebo_is_informative():
    batches = _alike(1.5)
    blk = r21.fixture_block("spread20", batches, ("D",), _draws(batches, own=1.5) | {"x1": 1.45, "x2": 1.55}, np.random.default_rng(3))
    assert blk["P1"]["informative"] and blk["P1"]["verdict"] == "SUPPORTED"
    assert blk["session"]["K0"]["median"] > 0.3          # placebo off by a third
    assert blk["session"]["K4"]["median"] <= 0.10 and blk["session"]["K4"]["p90"] <= 0.20
    assert blk["P3"]["passes"] is False or blk["P3"]["printed_share"]["K4"] <= 0.10
    assert blk["P4"]["coverage"] >= 0.0 and blk["prior"]["n"] == 8


def test_a_wrong_prior_fails_where_the_local_ratio_does_not():
    batches = _alike(1.5)
    bad = {k: 0.5 for k in ("x1", "x2", "x3", "x4", "x5", "x6", "x7")} | {"x1": 0.51, "x2": 0.49}
    draws = bad | {"confirm3": r21.ratio_of_sums([batches[b] for b in "ABC"]), "spread20": r21.ratio_of_sums([batches["D"]])}
    blk = r21.fixture_block("spread20", batches, ("D",), draws, np.random.default_rng(4))
    assert blk["session"]["K1"]["median"] > 0.4           # outside ratio 0.5 against a true 1.5
    assert blk["session"]["K2"]["median"] < 0.10          # the local ratio does not care
    assert blk["session"]["K4"]["median"] > blk["session"]["K2"]["median"]


def test_a_ratio_of_one_makes_the_placebo_uninformative_and_prints_no_saving_in_aa():
    batches = _alike(1.0)
    blk = r21.fixture_block("spread20", batches, ("D",), _draws(batches, own=1.0), np.random.default_rng(5))
    assert not blk["P1"]["informative"] and blk["P1"]["verdict"] == "NOT INFORMATIVE"
    assert blk["P3"]["printed_share"]["K4"] <= 0.10 and blk["P3"]["passes"]


def test_a_confident_wrong_prior_prints_a_false_saving_in_the_null():
    # outside ratios all near 0.75 while the A/A pseudo-sessions have a true ratio of 1: K4 follows the prior and prints a saving
    batches = _alike(0.75)
    blk = r21.fixture_block("spread20", batches, ("D",), _draws(batches, own=0.75), np.random.default_rng(6))
    assert blk["P3"]["printed_share"]["K4"] > 0.5 and blk["P3"]["passes"] is False
    assert blk["P3"]["printed_share"]["K2"] <= 0.10         # the local ratio finds the true ratio of 1 in the null
    assert blk["signed_median_session"]["K0"] < -0.2       # a placebo understates a fresh run by a quarter here


def test_the_derivation_check_tracks_the_simulation():
    batches = _alike(1.5, noise=0.35, seed=11)
    blk = r21.fixture_block("spread20", batches, ("D",), _draws(batches, own=1.5), np.random.default_rng(8))
    assert 0.5 < blk["D1"]["ratio"] < 2.0
    assert blk["D1"]["median"] > 0 and blk["D1"]["s_g"] > 0 and blk["D1"]["s_f"] > 0
    assert blk["D2"]["expected"] == {"n3_over_n9": pytest.approx(np.sqrt(3)), "n6_over_n9": pytest.approx(np.sqrt(1.5))}
    assert blk["D2"]["median_by_n"]["3"] >= blk["D2"]["median_by_n"]["9"]


def test_the_score_assembles_both_fixtures_and_a_verdict():
    batches = _alike(1.5, noise=0.2)
    pa = {"call_ratios": [{"id": i, "ratio_low": 1.5} for i in r21.POOL_IDS]}
    r17 = {"R1": {"median_within_user_cv_calls": 1.5}}
    res = r21.score(batches, pa, r17)
    assert set(res["fixtures"]) == {"confirm3", "spread20"}
    assert set(res["verdicts"]) >= {"estimator", "derivation", "primary"}
    assert set(res["sample_size"]) == {"confirm3", "spread20", "real_users_round17"}
    assert res["sample_size"]["real_users_round17"]["s"] == pytest.approx(np.sqrt(np.log(1 + 1.5 ** 2)))
    assert set(res["draws"]) == set(r21.POOL_IDS) | {"confirm3", "spread20"}
    assert res["outside_loo"]["coverage"] >= 0.0
