"""Round 6 (addendum G): tests on synthetic data only, written before the real scoring run. Includes an independent loop reimplementation of the
estimator, a check of the mixture boundary by simulation, and known-truth checks of each stress design."""
import json
import math

import numpy as np
import pytest
from _recompute import same

pytest.importorskip("scipy")

from bench.optimizer_lab import baseline_estimate as be            # noqa: E402
from bench.optimizer_lab import baseline_estimate_r5 as r5         # noqa: E402
from bench.optimizer_lab import baseline_estimate_r6 as r6         # noqa: E402

RNG = np.random.default_rng(23)


def run(set_, group, role, rep, usd):
    u = usd * 1e5
    return be._run(set_, group, "bugfix", role, rep, usd * 1e3, usd * 3e5, u, usd, role == "cand", 4)


def synth_runs(set_, n_groups, ratio=0.8, sd_task=0.2, sd_run=0.08, n_base=3, n_cand=3, n_null=2):
    runs = []
    for i in range(n_groups):
        g = f"{set_}-t{i}"
        a = RNG.normal(0, sd_task)
        for j in range(n_base):
            runs.append(run(set_, g, "base", j, math.exp(a + RNG.normal(0, sd_run))))
        for j in range(n_cand):
            runs.append(run(set_, g, "cand", j, ratio * math.exp(a + RNG.normal(0, sd_run))))
        for j in range(n_null):
            runs.append(run(set_, g, "null", j, math.exp(a + RNG.normal(0, sd_run))))
    return runs


def synth_pool(sets):
    runs = []
    for s, k, kw in sets:
        runs += synth_runs(s, k, **kw)
    return r5.Pool(runs, {})


ALL_SETS = [("PUB-HELP", 2, {"n_base": 4, "n_cand": 4, "n_null": 0, "sd_task": 0.4}), ("PUB-NULL", 2, {"ratio": 1.0, "n_base": 4, "n_cand": 4, "n_null": 0}),
            ("FIX-1T", 12, {}), ("FIX-SEQ", 6, {}), ("FIX-1RUN", 24, {}), ("FIX-C3", 24, {})]


def aa_population(units=20, sd_task=0.3, sd_run=0.1):
    pool = synth_pool([("FIX-1RUN", units, {"ratio": 1.0, "sd_task": sd_task, "sd_run": sd_run})])
    return r6.build_populations(pool)["FIX-1RUN"]


# ----------------------------------------------------------------------------- estimator and formulas

def test_exact_t_quantiles_are_never_above_the_round5_table():
    for df in range(2, 121):
        exact, table = float(r6.t_ppf(0.95, df)), be.t95(df)
        assert table >= exact - 1e-3 and table - exact < 0.15


def test_h0_batch_matches_an_independent_loop_implementation():
    D, n = 12, 14
    Y = np.abs(RNG.normal(size=(D, n, 3))) + 0.5
    is_t = RNG.random((D, n)) < 0.5
    is_t[0] = [True] * 2 + [False] * 12                                   # abstains: two sessions in one arm
    est = r6.h0_batch(Y, is_t)
    for d in range(D):
        yt, yb = Y[d][is_t[d]], Y[d][~is_t[d]]
        if len(yt) < 3 or len(yb) < 3:
            assert not est["ok"][d].any()
            continue
        for k in range(3):
            mt, mb = sum(yt[:, k]) / len(yt), sum(yb[:, k]) / len(yb)
            vt = sum((v - mt) ** 2 for v in yt[:, k]) / (len(yt) - 1)
            vb = sum((v - mb) ** 2 for v in yb[:, k]) / (len(yb) - 1)
            se = math.sqrt(vt / (len(yt) * mt ** 2) + vb / (len(yb) * mb ** 2))
            t = float(r6.t_ppf(0.95, min(len(yt), len(yb)) - 1))
            lr = math.log(mt / mb)
            assert est["ok"][d, k]
            assert est["s"][d, k] == pytest.approx(1 - math.exp(lr))
            assert est["lo"][d, k] == pytest.approx(1 - math.exp(lr + t * se))
            assert est["hi"][d, k] == pytest.approx(1 - math.exp(lr - t * se))


def test_h0_batch_agrees_with_round_5_point_estimate_and_se():
    Y = np.abs(RNG.normal(size=(1, 16, 5))) + 1
    is_t = np.array([[True] * 7 + [False] * 9])
    a, b = r6.h0_batch(Y, is_t), r5.h0_all(Y[0], is_t[0])
    assert np.allclose(a["s"][0], b["s"]) and np.allclose(a["se"][0], b["se"])
    assert np.allclose(a["lo"][0], b["lo"], atol=2e-3) and np.allclose(a["hi"][0], b["hi"], atol=2e-3)      # same range up to the table's rounding of t


def test_mixture_boundary_has_ever_crossing_rate_at_most_alpha():
    """Gaussian random walks: P(exists t <= T with |S_t| >= sqrt((t + rho) log((t + rho) / (rho alpha^2)))) <= alpha."""
    T, W = 1500, 6000
    steps = np.random.default_rng(3).standard_normal((W, T))
    S = np.cumsum(steps, axis=1)
    t = np.arange(1, T + 1)
    bound = np.sqrt((t + r6.RHO) * np.log((t + r6.RHO) / (r6.RHO * r6.ALPHA ** 2)))
    crossed = (np.abs(S) >= bound).any(axis=1).mean()
    assert crossed <= r6.ALPHA + 0.012
    assert crossed > 0.005                                                # not vacuous: it does cross sometimes


def test_mix_multiplier_is_about_one_point_six_five_times_pointwise_near_48():
    m = float(r6.mix_mult(48))
    assert 2.6 < m < 2.9
    assert 1.5 < m / float(r6.t_ppf(0.95, 47)) < 1.8
    assert float(r6.mix_mult(24)) > float(r6.t_ppf(0.95, 23))


def test_assignment_schemes():
    rng = np.random.default_rng(5)
    ex = r6.assignment("exact", 24, 0.75, rng, 50)
    assert (ex.sum(1) == 18).all()
    assert abs(r6.assignment("coin", 40, 0.25, rng, 2000).mean() - 0.25) < 0.02
    alt = r6.assignment("alt", 10, 0.5, rng, 30)
    assert (alt[:, 1:] != alt[:, :-1]).all() and (alt.sum(1) == 5).all()
    ba = r6.assignment("ba", 24, 0.5, rng, 4)
    assert (ba[:, :12] == False).all() and (ba[:, 12:] == True).all()      # noqa: E712
    with pytest.raises(ValueError):
        r6.assignment("nope", 4, 0.5, rng, 1)


# ----------------------------------------------------------------------------- populations

def test_population_truth_and_session_cv_match_brute_force():
    runs = []
    vals = {"u0": ([2.0, 4.0], [1.0, 3.0]), "u1": ([10.0, 14.0], [5.0, 9.0]), "u2": ([6.0, 6.0], [3.0, 3.0])}
    for g, (b, c) in vals.items():
        for j, v in enumerate(b):
            runs.append(run("FIX-C3", g, "base", j, v))
        for j, v in enumerate(c):
            runs.append(run("FIX-C3", g, "cand", j, v))
    pop = r6.build_populations(r5.Pool(runs, {}))["FIX-C3"]["real"]
    usd = r6.QI["usd"]
    mb = np.mean([np.mean(b) for b, _ in vals.values()])
    mc = np.mean([np.mean(c) for _, c in vals.values()])
    assert pop.s_pop("cand", "base")[usd] == pytest.approx(1 - mc / mb)
    # one session = uniform unit, then uniform run (sample variance within unit uses ddof=1 for the run noise)
    allv = [(np.mean(b), np.var(b, ddof=1)) for b, _ in vals.values()]
    second = np.mean([v + m ** 2 for m, v in allv])
    cv = math.sqrt(second - mb ** 2) / mb
    assert pop.session_cv("base")[usd] == pytest.approx(cv)


def test_views_keep_only_units_that_have_both_roles_and_mixes_pool_units():
    runs = synth_runs("FIX-1RUN", 5) + synth_runs("FIX-C3", 4, n_null=0) + synth_runs("PUB-HELP", 2, n_null=0)
    pops = r6.build_populations(r5.Pool(runs, {}))
    assert pops["FIX-1RUN"]["repeat"].U == 5 and "repeat" not in pops["FIX-C3"]
    assert pops["MIX-FIX"]["real"].U == 9 and pops["MIX-ALL"]["real"].U == 11
    assert "repeat" not in pops["MIX-FIX"]


def test_observe_draws_from_the_assigned_arm_only():
    runs = []
    for i in range(4):
        for j in range(3):
            runs.append(run("FIX-C3", f"g{i}", "base", j, 1.0 + i))
            runs.append(run("FIX-C3", f"g{i}", "cand", j, 100.0 + i))
    pop = r6.build_populations(r5.Pool(runs, {}))["FIX-C3"]["real"]
    rng = np.random.default_rng(1)
    idx = rng.integers(0, 4, size=(30, 12))
    is_t = rng.random((30, 12)) < 0.5
    Y = r6.observe(pop, idx, is_t, "cand", "base", rng)[..., r6.QI["usd"]]
    assert (Y[is_t] > 50).all() and (Y[~is_t] < 50).all()
    names = [int(g[1]) for _, g in pop.keys]
    assert (np.floor(np.where(is_t, Y - 100, Y - 1)).astype(int) == np.array(names)[idx]).all()


# ----------------------------------------------------------------------------- G0, G2, G4 designs

def test_population_truth_coverage_is_nominal_on_a_known_population():
    pop = r6.build_populations(synth_pool([("FIX-1RUN", 24, {"ratio": 0.8})]))["FIX-1RUN"]
    for scheme in ("exact", "coin"):
        row = r6.coverage_cell(pop["real"], "real", 24, 0.5, scheme, np.random.default_rng(2), 1500, replace=True, qidx=[r6.QI["usd"]])
        s = row["stats"]["usd"]
        assert 0.85 <= s["n_cov"] / s["n_ok"] <= 0.98
    aa = r6.coverage_cell(pop["aa"], "aa", 24, 0.5, "coin", np.random.default_rng(3), 1500, replace=True, qidx=[r6.QI["usd"]])["stats"]["usd"]
    assert aa["n_false"] / aa["n_ok"] < 0.09 and aa["n_false_loss"] / aa["n_ok"] < 0.09


def test_random_assignment_survives_drift_and_before_after_does_not():
    pop = aa_population()["aa"]
    q = [r6.QI["usd"]]
    delta = math.log(1.5)
    coin = r6.coverage_cell(pop, "aa", 24, 0.5, "coin", np.random.default_rng(4), 1500, replace=True, delta=delta, qidx=q)["stats"]["usd"]
    ba = r6.coverage_cell(pop, "aa", 24, 0.5, "ba", np.random.default_rng(4), 1500, replace=True, delta=delta, qidx=q)["stats"]["usd"]
    sig = lambda s: (s["n_false"] + s["n_false_loss"]) / s["n_ok"]                   # noqa: E731
    assert sig(coin) < 0.15
    assert sig(ba) > 0.30
    assert ba["n_false_loss"] > ba["n_false"]                       # Carpool runs later in time, drift raises costs: a false loss, not a false saving


def test_session_cv_formula_gives_the_simulated_half_width_for_a_mixed_population():
    sets = [("FIX-1T", 12, {"sd_task": 0.8}), ("FIX-C3", 24, {"sd_task": 0.3})]
    pops = r6.build_populations(synth_pool(sets))
    row = r6.coverage_cell(pops["MIX-FIX"]["real"], "real", 48, 0.5, "coin", np.random.default_rng(6), 3000, replace=True, qidx=[r6.QI["usd"]])
    sim, ana = row["stats"]["usd"]["median_half"], row["analytic"]["usd"]
    assert abs(ana / sim - 1) < 0.15


# ----------------------------------------------------------------------------- G1

def test_continuous_looks_inflate_false_savings_and_the_schedule_and_sequence_control_them():
    pop = aa_population(units=30)["aa"]
    res = r6.g1_cell(pop, "aa", np.random.default_rng(9), 1500, [r6.QI["usd"]])
    f = {p: res[p]["usd"]["ever_false"] / res[p]["usd"]["paths"] for p in ("P0", "P1", "P2", "P3", "P4")}
    assert f["P0"] < 0.09                                          # one look: about 5% one-sided
    assert f["P1"] > 0.15                                          # every session: much worse
    assert f["P2"] > f["P0"]                                       # three uncorrected looks
    assert f["P3"] < 0.07 and f["P4"] < 0.07                       # union bound, mixture-shaped multiplier
    assert res["P1"]["usd"]["ever_false_shown"] <= res["P1"]["usd"]["ever_false"]
    assert 1.5 < res["width_ratio_p4_over_pointwise"]["usd"]["48"] < 1.9
    assert res["P1"]["usd"]["miss_at_24"] / res["P1"]["usd"]["valid_at_24"] < 0.13        # pointwise coverage at one look is about nominal


def test_sequential_inputs_equal_a_direct_h0_at_each_look():
    pop = aa_population(units=10)["aa"]
    rng = np.random.default_rng(12)
    sp = r6.sequential_paths(pop, "aa", 30, 0.5, rng, 5, [r6.QI["usd"], r6.QI["total"]])
    rng = np.random.default_rng(12)                                # same stream, directly
    idx = rng.integers(0, pop.U, size=(5, 30))
    is_t = rng.random((5, 30)) < 0.5
    Y = r6.observe(pop, idx, is_t, "base", "base", rng)[..., [r6.QI["usd"], r6.QI["total"]]]
    Y = Y / Y.reshape(-1, 2).mean(0)
    for n in (10, 20, 30):
        est = r6.h0_batch(Y[:, :n], is_t[:, :n])
        ok = sp["ok"][:, n - 1]
        assert (ok == est["ok"]).all()
        assert np.allclose(sp["lr"][:, n - 1][ok], est["lr"][ok]) and np.allclose(sp["se"][:, n - 1][ok], est["se"][ok])


def test_claim_g1_verdict_rules():
    def row(pop, view, false, miss, null, wr=1.6, p1_false=None):
        r = {p: {"usd": {"paths": 1000, "ever_miss": miss, "ever_false": false, "ever_false_shown": false // 2, "null": null}} for p in ("P0", "P1", "P2", "P3", "P4")}
        if p1_false is not None:
            r["P1"]["usd"]["ever_false"] = p1_false
        r["width_ratio_p4_over_pointwise"] = {"usd": {"48": wr}}
        return {"pop": pop, "view": view, "res": r}
    good = [row("A", "aa", 30, 0, True, p1_false=300), row("A", "real", 0, 80, False), row("B", "aa", 40, 0, True, p1_false=350), row("B", "real", 0, 90, False)]
    c = r6.claim_g1(good, "usd")
    assert c["G1b_schedule_P3"] == "SUPPORTED" and c["G1c_sequence_P4"] == "SUPPORTED" and c["G1a"] == "CONFIRMED"
    assert c["P1_ever_false_null"] == pytest.approx(0.325) and c["P3"]["ever_false_null"] == pytest.approx(0.035)
    no_hazard = [row("A", "aa", 30, 0, True, p1_false=60), row("A", "real", 0, 80, False)]
    assert r6.claim_g1(no_hazard, "usd")["G1a"] == "NOT CONFIRMED"
    bad_false = [row("A", "aa", 30, 0, True), row("A", "real", 0, 80, False), row("B", "aa", 200, 0, True), row("B", "real", 0, 90, False)]
    c = r6.claim_g1(bad_false, "usd")
    assert c["G1b_schedule_P3"] == "NOT SUPPORTED" and c["G1c_sequence_P4"] == "NOT SUPPORTED"          # pooled 0.115 > 0.07, and B alone is 0.20 > 0.12
    bad_miss = [row("A", "aa", 30, 0, True), row("A", "real", 0, 200, False)]
    assert r6.claim_g1(bad_miss, "usd")["G1b_schedule_P3"] == "NOT SUPPORTED"
    wide = [row("A", "aa", 30, 0, True, wr=2.4), row("A", "real", 0, 80, False, wr=2.4)]
    assert r6.claim_g1(wide, "usd")["G1c_sequence_P4"] == "NOT SUPPORTED" and r6.claim_g1(wide, "usd")["G1b_schedule_P3"] == "SUPPORTED"


# ----------------------------------------------------------------------------- G3

def test_override_policy_truth_matches_brute_force_and_as_treated_is_biased():
    pool = synth_pool([("FIX-1RUN", 24, {"ratio": 0.7, "sd_task": 0.8, "sd_run": 0.05})])
    pop = r6.build_populations(pool)["FIX-1RUN"]["real"]
    q = [r6.QI["usd"]]
    D, n, o = 4000, 48, 0.5
    cell = r6.g3_cell(pop, n, o, np.random.default_rng(14), D, q)
    base_m = pop.mean["base"][:, r6.QI["usd"]]
    hard = base_m > np.median(base_m)
    m_t = pop.mean["cand"][:, r6.QI["usd"]]
    m_z0 = np.where(hard, (1 - o) * base_m + o * m_t, base_m)
    assert cell["truth_itt"]["usd"] == pytest.approx(1 - m_t.mean() / m_z0.mean())
    assert cell["truth_itt"]["usd"] < cell["truth_full"]["usd"]                    # the policy saving is diluted by overriding
    assert cell["override_share_of_holdout"] == pytest.approx(o * hard.mean(), abs=0.03)
    itt, at = cell["itt_vs_policy"]["usd"], cell["at_vs_full"]["usd"]
    assert itt["n_cov"] / itt["n_ok"] >= 0.85
    assert at["n_cov"] / at["n_ok"] < 0.80                                         # hard tasks moved into the Carpool arm
    assert at["median_bias"] < -0.02                                               # as-treated understates the saving


def test_no_override_makes_itt_and_as_treated_identical():
    pop = r6.build_populations(synth_pool([("FIX-1RUN", 12, {})]))["FIX-1RUN"]["real"]
    cell = r6.g3_cell(pop, 24, 0.0, np.random.default_rng(1), 300, [r6.QI["usd"]])
    assert cell["itt_vs_policy"]["usd"] == cell["at_vs_full"]["usd"]
    assert cell["truth_itt"]["usd"] == pytest.approx(cell["truth_full"]["usd"])


# ----------------------------------------------------------------------------- G5

def test_known_truth_stream_has_nominal_coverage_unless_costs_are_heavy_tailed():
    mid = r6.g5_cell(0.8, 0.8, 48, np.random.default_rng(1), 3000)
    assert r6.G5_COV[0] <= mid["coverage"] <= r6.G5_COV[1]
    null = r6.g5_cell(0.3, 1.0, 48, np.random.default_rng(2), 3000)
    assert r6.G5_FALSE[0] <= null["false_saving"] <= r6.G5_FALSE[1]
    assert abs(mid["analytic_half"] / mid["median_half"] - 1) < 0.15
    heavy = r6.g5_cell(1.2, 0.8, 24, np.random.default_rng(3), 3000)
    assert heavy["coverage"] < mid["coverage"]                                      # the delta-method range degrades with a heavy tail


def test_claim_g5_rules():
    def c(sigma, R, n, cov, fa):
        return {"sigma_task": sigma, "R": R, "n": n, "coverage": cov, "false_saving": fa}
    cells = [c(0.3, 0.8, 24, 0.90, 0.0), c(0.3, 1.0, 24, 0.9, 0.05), c(1.2, 0.8, 24, 0.80, 0.0)]
    r = r6.claim_g5(cells)
    assert r["G5a"] == "SUPPORTED" and r["G5b_prediction_below_0.86"]
    cells[0] = c(0.3, 0.8, 24, 0.84, 0.0)
    assert r6.claim_g5(cells)["G5a"] == "NOT SUPPORTED"
    cells[0], cells[1] = c(0.3, 0.8, 24, 0.9, 0.0), c(0.3, 1.0, 24, 0.9, 0.12)
    assert r6.claim_g5(cells)["G5a"] == "NOT SUPPORTED"


# ----------------------------------------------------------------------------- claim rules and pipeline

def _cell(pop, n, view, cov, valid=1000, false=0, truth=0.2, shown=500, cov_shown=None, p=0.5):
    return {"pop": pop, "n": n, "p": p, "view": view, "scheme": "coin", "delta": 0.0, "analytic": {"usd": 0.1},
            "stats": {"usd": {"draws": valid, "n_ok": valid, "n_cov": cov, "n_false": false, "n_false_loss": 0, "n_shown": shown,
                              "n_cov_shown": cov_shown if cov_shown is not None else int(cov * shown / valid), "median_half": 0.1, "truth": truth}}}


def test_claim_cover_thresholds():
    ok = [_cell("A", 24, "real", 920), _cell("B", 24, "real", 910), _cell("A", 24, "aa", 900, false=40, truth=0.0), _cell("B", 24, "aa", 900, false=50, truth=0.0)]
    assert r6.claim_cover(ok, "usd")["verdict"] == "SUPPORTED"
    low = ok + [_cell("C", 24, "real", 700)]                                            # one cell below 0.75 with 1000 valid
    c = r6.claim_cover(low, "usd")
    assert not c["coverage_ok"] and c["verdict"] == "NOT SUPPORTED"
    noisy = [ok[0], ok[1], _cell("A", 24, "aa", 900, false=300, truth=0.0)]
    assert not r6.claim_cover(noisy, "usd")["false_ok"]
    few = [_cell("A", 24, "real", 920, valid=1000, shown=100)]
    assert not r6.claim_cover(few, "usd")["shown_ok"]                                    # fewer than 200 shown experiments
    assert r6.claim_cover([_cell("A", 6, "real", 10, valid=1000)], "usd")["nonnull_cells"] == 0   # n below 12 is not gated


def test_claim_g2_uses_only_the_registered_conditions():
    cells = []
    for pop in ("A", "B"):
        for n in (24, 48):
            for scheme, delta in (("coin", math.log(2)), ("ba", math.log(1.5)), ("alt", math.log(2))):
                cells.append({**_cell(pop, n, "real", 910), "scheme": scheme, "delta": delta})
                cells.append({**_cell(pop, n, "aa", 900, false=40, truth=0.0), "scheme": scheme, "delta": delta})
    cells = [dict(c, stats={"usd": dict(c["stats"]["usd"], n_false_loss=(400 if c["scheme"] == "ba" and c["view"] == "aa" else 0))}) for c in cells]
    r = r6.claim_g2(cells, "usd")
    assert r["G2a_randomization_survives_drift"] == "SUPPORTED" and r["G2b_before_after_fails"] == "SUPPORTED"
    # one cell far below 0.75 does not fail G2a while the pooled coverage stays at or above 0.85 (the registered text has no worst-cell clause) ...
    cells.append({**_cell("A", 24, "real", 700), "scheme": "coin", "delta": math.log(2)})
    pooled_cov = r6.claim_cover([c for c in cells if c["scheme"] == "coin"], "usd")
    assert not pooled_cov["coverage_ok"] and pooled_cov["pooled_coverage"] >= 0.85            # claim_cover would have failed it
    assert r6.claim_g2(cells, "usd")["G2a_randomization_survives_drift"] == "SUPPORTED"
    # ... and a pooled coverage under 0.85 does
    cells += [{**_cell("B", 24, "real", 700), "scheme": "coin", "delta": math.log(2)} for _ in range(3)]
    assert r6.claim_g2(cells, "usd")["G2a_randomization_survives_drift"] == "NOT SUPPORTED"
    # a population above 0.20 false saving fails it too
    worse = [c for c in cells if not (c["pop"] == "B" and c["view"] == "real" and c["stats"]["usd"]["n_cov"] == 700)]
    worse = [dict(c, stats={"usd": dict(c["stats"]["usd"], n_false=(300 if c["pop"] == "B" and c["view"] == "aa" and c["scheme"] == "coin" else c["stats"]["usd"]["n_false"]))}) for c in worse]
    assert r6.claim_g2(worse, "usd")["G2a_randomization_survives_drift"] == "NOT SUPPORTED"


def test_pipeline_on_synthetic_runs_and_claim_structure():
    runs = []
    for s, k, kw in ALL_SETS:
        runs += synth_runs(s, k, **kw)
    res = r5._clean(r6.score(runs, draws=40, draws_g5=60))
    json.dumps(res)
    assert set(res["claims"]) == {"G0", "G1", "G2", "G3", "G4", "G5"}
    assert set(res["populations"]) == {"PUB-HELP", "PUB-NULL", "FIX-1T", "FIX-SEQ", "FIX-1RUN", "FIX-C3", "MIX-FIX", "MIX-ALL"}
    for q in r6.GATED_Q:
        assert res["claims"]["G0"]["coin"][q]["verdict"] in ("SUPPORTED", "NOT SUPPORTED")
        assert res["claims"]["G1"][q]["G1b_schedule_P3"] in ("SUPPORTED", "NOT SUPPORTED")
        assert res["claims"]["G2"][q]["G2a_randomization_survives_drift"] in ("SUPPORTED", "NOT SUPPORTED")
        assert res["claims"]["G3"][q]["G3a_itt_covers_policy"] in ("SUPPORTED", "NOT SUPPORTED")
        assert res["claims"]["G4"]["MIX-ALL"][q]["verdict"] in ("SUPPORTED", "NOT SUPPORTED")
    assert res["claims"]["G5"]["G5a"] in ("SUPPORTED", "NOT SUPPORTED")
    assert res["planning"]["MIX-FIX"]["usd"]["sessions_for_10pts_p50"] > res["planning"]["MIX-FIX"]["usd"]["sessions_for_5pts_p50"] / 5
    # the same seed gives the same result
    again = r5._clean(r6.score(runs, draws=40, draws_g5=60))
    assert json.dumps(again, sort_keys=True) == json.dumps(res, sort_keys=True)


def test_committed_result_has_no_private_text():
    path = be.RES / "baseline-estimate-r6.json"
    if not path.exists():
        pytest.skip("round 6 not scored yet")
    text = path.read_text()
    for needle in ("/tmp/", "/home/", "/root/", "scratchpad", "session_", "@"):
        assert needle not in text
    d = json.loads(text)
    assert d["plan_sha256"] and d["draws"] >= 1000
    assert set(d["claims"]) == {"G0", "G1", "G2", "G3", "G4", "G5"}


def test_rerunning_the_scoring_reproduces_the_committed_claims_and_cells():
    path = be.RES / "baseline-estimate-r6.json"
    if not path.exists():
        pytest.skip("round 6 not scored yet")
    committed = json.loads(path.read_text())
    again = r6.run(None)
    for key in ("claims", "g0", "g1", "g2", "g3", "g4", "g5", "planning", "populations"):
        assert same(json.loads(json.dumps(again[key])), committed[key], path=key)
    assert again["runs_file_sha256"] == committed["runs_file_sha256"]
