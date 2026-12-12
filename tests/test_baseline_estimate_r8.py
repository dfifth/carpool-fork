"""Round 8 (addendum I): tests on synthetic data only, written before the real scoring run. The synthetic sessions follow the model of the
derivation exactly (session start S0, task work E_j, a shared session that reuses some of it), so the identity must be recovered, a
deliberately wrong estimator must fail, and the gates must sit where the plan says. The last tests read the committed result."""
import json
import math
import random
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r8 as r8

LAUNCH = {"U": 100.0, "out": 100.0, "cr": r8.L_CR, "calls": r8.L_CALLS}


# ----- synthetic files (same shape as results/one-task-implement.json and seq-sessions-implement.json) --------------------

def task_names(n):
    return [f"t{i:02d}" for i in range(n)]


def fresh(E, o, C, k):
    """A one-task run: the launch turn plus the task from nothing."""
    return {"U": 100 + E, "output": 100 + o, "cache_read": r8.L_CR + C, "calls": 1 + k}


def make_data(n=6, n_sessions=4, E=7500.0, o=1000.0, C=180000.0, k=3, reuse=0.45, sizes=None, noise=0.0, seed=1,
              arms=("default", "low"), reps=4, launch_u=100.0, outlier=None):
    """Task j has work E*s_j. A one-task run costs fresh(...). In a session task 1 costs the same work (rows exclude the launch turn)
    and a later task costs (1 - reuse) of it. Session sessions rotate which task comes first."""
    rng = random.Random(seed)
    sizes = sizes or [1.0] * n
    names = task_names(n)
    per_run, per_task_run = [], []
    for arm in arms:
        for j, t in enumerate(names):
            for r in range(reps):
                f = 1 + (rng.random() - 0.5) * 2 * noise
                row = fresh(E * sizes[j] * f, o * sizes[j], C * sizes[j], k)
                if outlier and arm == outlier["arm"] and j == outlier["task"] and r == 0:
                    row = fresh(E * sizes[j] * 2.1, o * sizes[j] * 3, C * sizes[j] * 1.8, 7)
                per_run.append({"arm": arm, "task": t, **row})
        for si in range(n_sessions):
            label = f"s{si + 1 + (0 if arm == arms[0] else n_sessions)}"
            order = [(si + p) % n for p in range(n)]
            for p, j in enumerate(order):
                f = 1 + (rng.random() - 0.5) * 2 * noise
                share = 1.0 if p == 0 else 1 - reuse
                per_task_run.append({"arm": arm, "session": label, "position": p, "task": names[j],
                                     "U": E * sizes[j] * f * share, "output": o * sizes[j] * share,
                                     "cache_read": C * sizes[j] * (1.0 if p == 0 else 1.15), "calls": k})
    per_arm = {a: {"launch_U_per_session": launch_u} for a in arms}
    return {"per_run": per_run}, {"per_task_run": per_task_run, "per_arm": per_arm}


def write(tmp_path, one, seq):
    (tmp_path / r8.ONE_FILE).write_text(json.dumps(one))
    (tmp_path / r8.SEQ_FILE).write_text(json.dumps(seq))
    return tmp_path


# ----- quantities and data handling -------------------------------------------------------------------------------------

def test_derive_keeps_the_quantities_apart_and_prices_the_bill():
    d = r8.derive({"U": 10000, "out": 1000, "cr": 200000, "calls": 4})
    assert d["uncached"] == 9000 and d["total"] == 210000
    assert d["bill"] == pytest.approx(4e-6 * (1.25 * 9000 + 0.05 * 200000 + 5 * 1000))


def test_sessions_come_in_label_order_and_position_order():
    rows = [{"arm": "a", "session": s, "position": p, "task": "t", "U": 1000 * int(s[1:]) + p, "output": 1, "cache_read": 1, "calls": 1}
            for s in ("s10", "s2", "s9") for p in (2, 0, 1)]
    got = r8.sessions({"per_task_run": rows}, "a")
    assert list(got) == ["s2", "s9", "s10"]
    assert [r["U"] for r in got["s9"]] == [9000, 9001, 9002]


def test_truth_is_the_sum_of_task_means_and_the_median_ignores_a_retry_run():
    one, _ = make_data(n=3, outlier={"arm": "default", "task": 0})
    by = r8.one_task_runs(one, "default")
    mean_t, med_t = r8.truth(by), r8.truth(by, r8.median)
    assert mean_t["U"] > med_t["U"] * 1.01
    clean = r8.truth(r8.one_task_runs(make_data(n=3)[0], "default"))
    assert med_t["U"] == pytest.approx(clean["U"])
    assert clean["U"] == pytest.approx(3 * (100 + 7500))


def test_launch_reads_the_arm_summary_and_the_frozen_constants():
    _, seq = make_data(launch_u=135.2)
    L = r8.launch(seq, "low")
    assert L["U"] == 135.2 and L["out"] == 135.2 and L["cr"] == 76250.0 and L["calls"] == 1.0


def test_frozen_constants_are_the_registered_ones():
    assert (r8.SIGMA_R, r8.L_CR, r8.L_CALLS, r8.DETECT_R, r8.FLAG_CALLS, r8.NULL_SEED) == (0.07, 76250.0, 1.0, 0.85, 3, 8)
    assert (r8.DEV_ARM, r8.HELD_ARM) == ("default", "low")
    assert (r8.H1_MED, r8.H1_MAX, r8.H1_D_MED, r8.H1_D_MAX) == (0.10, 0.20, 6.0, 12.0)
    assert (r8.H2_MEAN, r8.H2_MAX, r8.H2_POOL4, r8.H3_FALSE, r8.H4_NULL, r8.H6_MIN) == (0.05, 0.10, 0.05, 0.05, 0.85, 0.25)
    assert r8.H5 == {"out": (0.15, 0.30), "cr": (0.10, 0.20), "total": (0.10, 0.20), "bill": (0.12, 0.25)}
    assert r8.H7_WITHIN == pytest.approx(0.1429, abs=1e-4) and r8.H7_COUNT == 3


# ----- the identity -----------------------------------------------------------------------------------------------------

def test_b1_recovers_the_one_task_total_when_tasks_are_alike():
    one, seq = make_data()
    ev = r8.evaluate_arm(one, seq, "default", draws=200)
    for c in ev["sessions"]:
        for k in r8.KEYS:
            assert c["e"][k] == pytest.approx(0, abs=1e-9), k
        assert c["d_points"] == pytest.approx(0, abs=1e-9)
        assert c["b3_e"]["U"] == pytest.approx(0, abs=1e-9) and c["b2_pool_all_e"]["U"] == pytest.approx(0, abs=1e-9)
        # true saving of the synthetic design: later tasks cost 55% of the first
        assert c["saving_true"] == pytest.approx(1 - (100 + 7500 + 5 * 7500 * 0.55) / (6 * 7600), abs=1e-9)


def test_b1_error_does_not_shrink_with_the_number_of_tasks():
    """The same first task is counted n times: a first task 10% above its mean gives +10% error at every n."""
    errs = []
    for n in (2, 6, 12):
        one, seq = make_data(n=n)
        for r in seq["per_task_run"]:
            if r["arm"] == "default" and r["position"] == 0:
                r["U"] *= 1.10
        errs.append(r8.evaluate_arm(one, seq, "default", draws=50)["sessions"][0]["e"]["U"])
    assert all(e == pytest.approx(0.10 * 7500 / 7600, abs=1e-6) for e in errs)


def test_b1_equals_n_times_first_task_plus_launch_and_b2_with_one_session_equals_b1():
    rows = [{"U": 7000.0, "out": 900.0, "cr": 1.8e5, "calls": 3.0}, {"U": 4000.0, "out": 800.0, "cr": 2e5, "calls": 3.0}]
    est = r8.b1(rows, LAUNCH, 5)
    assert est["U"] == 5 * (7000 + 100) and est["cr"] == 5 * (1.8e5 + r8.L_CR) and est["calls"] == 5 * 4
    assert r8.b2([rows[0]], LAUNCH, 5) == est


def test_pooling_averages_the_first_tasks_and_cuts_the_noise():
    one, seq = make_data(noise=0.1, seed=3)
    ev = r8.evaluate_arm(one, seq, "default", draws=100)
    by_m = {m: [abs(c["e"]["U"]) for c in cs] for m, cs in ev["pooled"].items()}
    assert [len(by_m[str(m)]) for m in (1, 2, 3, 4)] == [4, 6, 4, 1]
    assert max(by_m["4"]) <= max(by_m["1"])
    rows = [[{"U": 7000.0, "out": 1, "cr": 1, "calls": 1}], [{"U": 8000.0, "out": 1, "cr": 1, "calls": 1}]]
    assert r8.b2([r[0] for r in rows], LAUNCH, 2)["U"] == 2 * (7500 + 100)


def test_the_additive_form_recovers_unequal_tasks_where_b1_does_not():
    """Tasks differ in size. B1 assumes every task is as big as the first; the additive form uses the session's own task costs and a
    history overhead, so it recovers the baseline when the overhead is stable."""
    sizes = [1.0, 0.6, 1.4, 0.8, 1.2, 1.0]
    one, seq = make_data(sizes=sizes)
    ev = r8.evaluate_arm(one, seq, "default", draws=50)
    b1_err = [abs(c["e"]["U"]) for c in ev["sessions"]]
    b3_err = [abs(c["b3_e"]["U"]) for c in ev["sessions"]]
    assert max(b1_err) > 0.05
    assert max(b3_err) < max(b1_err)


def test_a_later_task_and_the_mean_task_are_wrong_baselines():
    one, seq = make_data()
    ev = r8.evaluate_arm(one, seq, "default", draws=50)
    for c in ev["sessions"]:
        assert abs(c["p1_e"]["U"]) > 0.3 and abs(c["p2_e"]["U"]) > 0.15


# ----- detection, flag, interval ----------------------------------------------------------------------------------------

def rows_of(us, calls=None):
    calls = calls or [3.0] * len(us)
    return [{"U": u, "out": 1.0, "cr": 1.0, "calls": c} for u, c in zip(us, calls)]


def test_detection_threshold_is_a_ratio_of_later_to_first_cost():
    assert r8.detected(rows_of([8000, 4000, 4000, 4000]))
    assert r8.detected(rows_of([8000, 6800, 6800, 6800]))        # exactly 0.85
    assert not r8.detected(rows_of([8000, 6900, 6900, 6900]))
    assert r8.ratio(rows_of([8000, 4000, 2000])) == pytest.approx(0.375)


def test_flag_marks_a_first_task_that_needed_retries():
    assert r8.flagged(rows_of([1, 1, 1, 1], [7, 3, 3, 4]))       # 7 >= median(3, 3, 4) + 3
    assert r8.flagged(rows_of([1, 1, 1, 1], [6, 3, 3, 4]))       # exactly median + 3
    assert not r8.flagged(rows_of([1, 1, 1, 1], [5, 3, 3, 4]))
    assert not r8.flagged(rows_of([1, 1, 1], [3, 3, 3]))


def test_interval_is_log_symmetric_and_narrows_with_pooling():
    lo, hi = r8.interval(1000.0, 1)
    assert lo * hi == pytest.approx(1000.0 ** 2)
    assert hi / 1000 == pytest.approx(math.exp(1.645 * 0.07 * math.sqrt(1 + 1 / 24)))
    assert r8.sigma_m(4) < r8.sigma_m(1)
    lo4, hi4 = r8.interval(1000.0, 4)
    assert hi4 - lo4 < hi - lo


def test_saving_shown_is_zero_when_nothing_is_detected_or_the_first_task_is_flagged():
    L = {k: 0.0 for k in r8.RAW}
    T = r8.derive({"U": 48000, "out": 1, "cr": 1, "calls": 1})
    shared = [{"U": 8000.0, "out": 1.0, "cr": 1.0, "calls": 3.0}] + [{"U": 4000.0, "out": 1.0, "cr": 1.0, "calls": 3.0}] * 5
    c = r8.session_case("s1", shared, L, T, T, [shared])
    assert c["detected"] and not c["flagged"] and c["saving_shown"] == pytest.approx(1 - 28000 / 48000)
    alike = [{"U": 8000.0, "out": 1.0, "cr": 1.0, "calls": 3.0}] * 6
    c2 = r8.session_case("s2", alike, L, T, T, [alike])
    assert not c2["detected"] and c2["saving_shown"] == 0.0 and c2["saving_est"] == pytest.approx(0.0)
    retry = [dict(shared[0], calls=7.0)] + shared[1:]
    c3 = r8.session_case("s3", retry, L, T, T, [retry])
    assert c3["flagged"] and c3["saving_shown"] == 0.0


# ----- the null cases ---------------------------------------------------------------------------------------------------

def by_task_constant(n=6, u=7500.0, reps=4):
    return {f"t{i}": [{"U": u, "out": 1.0, "cr": 1.0, "calls": 4.0}] * reps for i in range(n)}


def test_null_cases_with_identical_runs_show_no_saving_and_cover_the_truth():
    by = by_task_constant()
    T = r8.truth(by)
    res = r8.null_cases(by, T, draws=300)
    assert res["false_saving_rate"] == 0 and res["detected_unflagged"] == 0
    assert res["coverage_unflagged"] == 1.0 and res["median_abs_shown_saving_points"] == 0.0


def test_null_cases_flag_a_retry_first_run_and_do_not_print_its_saving():
    by = by_task_constant()
    by["t0"] = by["t0"][:3] + [{"U": 15900.0, "out": 3.0, "cr": 2.0, "calls": 7.0}]
    T = r8.truth(by)
    res = r8.null_cases(by, T, draws=4000, seed=5)
    assert res["flagged"] > 0 and res["false_saving_rate"] == 0.0
    # without the flag the same first run would print a large false saving: the ratio is about 0.49
    zero = {k: 0.0 for k in r8.RAW}
    runs = [by["t0"][3]] + [by[f"t{i}"][0] for i in range(1, 6)]
    assert r8.detected(runs) and r8.saving(r8.actual(runs, zero)["U"], r8.b1(runs, zero)["U"]) > 0.3


def test_null_cases_are_reproducible_and_depend_on_the_seed():
    rng = random.Random(0)
    by = {f"t{i}": [{"U": 7500.0 * math.exp(rng.gauss(0, 0.3)), "out": 1.0, "cr": 1.0, "calls": 4.0} for _ in range(4)] for i in range(6)}
    T = r8.truth(by)
    a, b = r8.null_cases(by, T, 500, seed=1), r8.null_cases(by, T, 500, seed=1)
    assert a == b
    assert r8.null_cases(by, T, 500, seed=2) != a


def test_false_saving_rate_matches_the_normal_tail_for_noisy_first_tasks():
    """Six one-task runs with 7% noise and nothing shared: the estimated saving is positive when the first run is cheap. The rate of
    estimated savings of 10 points or more should be near the tail of the simulated distribution (derivation: about 5 to 9%)."""
    rng = random.Random(11)
    by = {f"t{i}": [{"U": 7500.0 * math.exp(rng.gauss(0, 0.07)), "out": 1.0, "cr": 1.0, "calls": 4.0} for _ in range(40)] for i in range(6)}
    res = r8.null_cases(by, r8.truth(by), draws=6000, seed=3)
    assert 0.0 <= res["false_saving_rate"] < 0.05           # the detection ratio filters most of the 10-point false savings
    assert res["coverage_unflagged"] > 0.85


def test_the_direct_measurement_floor_matches_the_run_noise():
    rng = random.Random(2)
    by = {f"t{i}": [{"U": 7500.0 * math.exp(rng.gauss(0, 0.07)), "out": 1, "cr": 1, "calls": 1} for _ in range(60)] for i in range(6)}
    f = r8.direct_floor(by, r8.truth(by), draws=3000)
    assert 0.015 < f["median_abs_e"] < 0.04                     # 0.07 / sqrt(6) = 2.9% sd; median |e| about 1.9%
    assert r8.direct_floor(by_task_constant(), r8.truth(by_task_constant()), draws=20)["median_abs_e"] == 0


# ----- the gates ---------------------------------------------------------------------------------------------------------

def fake_ev(e_u=(0.04, 0.05, 0.06, 0.07), d=(2, 3, 3, 4), detected=(True,) * 4, flagged=(False,) * 4, covered=(True,) * 4,
            null_false=0.02, null_cov=0.9, pooled3=(0.03, 0.04, 0.02, 0.03), pooled4=0.02, p=(0.4, 0.3), other=None):
    other = other or {"out": 0.05, "cr": 0.05, "total": 0.05, "bill": 0.05, "uncached": 0.05, "calls": 0.05}
    sessions = []
    for i in range(4):
        e = dict(other, U=e_u[i])
        sessions.append({"e": e, "d_points": d[i], "detected": detected[i], "flagged": flagged[i], "covered": covered[i], "ratio": 0.5,
                         "interval_saving": [0.3, 0.4], "p1_e": {"U": -p[0]}, "p2_e": {"U": -p[1]}})
    return {"sessions": sessions, "null": {"false_saving_rate": null_false, "coverage_unflagged": null_cov, "flagged": 10, "draws": 100},
            "pooled": {"1": [{"e": {"U": x}} for x in e_u], "3": [{"e": {"U": x}} for x in pooled3], "4": [{"e": {"U": pooled4}}]}}


def test_h1_gate_boundaries():
    assert r8.claim_h1(fake_ev(e_u=(0.1, 0.1, 0.1, 0.1), d=(6, 6, 6, 6)))["holds"]
    assert not r8.claim_h1(fake_ev(e_u=(0.11, 0.11, 0.11, 0.11)))["holds"]               # median above 10%
    assert not r8.claim_h1(fake_ev(e_u=(0.02, 0.03, 0.04, 0.21)))["holds"]               # max above 20%
    assert not r8.claim_h1(fake_ev(d=(7, 7, 7, 7)))["holds"]                              # median saving error above 6 points
    assert not r8.claim_h1(fake_ev(d=(1, 1, 1, 13)))["holds"]                             # max above 12 points


def test_h2_gate_needs_the_pool_of_three_and_of_four():
    assert r8.claim_h2(fake_ev())["holds"]
    assert not r8.claim_h2(fake_ev(pooled3=(0.03, 0.04, 0.02, 0.11)))["holds"]
    assert not r8.claim_h2(fake_ev(pooled3=(0.06, 0.06, 0.06, 0.06)))["holds"]
    assert not r8.claim_h2(fake_ev(pooled4=0.06))["holds"]


def test_h3_gate_needs_detection_everywhere_no_flag_and_few_null_false_savings():
    assert r8.claim_h3(fake_ev())["holds"]
    assert not r8.claim_h3(fake_ev(detected=(True, True, True, False)))["holds"]
    assert not r8.claim_h3(fake_ev(flagged=(False, False, True, False)))["holds"]
    assert not r8.claim_h3(fake_ev(null_false=0.051))["holds"]
    assert r8.claim_h3(fake_ev(null_false=0.05))["holds"]


def test_h4_gate_counts_sessions_and_null_coverage():
    assert r8.claim_h4(fake_ev(covered=(True, True, True, False)))["holds"]
    assert not r8.claim_h4(fake_ev(covered=(True, True, False, False)))["holds"]
    assert not r8.claim_h4(fake_ev(null_cov=0.84))["holds"]


def test_h5_gates_are_per_quantity_and_uncached_and_calls_are_only_reported():
    ok = r8.claim_h5(fake_ev())
    assert all(ok[k]["holds"] for k in ("out", "cr", "total", "bill")) and ok["uncached"]["holds"] is None
    bad = r8.claim_h5(fake_ev(other={"out": 0.2, "cr": 0.05, "total": 0.05, "bill": 0.13, "uncached": 0.5, "calls": 0.5}))
    assert not bad["out"]["holds"] and bad["cr"]["holds"] and not bad["bill"]["holds"]


def test_h6_and_h7():
    assert r8.claim_h6(fake_ev())["holds"] and not r8.claim_h6(fake_ev(p=(0.4, 0.2)))["holds"]
    assert r8.claim_h7(fake_ev(e_u=(0.14, 0.14, 0.14, 0.2)))["holds"]
    assert not r8.claim_h7(fake_ev(e_u=(0.14, 0.15, 0.14, 0.2)))["holds"]       # 0.15 > 0.1429: only two within
    assert r8.claim_h7(fake_ev(e_u=(0.14, 0.15, 0.14, 0.12)))["holds"]


def test_verdict_needs_every_core_gate_and_the_candidate_label_needs_h1():
    h = {k: {"holds": True} for k in ("h1", "h2", "h3", "h4", "h6")}
    assert r8.verdict(h).startswith("SUPPORTED AND USABLE")
    for bad in ("h2", "h3", "h4", "h6"):
        g = {k: dict(v) for k, v in h.items()}
        g[bad]["holds"] = False
        assert r8.verdict(g).startswith("CANDIDATE"), bad
    g = {k: dict(v) for k, v in h.items()}
    g["h1"]["holds"] = False
    assert r8.verdict(g) == "NOT SUPPORTED"


# ----- the pipeline -------------------------------------------------------------------------------------------------------

def test_pipeline_gates_the_held_out_arm_and_reports_the_development_arm_in_sample(tmp_path):
    one, seq = make_data(noise=0.03, seed=4)
    res = r8.run(None, write(tmp_path, one, seq), draws=300)
    assert res["constants"]["held_out_arm"] == "low" and res["claims"]["h1"]["e"]["n"] == 4
    assert res["heldout"]["arm"] == "low" and res["development_in_sample"]["arm"] == "default"
    assert set(res["claims"]) >= {"h1", "h2", "h3", "h4", "h5", "h6", "h7", "verdict", "descriptive"}
    assert "claims" in res["development_in_sample"]


def test_the_held_out_claims_do_not_depend_on_the_development_arm(tmp_path):
    one, seq = make_data(noise=0.03, seed=4)
    a = r8.run(None, write(tmp_path, one, seq), draws=200)["claims"]
    for r in one["per_run"]:
        if r["arm"] == "default":
            r["U"] *= 3
    for r in seq["per_task_run"]:
        if r["arm"] == "default":
            r["U"] *= 3
    (tmp_path / r8.ONE_FILE).write_text(json.dumps(one))
    (tmp_path / r8.SEQ_FILE).write_text(json.dumps(seq))
    assert r8.run(None, tmp_path, draws=200)["claims"] == a


def test_a_clean_synthetic_world_is_supported_and_a_world_without_sharing_is_not_detected(tmp_path):
    one, seq = make_data()
    assert r8.run(None, write(tmp_path, one, seq), draws=300)["claims"]["verdict"].startswith("SUPPORTED AND USABLE")
    one, seq = make_data(reuse=0.0, noise=0.0, seed=2)
    sub = tmp_path / "noshare"
    sub.mkdir()
    res = r8.run(None, write(sub, one, seq), draws=100)
    assert res["claims"]["h3"]["detected"] == 0 and res["claims"]["descriptive"]["saving_shown"] == [0.0] * 4
    assert not res["claims"]["verdict"].startswith("SUPPORTED")


def test_run_writes_json_without_nan(tmp_path):
    one, seq = make_data()
    out = tmp_path / "r.json"
    r8.run(out, write(tmp_path, one, seq), draws=50)
    json.loads(out.read_text())
    assert "NaN" not in out.read_text() and "Infinity" not in out.read_text()


# ----- the committed result (skipped until the scoring run exists) -----------------------------------------------------------

RESULT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "baseline-estimate-r8.json"


@pytest.mark.skipif(not RESULT.exists(), reason="round 8 not scored yet")
def test_committed_result_has_no_private_strings():
    text = RESULT.read_text()
    for needle in ("/home/", "/root/", "/tmp/", "@", "password", "api_key", "sk-ant", "Bearer "):
        assert needle not in text, needle


@pytest.mark.skipif(not RESULT.exists(), reason="round 8 not scored yet")
def test_rerun_reproduces_the_committed_claims():
    committed = json.loads(RESULT.read_text())
    again = r8.run(None)
    assert again["claims"] == committed["claims"]
    assert again["heldout"]["null"] == committed["heldout"]["null"]


def test_null_pseudo_sessions_put_the_runs_in_random_order():
    """One cheap task and five dear ones. With a random order the first run is a dear task five times in six, the other dear task's
    cost shows a cheap later task (ratio 0.82, detected) and the estimated saving is 15 points: a false saving in 5/6 of the draws.
    With a fixed order the cheap task is always first and nothing is detected."""
    by = {"t0": [{"U": 1000.0, "out": 1.0, "cr": 1.0, "calls": 4.0}] * 4}
    by.update({f"t{i}": [{"U": 9000.0, "out": 1.0, "cr": 1.0, "calls": 4.0}] * 4 for i in range(1, 6)})
    res = r8.null_cases(by, r8.truth(by), draws=3000, seed=4)
    assert res["false_saving_rate"] == pytest.approx(5 / 6, abs=0.04)
