"""Synthetic tests for round 15 (addendum P): batch-B partition, M0 with the 2.5% call-2 tolerance, the call-count estimators
(E8, E9, E9a), generic evaluation, session level, judging, development on batch A and the report."""
from __future__ import annotations

import copy
import json
import random
import re

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r14 as r14
from bench.optimizer_lab import baseline_estimate_r15 as m
from tests.test_baseline_estimate_r13 import TASK_IDS, make_calls, row

A_RUNS = "bench/optimizer_lab/results/baseline-estimate-r13-runs.json"


def base_k(i):
    return 3 + i % 3


def build15(kf=None, kg=None, fresh_dk=False, grouped_scale=1.0, grouped_out=300, seed=0):
    """24 tasks x 4 fresh runs (call count kf(i), optionally jittered) and the four batch-B sessions; the grouped call count of
    task i at position pos is kg(i, pos) (default: the fresh count)."""
    rng = random.Random(seed)
    kf = kf or base_k
    rows = []
    for i, t in enumerate(TASK_IDS):
        h = 600 + 10 * i
        for r in range(r13.FRESH_PER_TASK):
            k = max(3, kf(i) + (rng.choice([-1, 0, 0, 1]) if fresh_dk else 0))
            rows.append(row("fresh", t, f"default{r}", make_calls(k, [h] * (k - 1))))
    for label, tasks in m.partition_b(TASK_IDS).items():
        prev = None
        for pos, t in enumerate(tasks, 1):
            i = TASK_IDS.index(t)
            h = 600 + 10 * i
            k = max(2, kg(i, pos) if kg else kf(i))
            hh = [h] + [int(h * grouped_scale)] * (k - 2)
            calls = make_calls(k, hh, prev, out=grouped_out)
            rows.append(row("grouped", t, f"session-{label}", calls, prev, session=label, pos=pos))
            prev = rows[-1]["ctx_last"]
    return {"label": "synthetic", "rows": rows}


def later_fewer(i, pos):
    """Every task makes five calls alone and the first task of a session five, later tasks four."""
    return 5 if pos == 1 else 4


# --- frozen constants and the partition -------------------------------------------------------------------------
def test_constants_are_the_registered_ones():
    assert (m.K_HISTORY, m.LAMBDA_K, m.RHO_E8, m.PARTITION_SEED) == (4.5, 0.2, 0.775, 20261235)
    assert m.LABELS == ("b1", "b2", "b3", "b4")
    assert (m.CTX1_TOL, m.CW1_TOL, m.CTX2_TOL) == (0.01, 0.02, 0.025)
    assert m.ESTIMATORS == ("E0", "E2", "E3", "E8", "E9", "E9a") and m.JUDGED == ("E9", "E9a", "E8", "E2") and m.PRIMARY == "E9"
    assert m.A_HISTORY_FIRST_CALLS == (4, 5, 4, 5) and np.mean(m.A_HISTORY_FIRST_CALLS) == m.K_HISTORY
    # everything else is round 13's: limits, gate shares, tolerances of the other checks
    assert m.QUANTITIES == r13.QUANTITIES and m.COMPONENTS == r13.COMPONENTS and m.SESSION_QUANTITIES == r13.SESSION_QUANTITIES
    assert r13.LIMITS["cr"] == (0.10, 0.20) and (r13.SAVE_LIMIT, r13.FALSE_MAX, r13.COVER_MIN) == (0.15, 0.10, 0.80)
    assert r14.LAMBDA_K == m.LAMBDA_K and 0.775 in r14.RHO_GRID


def test_partition_b_is_the_registered_shuffle_and_differs_from_batch_a_everywhere():
    tasks = [f"t{i:02d}" for i in range(24)]
    order = sorted(tasks)
    random.Random(20261235).shuffle(order)
    parts = m.partition_b(list(reversed(tasks)))                       # input order is irrelevant
    assert parts == {"b1": order[0:6], "b2": order[6:12], "b3": order[12:18], "b4": order[18:24]}
    assert sorted(x for p in parts.values() for x in p) == tasks
    a = r13.partition(TASK_IDS)
    b = list(m.partition_b(TASK_IDS).values())
    # the property the seed was chosen for: no task keeps its batch-A position, and any B session shares at most 3 tasks with an A session
    pos_a = {t: (i, p) for i, s in enumerate(a) for p, t in enumerate(s)}
    pos_b = {t: p for s in b for p, t in enumerate(s)}
    assert all(pos_a[t][1] != pos_b[t] for t in TASK_IDS)
    assert max(len(set(x) & set(y)) for x in a for y in b) == 3


def test_k_hat_closed_forms():
    assert m.k_hat(4, 4, 4.5) == 4.5
    assert m.k_hat(6, 4, 4.5) == pytest.approx(4.5 * (1 + 0.2 * 0.5))
    assert m.k_hat(2, 4, 4.5) == pytest.approx(4.5 * (1 - 0.2 * 0.5))
    assert m.k_hat(2, 4, 4.5, lam=0.0) == 4.5
    assert m.k_hat(2, 4, 4.5, lam=1.0) == pytest.approx(4.5 * 0.5)
    ks = [3, 5, 4, 6, 2]                                                # a session's later tasks: the estimates average to the level
    assert np.mean([m.k_hat(k, np.mean(ks), 4.5) for k in ks]) == pytest.approx(4.5)
    with pytest.raises(ValueError):
        m.k_hat(3, 0.0, 4.5)
    with pytest.raises(ValueError):
        m.k_hat(3, -1.0, 4.5)


# --- M0 -------------------------------------------------------------------------------------------------------
def first_of(p, session):
    return next(r for r in p["rows"] if r["kind"] == "grouped" and r["pos"] == 1 and r["session"] == session)


def test_m0_passes_on_the_clean_payload_and_reports_the_deviations():
    z = m.m0_checks(build15()["rows"])
    assert z["all_ok"] and z["cache_miss_calls"] == 0
    dev = z["launch_deviation_max"]                      # call 2 carries the task's own first tool result: a small spread
    assert dev["ctx1"] == 0.0 and dev["cw1"] == 0.0 and 0.0 < dev["ctx2"] < 0.005
    assert dev["ctx2"] == max(abs(x) for x in z["launch_deviation_signed"]["ctx2"])
    assert set(z["launch_deviation_signed"]) == {"ctx1", "cw1", "ctx2"} and len(z["launch_deviation_signed"]["ctx2"]) == 4


def test_m0_call2_context_tolerance_is_2_5_percent_inclusive_while_the_others_keep_round_13s():
    p = build15()
    med = r13.fresh_medians([r for r in p["rows"] if r["kind"] == "fresh"])
    for key, tol in (("ctx1", 0.01), ("cw1", 0.02), ("ctx2", 0.025)):
        for factor, ok in ((1 + tol * 0.99, True), (1 + tol * 1.02, False), (1 - tol * 1.02, False), (1 - tol * 0.99, True)):
            q = copy.deepcopy(p)
            first_of(q, "b3")[key] = int(med[key] * factor)
            assert m.m0_checks(q["rows"])["launch_comparable"] is ok, (key, factor)
    # a call-2 context 2% off passes here and failed round 13's 1% check
    q = copy.deepcopy(p)
    first_of(q, "b2")["ctx2"] = int(med["ctx2"] * 1.02)
    assert m.m0_checks(q["rows"])["launch_comparable"] and not r13.m0_checks(q["rows"])["launch_comparable"]
    # each of the four sessions is checked, not only the first
    for s in m.LABELS:
        q = copy.deepcopy(p)
        first_of(q, s)["ctx2"] = int(med["ctx2"] * 1.04)
        assert not m.m0_checks(q["rows"])["launch_comparable"], s


@pytest.mark.parametrize("name,mut,key", [
    ("fresh run missing", lambda p: p["rows"].remove(next(r for r in p["rows"] if r["kind"] == "fresh")), "fresh_complete"),
    ("fresh model", lambda p: next(r for r in p["rows"] if r["kind"] == "fresh").update(models=["other"]), "fresh_complete"),
    ("grouped model", lambda p: next(r for r in p["rows"] if r["kind"] == "grouped").update(models=["other"]), "grouped_complete"),
    ("grouped one call", lambda p: next(r for r in p["rows"] if r["kind"] == "grouped").update(k=1), "grouped_complete"),
    ("grouped task unknown", lambda p: [r for r in p["rows"] if r["kind"] == "grouped"][0].update(task="not_a_task"), "grouped_complete"),
    ("grouped row missing", lambda p: p["rows"].remove([r for r in p["rows"] if r["kind"] == "grouped"][-1]), "grouped_complete"),
    ("cache identity", lambda p: next(r for r in p["rows"] if r["kind"] == "grouped").update(gap_max=r13.GAP_TOL + 1), "cache_identity"),
])
def test_m0_failures(name, mut, key):
    p = build15()
    mut(p)
    z = m.m0_checks(p["rows"])
    assert not z[key] and not z["all_ok"], name
    if key in ("fresh_complete", "grouped_complete"):
        assert z["launch_comparable"] is False and z["launch_deviation_max"] is None and z["launch_deviation_signed"] is None


def test_a_failed_check_stops_the_scoring_with_invalid_for_every_judged_estimator():
    p = build15()
    for r in p["rows"]:
        if r["kind"] == "grouped" and r["pos"] == 1:
            r["ctx1"] = int(r["ctx1"] * 1.05)
    res = m.score(p)
    assert res["verdicts"] == {e: "INVALID" for e in m.JUDGED} and not res["m0"]["launch_comparable"]
    assert "task_level" not in res and "judged" not in res


# --- estimators -------------------------------------------------------------------------------------------------
def recs_of(p, **kw):
    return m.predictions(p["rows"], **kw)


def test_predictions_first_task_is_observed_and_records_are_complete():
    recs = recs_of(build15(fresh_dk=True, kg=lambda i, pos: base_k(i) + (pos % 2), seed=3))
    assert len(recs) == 24 and sum(r["pos"] == 1 for r in recs) == 4 and {r["session"] for r in recs} == set(m.LABELS)
    for r in recs:
        assert set(r) >= {"obs", "truth", "group", "session", "pos"} | set(m.ESTIMATORS)
        assert r["E0"] == r["obs"]
        if r["pos"] == 1:
            assert all(r[e] == r["obs"] for e in m.ESTIMATORS)
        else:
            assert r["E9"]["unc"] == r["E2"]["unc"] == r["E8"]["unc"] == r["E9a"]["unc"]          # same uncached estimate
            assert r["E9"]["out"] == r["E2"]["out"] == r["obs"]["out"]
            assert r["E2"]["unc"] > r["obs"]["unc"] + 30000


def test_e2_and_e3_are_round_13s_on_the_new_sessions():
    p = build15(fresh_dk=True, kg=lambda i, pos: base_k(i) + (pos % 2), seed=5)
    mine = recs_of(p)
    theirs = r13.predictions(p["rows"])
    key = lambda r: (r["session"], r["pos"])
    for a, b in zip(sorted(mine, key=key), sorted(theirs, key=key)):
        assert a["group"] == b["group"] and a["truth"] == b["truth"]
        assert a["E2"] == b["E2"] and a["E3"] == b["E3"] and a["E0"] == b["E0"]


def test_e9_matches_the_registered_formula_on_hand_numbers():
    p = build15(fresh_dk=True, kg=lambda i, pos: base_k(i) + (pos % 3), seed=7)
    rows = p["rows"]
    sess = r13.session_rows(rows)
    recs = {(r["session"], r["pos"]): r for r in recs_of(p)}
    for s, rs in sess.items():
        launch = r13.launch_of(rs[0])
        later = [r["k"] for r in rs if r["pos"] >= 2]
        kbar = sum(later) / len(later)
        for r in rs[1:]:
            k_e9 = 4.5 * (1 + 0.2 * (r["k"] / kbar - 1))
            k_e8 = (0.2 * r["k"] + 0.8 * kbar) / 0.775
            k_a = rs[0]["k"] * (1 + 0.2 * (r["k"] / kbar - 1))
            comp = r13.row_components(r)
            for name, kh in (("E9", k_e9), ("E8", k_e8), ("E9a", k_a)):
                want = r13.assemble({"unc": comp["unc"] + launch["W1"] + launch["W2"],
                                     "cr": r14.fresh_cr(kh, launch["L1"], launch["W1"], launch["L2"], comp["unc"] / r["k"]),
                                     "out": comp["out"]})
                assert recs[(s, r["pos"])][name] == pytest.approx(want), (s, r["pos"], name)


def test_e9_level_is_the_frozen_history_not_the_sessions_own_first_task():
    b2_first = TASK_IDS.index(m.partition_b(TASK_IDS)["b2"][0])
    base = build15(kg=lambda i, pos: 4)
    other = build15(kg=lambda i, pos: 4 + (2 if (i == b2_first and pos == 1) else 0))
    assert first_of(other, "b2")["k"] == 6 and first_of(base, "b2")["k"] == 4
    assert first_of(other, "b2")["ctx2"] == first_of(base, "b2")["ctx2"]          # the launch is the same; only the call count differs
    a = {(r["session"], r["pos"]): r for r in recs_of(base)}
    b = {(r["session"], r["pos"]): r for r in recs_of(other)}
    for pos in range(2, 7):
        assert a[("b2", pos)]["E9"] == pytest.approx(b[("b2", pos)]["E9"])          # E9 ignores the session's own first task
        assert a[("b2", pos)]["E8"] == pytest.approx(b[("b2", pos)]["E8"])
        assert b[("b2", pos)]["E9a"]["cr"] > a[("b2", pos)]["E9a"]["cr"]            # E9a prices a fresh run at the first task's count
        for s in ("b1", "b3", "b4"):
            assert a[(s, pos)]["E9a"] == pytest.approx(b[(s, pos)]["E9a"])
    hi = {(r["session"], r["pos"]): r for r in recs_of(base, level=5.5)}
    assert hi[("b1", 2)]["E9"]["cr"] > a[("b1", 2)]["E9"]["cr"] and hi[("b1", 2)]["E8"] == a[("b1", 2)]["E8"]
    assert hi[("b1", 2)]["E9a"] == a[("b1", 2)]["E9a"]                              # the level argument moves E9 only
    # with lambda = 0 two later tasks of one session with different call counts get the same E9 call count
    uneven = {(r["session"], r["pos"]): r for r in recs_of(build15(kg=lambda i, pos: 3 + (pos % 3)), lam=0.0)}
    cr_by_k = {}
    for (s, pos), r in uneven.items():
        if pos >= 2:
            cr_by_k.setdefault(s, []).append(r["E9"]["cr"])
    for s, v in cr_by_k.items():
        assert max(v) / min(v) < 1.01                                               # one call count (growth terms differ by < 1%)


def test_the_exact_mechanism_the_history_call_count_recovers_the_fresh_arm_and_the_replay_does_not():
    p = build15(kf=lambda i: 5, kg=later_fewer)
    recs = [r for r in recs_of(p, level=5.0) if r["pos"] >= 2]
    for r in recs:
        assert r["E9"]["cr"] == pytest.approx(r["truth"]["cr"], rel=0.01)
        assert r["E9"]["total"] == pytest.approx(r["truth"]["total"], rel=0.01)
        assert r["E2"]["cr"] < 0.9 * r["truth"]["cr"]                   # one call short: about 20% of the cache reads
        assert r["E9"]["unc"] == pytest.approx(r["truth"]["unc"], rel=0.02)
    res = m.score(p)
    # with the frozen level 4.5 the cache reads are about half a call low (about 10%): the gate is judged on that
    assert res["task_level"]["cr"]["E2"]["median"] > 0.15
    assert res["task_level"]["cr"]["E9"]["median"] < res["task_level"]["cr"]["E2"]["median"]
    assert res["task_level"]["cr"]["E9"]["signed_median"] < 0


def test_e8_with_rho_one_and_the_session_mean_count_prices_the_grouped_calls_like_fresh_ones():
    p = build15()
    recs = {(r["session"], r["pos"]): r for r in recs_of(p, rho=1.0)}
    rs = r13.session_rows(p["rows"])["b1"]
    launch = r13.launch_of(rs[0])
    kbar = np.mean([r["k"] for r in rs[1:]])
    r = rs[2]
    want = r14.e8_components(r, launch, 0.2 * r["k"] + 0.8 * kbar)
    assert recs[("b1", 3)]["E8"]["cr"] == pytest.approx(want["cr"])


# --- evaluation and session level ------------------------------------------------------------------------------
def cases_of(p):
    return [r for r in recs_of(p) if r["pos"] >= 2]


def test_evaluate_summarizes_every_estimator_and_quantity():
    p = build15(fresh_dk=True, kg=lambda i, pos: base_k(i) + (pos % 2), seed=17)
    cases = cases_of(p)
    aa = r13.aa_errors(r13.fresh_groups(p["rows"]))
    ev = m.evaluate(cases, aa)
    assert set(ev) == set(m.QUANTITIES)
    for q in m.QUANTITIES:
        lim_med, lim_p90 = r13.effective_limits(q, aa[q])
        assert ev[q]["limit_median"] == pytest.approx(round(lim_med, 6)) and ev[q]["limit_p90"] == pytest.approx(round(lim_p90, 6))
        for e in m.ESTIMATORS:
            errs = [r[e][q] / r["truth"][q] - 1 for r in cases]
            assert ev[q][e]["median"] == pytest.approx(round(float(np.median(np.abs(errs))), 6))
            assert ev[q][e]["p90"] == pytest.approx(round(float(np.percentile(np.abs(errs), 90)), 6))
            assert ev[q][e]["max"] == pytest.approx(round(float(np.max(np.abs(errs))), 6))
            assert ev[q][e]["n"] == 20
            assert ev[q][e]["signed_median"] == pytest.approx(round(float(np.median(errs)), 6))
            assert ev[q][e]["share_at_or_below_truth"] == pytest.approx(round(float(np.mean([x <= 0 for x in errs])), 6))
            assert ev[q][e]["placebo_informative"] == (ev[q]["E0"]["median"] > ev[q]["limit_median"])
            assert ev[q][e]["gate_passes"] == (ev[q][e]["median"] <= ev[q]["limit_median"] and ev[q][e]["p90"] <= ev[q]["limit_p90"])
    sub = m.evaluate(cases, aa, estimators=("E0", "E9"))
    assert set(sub["total"]) - {"limit_median", "limit_p90", "aa_median", "aa_p90"} == {"E0", "E9"}


def test_session_level_sums_the_six_tasks_per_estimator_and_compares_with_b1():
    p = build15(fresh_dk=True, kg=lambda i, pos: base_k(i) + (pos % 2), seed=19)
    recs = recs_of(p)
    sess = m.session_level(recs, p["rows"])
    for q in m.QUANTITIES:
        assert sess[q]["n"] == 4 and set(sess[q]) >= set(m.ESTIMATORS) | {"B1"}
    for i, s in enumerate(m.LABELS):
        rs = [r for r in recs if r["session"] == s]
        for q in ("usd", "total", "cr"):
            truth = sum(r["truth"][q] for r in rs)
            for e in m.ESTIMATORS:
                assert sess[q][e]["signed"][i] == pytest.approx(round(sum(r[e][q] for r in rs) / truth - 1, 6))
            first = next(r for r in rs if r["pos"] == 1)
            assert sess[q]["B1"]["signed"][i] == pytest.approx(round(6 * first["obs"][q] / truth - 1, 6))
    for q in m.SESSION_QUANTITIES:
        assert {"limit_median", "limit_max", "aa_median", "aa_p95", "placebo_informative"} <= set(sess[q])
        for e in m.ESTIMATORS:
            if e == "E0":
                assert "verdict" not in sess[q][e]
                continue
            c = sess[q][e]
            assert c["gate_passes"] == (c["median"] <= sess[q]["limit_median"] and c["max"] <= sess[q]["limit_max"])
            assert c["verdict"] == ("NOT INFORMATIVE" if not sess[q]["placebo_informative"]
                                    else ("SUPPORTED" if c["gate_passes"] else "NOT SUPPORTED"))
    assert "limit_median" not in sess["cr"] and "verdict" not in sess["cr"]["E9"]


def test_session_verdict_rules_per_estimator():
    p = build15(fresh_dk=True, kg=lambda i, pos: base_k(i) + (pos % 2), seed=23)
    recs = recs_of(p)
    broken = copy.deepcopy(recs)
    for r in broken:
        r["E9"] = {k: v * 1.5 for k, v in r["E9"].items()}
    cell = m.session_level(broken, p["rows"])["usd"]
    assert cell["E9"]["verdict"] == "NOT SUPPORTED" and not cell["E9"]["gate_passes"]
    assert cell["E2"]["verdict"] == m.session_level(recs, p["rows"])["usd"]["E2"]["verdict"]       # other estimators untouched
    flat = copy.deepcopy(recs)
    for r in flat:
        r["E0"] = copy.deepcopy(r["truth"])
    cell = m.session_level(flat, p["rows"])["usd"]
    assert not cell["placebo_informative"] and cell["E9"]["verdict"] == "NOT INFORMATIVE"


# --- judging ------------------------------------------------------------------------------------------------------
def fake(est="E9", verdicts=None, medians=None, e3=0.5, e2=0.5, informative=True):
    verdicts = verdicts or {}
    medians = medians or {}
    ev = {}
    for q in m.QUANTITIES:
        v = verdicts.get(q, "SUPPORTED")
        ev[q] = {"limit_median": 0.1, "limit_p90": 0.2,
                 est: {"verdict": v, "gate_passes": v != "NOT SUPPORTED", "median": medians.get(q, 0.05),
                       "placebo_informative": informative},
                 "E3": {"median": e3}, "E2": {"median": e2}}
    return ev


def fake_recs(est="E9", n=20, saving_true=0.5, est_saving=0.5):
    out = []
    for _ in range(n):
        truth = 100.0
        obs = truth * (1 - saving_true)
        e = obs / (1 - est_saving)
        out.append({"obs": {"total": obs, "usd": obs}, "truth": {"total": truth, "usd": truth}, est: {"total": e, "usd": e}})
    return out


def session_ok(est="E9"):
    return {"usd": {est: {"verdict": "SUPPORTED"}}, "total": {est: {"gate_passes": True}}}


M0_OK = {"all_ok": True}


def test_judge_branches():
    recs = fake_recs()
    j = lambda ev, r=recs, s=None, m0=M0_OK: m.judge("E9", ev, r, s or session_ok(), m0)
    assert j(fake())["verdict"] == "SUPPORTED"
    assert j(fake(), m0={"all_ok": False})["verdict"] == "INVALID"
    assert j(fake(informative=False))["verdict"] == "NOT INFORMATIVE"
    c = j(fake(verdicts={"cr": "NOT SUPPORTED"}))
    assert c["verdict"] == "CANDIDATE" and not c["G1"] and c["G2"]
    assert j(fake(verdicts={"total": "NOT SUPPORTED"}))["verdict"] == "CANDIDATE"
    assert j(fake(verdicts={"cr": "NOT INFORMATIVE"}))["verdict"] == "SUPPORTED"        # gate_passes, not the placebo, decides on cr
    assert j(fake(verdicts={"unc": "NOT INFORMATIVE"}))["verdict"] == "NOT SUPPORTED"
    assert j(fake(verdicts={"usd": "NOT SUPPORTED"}))["verdict"] == "NOT SUPPORTED"
    # G3 on either session quantity
    assert j(fake(), s={"usd": {"E9": {"verdict": "NOT SUPPORTED"}}, "total": {"E9": {"gate_passes": True}}})["verdict"] == "CANDIDATE"
    assert j(fake(), s={"usd": {"E9": {"verdict": "SUPPORTED"}}, "total": {"E9": {"gate_passes": False}}})["verdict"] == "CANDIDATE"
    # G4 and G5
    bad = j(fake(), r=fake_recs(saving_true=0.0, est_saving=0.3))
    assert not bad["G4"]["total"]["ok"] and bad["verdict"] == "CANDIDATE"
    wide = j(fake(), r=fake_recs(est_saving=0.0))
    assert not wide["G5"]["usd"]["ok"] and wide["verdict"] == "CANDIDATE" and wide["near_zero"]["n"] == 0


def test_g2_compares_with_e3_on_four_quantities_and_with_e2_on_cr_and_total_only():
    recs = fake_recs()
    s = session_ok()
    for q in ("unc", "cr", "total", "usd"):                           # worse than E3 anywhere: G2 fails
        assert not m.judge("E9", fake(medians={q: 0.06}, e3=0.05), recs, s, M0_OK)["G2"], q
        assert m.judge("E9", fake(medians={q: 0.05}, e3=0.05), recs, s, M0_OK)["G2"], q          # equal passes
    for q in ("cr", "total"):                                         # worse than E2 on cr or total
        assert not m.judge("E9", fake(medians={q: 0.06}, e2=0.05), recs, s, M0_OK)["G2"], q
        assert m.judge("E9", fake(medians={q: 0.05}, e2=0.05), recs, s, M0_OK)["G2"], q
    for q in ("unc", "usd"):                                          # E2 is not a comparator there: the uncached estimate is shared
        assert m.judge("E9", fake(medians={q: 0.07}, e3=0.5, e2=0.05), recs, s, M0_OK)["G2"], q


def test_judge_uses_the_named_estimator():
    ev = fake("E9")
    for q in m.QUANTITIES:
        ev[q]["E9a"] = {"verdict": "NOT SUPPORTED", "gate_passes": False, "median": 0.3, "placebo_informative": True}
    recs = fake_recs("E9")
    for r in recs:
        r["E9a"] = r["E9"]
    ses = {"usd": {"E9": {"verdict": "SUPPORTED"}, "E9a": {"verdict": "NOT SUPPORTED"}},
           "total": {"E9": {"gate_passes": True}, "E9a": {"gate_passes": False}}}
    assert m.judge("E9", ev, recs, ses, M0_OK)["verdict"] == "SUPPORTED"
    assert m.judge("E9a", ev, recs, ses, M0_OK)["verdict"] == "NOT SUPPORTED"


# --- end to end -------------------------------------------------------------------------------------------------
def test_score_structure_and_determinism():
    p = build15(fresh_dk=True, kg=lambda i, pos: base_k(i) + (pos % 2), seed=29)
    res = m.score(p)
    assert res["m0"]["all_ok"] and res["n_cases"] == 20 and res["primary"] == "E9"
    assert set(res["judged"]) == set(m.JUDGED) == set(res["verdicts"])
    assert all(res["verdicts"][e] == res["judged"][e]["verdict"] for e in m.JUDGED)
    assert res == m.score(copy.deepcopy(p))
    d = res["descriptive"]
    assert d["calls_per_task"]["fresh"] == round(float(np.mean([r["k"] for r in p["rows"] if r["kind"] == "fresh"])), 3)
    assert d["first_task_calls"]["mean"] == round(float(np.mean([first_of(p, s)["k"] for s in m.LABELS])), 3)
    assert d["first_task_calls"]["K"] == 4.5 and set(d["first_task_calls"]["sessions"]) == set(m.LABELS)
    assert d["accepted"] == {"grouped": 24, "of": 24, "fresh": 96} and d["continues"] == 0 and d["misses"] == 0
    assert set(d["session_usd"]) == set(m.LABELS) and set(d["signed_by_position"]) == {"E2", "E9"}
    assert set(d["signed_by_position"]["E9"]["total"]) == {f"pos={i}" for i in range(2, 7)}
    assert set(d["signed_by_session"]["E9"]["usd"]) == {f"session={s}" for s in m.LABELS}
    assert d["call_ratio"]["pooled"]["n"] == 20 and "same_call_count" in d
    assert "development_batch_a" not in res
    first = [r for r in recs_of(p) if r["pos"] == 1]
    for q in m.QUANTITIES:
        assert d["drift_position1_E0_median"][q] == pytest.approx(
            round(float(np.median([abs(r["E0"][q] / r["truth"][q] - 1) for r in first])), 6))


def test_a_grouped_arm_that_writes_more_fails_the_dollar_core_for_every_estimator():
    res = m.score(build15(grouped_scale=6.0))
    assert res["task_level"]["unc"]["E9"]["median"] > res["task_level"]["unc"]["limit_median"]
    assert res["verdicts"]["E9"] == "NOT SUPPORTED" and res["verdicts"]["E2"] == "NOT SUPPORTED"


def test_signed_by_groups_by_the_key():
    recs = [{"pos": 2, "session": "b1", "E9": {"total": 90.0}, "truth": {"total": 100.0}},
            {"pos": 2, "session": "b2", "E9": {"total": 130.0}, "truth": {"total": 100.0}},
            {"pos": 3, "session": "b1", "E9": {"total": 105.0}, "truth": {"total": 100.0}}]
    out = m.signed_by(recs, "pos", "E9", "total")
    assert out["pos=2"] == {"n": 2, "signed_median": 0.1, "median_abs": 0.2} and out["pos=3"]["n"] == 1
    assert m.signed_by(recs, "session", "E9", "total")["session=b1"]["signed_median"] == pytest.approx(-0.025)


def test_the_result_holds_no_paths_ids_or_text():
    p = build15(fresh_dk=True, kg=lambda i, pos: base_k(i) + (pos % 2), seed=31)
    a = json.load(open(A_RUNS))["rows"]
    res = json.dumps(m.score(p, a_rows=a))
    assert not re.search(r"/tmp|/root|/home|session_[A-Za-z0-9]{6,}|agent-|\.jsonl|[0-9a-f]{8}-[0-9a-f]{4}-", res)
    assert not re.search(r"/tmp|/root|/home|session_|agent-|\.jsonl", json.dumps(p["rows"]))


# --- development on batch A -----------------------------------------------------------------------------------------
def test_dev_on_a_uses_the_other_sessions_first_tasks_as_the_level():
    p = build15(fresh_dk=True, kg=lambda i, pos: base_k(i) + (pos % 2), seed=37)
    # relabel the synthetic sessions so the function sees four sessions; it only needs positions and counts
    d = m.dev_on_a(p["rows"])
    sess = r13.session_rows(p["rows"])
    for s, rs in sess.items():
        others = [sess[u][0]["k"] for u in sess if u != s]
        assert d["history_level"][s] == pytest.approx(round(float(np.mean(others)), 4))
    truth = {t: r13.mean_quantities(v) for t, v in r13.fresh_groups(p["rows"]).items()}
    errs = []
    for s, rs in sess.items():
        kbar = np.mean([r["k"] for r in rs if r["pos"] >= 2])
        lvl = d["history_level"][s]
        for r in rs[1:]:
            kh = lvl * (1 + 0.2 * (r["k"] / kbar - 1))
            e = r13.assemble(r14.e8_components(r, r13.launch_of(rs[0]), kh))
            errs.append(e["total"] / truth[r["task"]]["total"] - 1)
    assert d["task_level"]["total"]["median"] == pytest.approx(float(np.median(np.abs(errs))), rel=1e-3)
    assert d["task_level"]["total"]["n"] == 20 and len(d["session_level"]["usd"]["signed"]) == 4
    assert set(d["task_level"]) == set(r14.QUANTS)


def test_dev_on_a_reproduces_the_numbers_of_the_scratch_development_run():
    rows = json.load(open(A_RUNS))["rows"]
    d = m.dev_on_a(rows)
    assert d["history_level"] == {"s1c": 4.6667, "s2": 4.3333, "s3": 4.6667, "s4": 4.3333}
    t, s = d["task_level"], d["session_level"]
    assert (round(t["unc"]["median"], 3), round(t["unc"]["p90"], 3)) == (0.013, 0.037)
    assert (round(t["cr"]["median"], 3), round(t["cr"]["p90"], 3)) == (0.100, 0.201)
    assert (round(t["total"]["median"], 3), round(t["total"]["p90"], 3)) == (0.077, 0.181)
    assert (round(t["usd"]["median"], 3), round(t["usd"]["p90"], 3)) == (0.030, 0.073)
    assert s["total"]["signed"] == pytest.approx([0.038, 0.021, 0.013, -0.010], abs=0.0006)
    assert s["usd"]["signed"] == pytest.approx([0.020, 0.022, 0.002, -0.111], abs=0.0006)
    assert m.dev_on_a(rows, lam=0.0)["task_level"]["total"]["median"] == pytest.approx(0.088, abs=0.0006)


def test_score_attaches_the_batch_a_development_only_when_given():
    p = build15(fresh_dk=True, kg=lambda i, pos: base_k(i) + (pos % 2), seed=41)
    a = json.load(open(A_RUNS))["rows"]
    res = m.score(p, a_rows=a)
    assert res["development_batch_a"]["E9_leave_one_session_out"] == m.dev_on_a(a)
    assert "not scored" in res["development_batch_a"]["status"]


# --- boundaries, added after the injected-fault check ------------------------------------------------------------
def session_recs(e0_factor, factors):
    """Four sessions of six records with every quantity equal to 4 (truth 4); E0 = e0_factor x truth, session i's E9 =
    factors[i] x truth (binary fractions, so equalities are exact)."""
    recs = []
    for s, f in zip(m.LABELS, factors):
        for pos in range(1, 7):
            recs.append({"group": f"{s}{pos}", "session": s, "pos": pos, "obs": {q: 4.0 * e0_factor for q in m.QUANTITIES},
                         "truth": {q: 4.0 for q in m.QUANTITIES}, "E0": {q: 4.0 * e0_factor for q in m.QUANTITIES},
                         "E9": {q: 4.0 * f for q in m.QUANTITIES}})
    return recs


def test_session_gate_boundaries_per_estimator(monkeypatch):
    fixed = {q: {"aa_median": 0.0, "aa_p95": 0.0, "limit_median": 0.25, "limit_max": 0.5} for q in m.SESSION_QUANTITIES}
    monkeypatch.setattr(r13, "session_aa", lambda rows: fixed)
    est = ("E0", "E9")
    lv = lambda e0, fs: m.session_level(session_recs(e0, fs), [], estimators=est)["usd"]
    cell = lv(1.25, [1, 1, 1, 1])                                   # a 25% placebo miss at a 25% limit is not informative
    assert cell["E0"]["median"] == 0.25 and not cell["placebo_informative"] and cell["E9"]["verdict"] == "NOT INFORMATIVE"
    cell = lv(1.5, [1, 1, 1, 1])
    assert cell["placebo_informative"] and cell["E9"]["verdict"] == "SUPPORTED"
    assert lv(2.0, [1.25] * 4)["E9"]["gate_passes"]                  # the median limit is inclusive
    cell = lv(2.0, [1.5] * 4)
    assert cell["E9"]["max"] == 0.5 and not cell["E9"]["gate_passes"]   # median 0.5 > 0.25 although max 0.5 <= 0.5
    cell = lv(2.0, [1, 1, 1, 1.5])
    assert cell["E9"]["median"] == 0.0 and cell["E9"]["max"] == 0.5 and cell["E9"]["gate_passes"]     # max limit inclusive
    cell = lv(2.0, [1, 1, 1, 1.75])
    assert cell["E9"]["median"] == 0.0 and cell["E9"]["max"] == 0.75 and not cell["E9"]["gate_passes"]  # max alone fails it


def test_judge_g2_failure_alone_is_not_supported_and_invalid_beats_not_informative():
    recs = fake_recs()
    j = m.judge("E9", fake(medians={"cr": 0.06}, e3=0.05), recs, session_ok(), M0_OK)
    assert not j["G2"] and j["G1"] and j["verdict"] == "NOT SUPPORTED"          # not a candidate: the core needs G2
    j = m.judge("E9", fake(medians={"total": 0.06}, e2=0.05), recs, session_ok(), M0_OK)
    assert not j["G2"] and j["verdict"] == "NOT SUPPORTED"
    j = m.judge("E9", fake(informative=False), recs, session_ok(), {"all_ok": False})
    assert j["verdict"] == "INVALID" and not j["G0"]
    assert m.judge("E9", fake(informative=False), recs, session_ok(), M0_OK)["verdict"] == "NOT INFORMATIVE"


def test_judge_g4_alone_and_g5_alone_downgrade_supported_and_the_interval_is_the_p90_limit():
    recs = fake_recs(saving_true=0.0, est_saving=0.0)               # estimates inside +-20% of the truth, printing a 15%+ saving
    for r in recs:
        r["E9"] = {"total": 118.0, "usd": 118.0}                    # obs 100: printed saving 1 - 100/118 = 15.3%
    j = m.judge("E9", fake(), recs, session_ok(), M0_OK)
    assert j["G5"]["total"]["ok"] and j["G5"]["usd"]["ok"] and not j["G4"]["total"]["ok"] and j["verdict"] == "CANDIDATE"
    # coverage uses the p90 limit (0.2), not the median limit (0.1): an estimate 15% off is covered
    off = fake_recs(saving_true=0.0, est_saving=0.0)
    for r in off:
        r["E9"] = {"total": 115.0, "usd": 115.0}                    # truth 100 lies within 115 x (1 +- 0.2) but not within 115 x (1 +- 0.1)
    j = m.judge("E9", fake(), off, session_ok(), M0_OK)
    assert j["G5"]["total"]["ok"] and j["G5"]["total"]["half_width"] == 0.2 and j["G4"]["usd"]["ok"] and j["verdict"] == "SUPPORTED"
    # the estimate's own coverage is what G5 judges, per quantity
    wide = fake_recs(saving_true=0.0, est_saving=0.0)
    for r in wide:
        r["E9"] = {"total": 100.0, "usd": 150.0}
    j = m.judge("E9", fake(), wide, session_ok(), M0_OK)
    assert j["G5"]["total"]["ok"] and not j["G5"]["usd"]["ok"] and j["verdict"] == "CANDIDATE"


def test_score_takes_its_limits_from_the_fresh_arms_own_noise_and_sums_whole_sessions():
    p = build15(fresh_dk=True, kg=lambda i, pos: base_k(i) + (pos % 2), seed=43)
    res = m.score(p)
    aa = r13.aa_errors(r13.fresh_groups(p["rows"]))
    for q in m.QUANTITIES:
        assert res["task_level"][q]["aa_median"] == pytest.approx(round(float(np.median(aa[q])), 6)) and res["task_level"][q]["aa_median"] > 0
    for s in m.LABELS:
        rs = [r for r in p["rows"] if r["kind"] == "grouped" and r["session"] == s]
        assert len(rs) == 6
        assert res["descriptive"]["session_usd"][s] == pytest.approx(round(sum(r13.assemble(r13.row_components(r))["usd"] for r in rs), 4))
