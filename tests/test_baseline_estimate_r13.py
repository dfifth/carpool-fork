"""Synthetic tests for round 13 (addendum N): extraction, the launch/replay identity, estimators, hold-out, gates, verdicts."""
from __future__ import annotations

import copy
import json
import random
import re

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as m

TASK_IDS = [f"task{i:02d}_r3" for i in range(m.N_TASKS)]
W1, W2, P = 24286, 14500, 48021


# --- a synthetic mechanism: the fresh run and the grouped task share the task's own growth ------------------------
def make_calls(k, h, prev_ctx=None, prompt=0, out=300, model=m.MODEL):
    """Calls of one task. h: cache writes of calls 2..k that belong to the task (len k-1). prev_ctx None: the first task
    of a session or a fresh run (call 1 writes the launch W1, call 2 also writes the attachments W2)."""
    calls, ctx_prev = [], None
    for i in range(1, k + 1):
        if i == 1:
            cr, cw = (P, W1) if prev_ctx is None else (prev_ctx - 2, prompt)
        else:
            cr = ctx_prev - 2
            cw = h[i - 2] + (W2 if (i == 2 and prev_ctx is None) else 0)
        calls.append({"in": 2, "cw": cw, "cr": cr, "out": out, "model": model})
        ctx_prev = 2 + cw + cr
    return calls


def row(kind, task, label, calls, prev=None, session=None, pos=None, accepted=True, continues=0):
    return {"kind": kind, "task": task, "label": label, "session": session, "pos": pos, "accepted": accepted,
            "continues": continues} | m.task_row(calls, prev)


def profile(i):
    k = 3 + i % 3
    return k, [600 + 10 * i] * (k - 1)


def build(fresh_dk=None, grouped_dk=None, grouped_scale=1.0, grouped_prompt=0, grouped_out=300, seed=0):
    """24 tasks x 4 fresh runs and 4 sessions of 6 tasks (the registered partition). dk: per (task, run) call-count offsets."""
    rng = random.Random(seed)
    rows = []
    for i, t in enumerate(TASK_IDS):
        k0, h = profile(i)
        for r in range(m.FRESH_PER_TASK):
            dk = (fresh_dk or {}).get((t, r), 0) if isinstance(fresh_dk, dict) else (rng.choice([-1, 0, 0, 1]) if fresh_dk else 0)
            k = max(3, k0 + dk)
            rows.append(row("fresh", t, f"default{r}", make_calls(k, [h[0]] * (k - 1))))
    for si, tasks in enumerate(m.partition(TASK_IDS)):
        prev = None
        for pos, t in enumerate(tasks, 1):
            k0, h = profile(TASK_IDS.index(t))
            dk = 0
            if grouped_dk:
                dk = (grouped_dk.get(t, 0) if isinstance(grouped_dk, dict) else rng.choice([-1, 0, 0, 1]))
            k = max(3, k0 + dk)
            hh = [h[0]] + [int(h[0] * grouped_scale)] * (k - 2)        # call 2 (the launch's first tool result) unchanged
            calls = make_calls(k, hh, prev, prompt=grouped_prompt, out=grouped_out)
            rows.append(row("grouped", t, f"session-s{si + 1}", calls, prev, session=f"s{si + 1}", pos=pos))
            prev = rows[-1]["ctx_last"]
    return {"label": "synthetic", "rows": rows}


def grouped(payload, session=None, pos=None):
    return [r for r in payload["rows"] if r["kind"] == "grouped" and (session is None or r["session"] == session)
            and (pos is None or r["pos"] == pos)]


# --- quantities -------------------------------------------------------------------------------------------------
def test_usd_and_assemble():
    assert m.usd_of(1000, 0, 0) == pytest.approx(4e-6 * 1250)
    assert m.usd_of(0, 1000, 0) == pytest.approx(4e-6 * 50)
    assert m.usd_of(0, 0, 1000) == pytest.approx(4e-6 * 5000)
    a = m.assemble({"unc": 10, "cr": 200, "out": 3})
    assert a["total"] == 213 and a["unc"] == 10 and a["cr"] == 200 and a["out"] == 3
    assert a["usd"] == pytest.approx(4e-6 * (12.5 + 10 + 15))


def test_constants_are_the_registered_ones():
    assert m.MODEL == "claude-sonnet-5-5"
    assert m.LIMITS == {"unc": (0.10, 0.20), "out": (0.15, 0.30), "cr": (0.10, 0.20), "total": (0.10, 0.20),
                        "usd": (0.12, 0.25)}
    assert (m.FRESH_PER_TASK, m.N_TASKS, m.N_SESSIONS, m.N_POS) == (4, 24, 4, 6)
    assert m.LAMBDA == {"cr": 0.25, "out": 0.4}
    assert (m.SAVE_LIMIT, m.FALSE_MAX, m.MIN_DENOM, m.COVER_MIN, m.NEAR_ZERO) == (0.15, 0.10, 5, 0.80, 0.05)
    assert (m.MISS_TOKENS, m.GAP_TOL) == (5000, 1000)
    assert (m.CTX1_TOL, m.CW1_TOL, m.CTX2_TOL) == (0.01, 0.02, 0.01)
    assert (m.PARTITION_SEED, m.AA_SEED, m.AA_DRAWS) == (20261211, 13, 4000)
    assert m.ESTIMATORS == ("E0", "E1", "E2", "E3", "E5")


# --- extraction ------------------------------------------------------------------------------------------------
def test_call_dict_reads_usage_and_defaults_missing_to_zero():
    d = m.call_dict({"usage": {"input_tokens": 2, "cache_read_input_tokens": 7}, "model": "x"})
    assert d == {"in": 2, "cw": 0, "cr": 7, "out": 0, "model": "x"}


def test_split_calls_assigns_calls_to_the_last_prompt_before_them():
    def call(tag, after=()):
        return {"usage": {"input_tokens": 1, "cache_creation_input_tokens": tag, "cache_read_input_tokens": 0,
                          "output_tokens": 0}, "model": "x", "after": [{"type": "text", "text": t} for t in after]}
    calls = [call(1, ["tool result for /w/a-1"]), call(2, ["next: /w/b-2 please"]), call(3), call(4, ["go /w/c-3"]),
             call(5)]
    parts = m.split_calls(calls, [("a", "/w/a-1"), ("b", "/w/b-2"), ("c", "/w/c-3")])
    assert [[c["cw"] for c in parts[t]] for t in ("a", "b", "c")] == [[1, 2], [3, 4], [5]]
    # a block without text and an unrelated mention change nothing
    calls = [call(1, []), call(2)]
    calls[0]["after"] = [{"type": "tool_result"}]
    assert [len(v) for v in m.split_calls(calls, [("a", "/w/a-1"), ("b", "/w/b-2")]).values()] == [2, 0]


def test_task_row_counters_contexts_and_gaps():
    calls = [{"in": 2, "cw": 100, "cr": 1000, "out": 5, "model": "x"},
             {"in": 2, "cw": 40, "cr": 1100, "out": 6, "model": "x"},
             {"in": 2, "cw": 7, "cr": 1140, "out": 7, "model": "y"}]
    r = m.task_row(calls)
    assert (r["k"], r["inp"], r["cw"], r["cr"], r["out"]) == (3, 6, 147, 3240, 18)
    assert (r["ctx1"], r["cw1"], r["ctx2"], r["cw2"], r["ctx_last"]) == (1102, 102, 1142, 42, 1149)
    assert r["models"] == ["x", "y"] and r["misses"] == 0 and r["gap_max"] == 2   # |1102 - 1100|, |1142 - 1140|
    # with the previous context given, the first call is checked too; a miss is not a gap
    r = m.task_row(calls, prev_ctx=1010)
    assert r["gap_max"] == 10 and r["misses"] == 0
    r = m.task_row(calls, prev_ctx=1000 + m.MISS_TOKENS + 1)      # more than 5,000 below: a miss
    assert r["misses"] == 1 and r["gap_max"] == 2
    r = m.task_row(calls, prev_ctx=1000 + m.MISS_TOKENS)          # exactly 5,000 is not "more than"
    assert r["misses"] == 0 and r["gap_max"] == m.MISS_TOKENS
    r = m.task_row(calls, prev_ctx=1000 + m.MISS_TOKENS - 1)
    assert r["misses"] == 0 and r["gap_max"] == m.MISS_TOKENS - 1
    one = m.task_row(calls[:1])
    assert one["ctx2"] is None and one["cw2"] is None and one["gap_max"] == 0


def test_partition_is_the_registered_shuffle():
    tasks = [f"t{i:02d}" for i in range(24)]
    order = sorted(tasks)
    random.Random(20261211).shuffle(order)
    parts = m.partition(list(reversed(tasks)))            # input order is irrelevant
    assert parts == [order[0:6], order[6:12], order[12:18], order[18:24]]
    assert m.partition(tasks, seed=1) != parts and m.partition(tasks) == parts
    assert sorted(x for p in parts for x in p) == tasks


# --- the structure: E2 reproduces the fresh run from the grouped one ---------------------------------------------
def launch_for(first_calls):
    return m.launch_of(m.task_row(first_calls))


def test_launch_of_reads_the_first_two_calls():
    first = row("grouped", "t", "l", make_calls(4, [800] * 3), session="s1", pos=1)
    lau = m.launch_of(first)
    assert lau == {"W1": W1 + 2.0, "W2": 2.0 + W2 + 800, "L1": P + W1 + 2.0, "L2": P + W1 + 2.0 + W2 + 800}


def test_e2_reproduces_a_fresh_run_of_the_same_task_from_a_later_grouped_task():
    h = [1000, 900, 800, 700]
    first = row("grouped", "a", "l", make_calls(5, [0] * 4), session="s1", pos=1)   # a task with no growth: clean launch
    lau = m.launch_of(first)
    prev = first["ctx_last"]
    for _ in range(3):                                    # tasks 2..4 of the same task type
        fresh = row("fresh", "b", "default0", make_calls(5, h))
        late = row("grouped", "b", "l", make_calls(5, h, prev), prev, session="s1", pos=2)
        c = m.e2_components(late, prev, lau)
        f = m.row_components(fresh)
        assert c["unc"] == pytest.approx(f["unc"], abs=8)
        assert c["cr"] == pytest.approx(f["cr"], abs=40)
        assert c["out"] == f["out"]
        e1 = m.e1_components(late, prev, lau)
        assert e1["unc"] == m.row_components(late)["unc"] and e1["out"] == f["out"]
        assert abs(e1["cr"] - f["cr"]) > max(0.03 * f["cr"], 20 * abs(c["cr"] - f["cr"]))   # the round-12 replay misses the launch terms
        prev = late["ctx_last"]


def test_e2_closed_forms_on_hand_numbers():
    lau = {"W1": 100.0, "W2": 50.0, "L1": 400.0, "L2": 600.0}
    r = {"k": 4, "inp": 8, "cw": 30, "cr": 10000, "out": 20}
    c = m.e2_components(r, 900.0, lau)
    assert c == {"unc": 38 + 150.0, "cr": 10000 - 4 * 300 - 100 - 100.0, "out": 20.0}
    c = m.e1_components(r, 900.0, lau)
    assert c == {"unc": 38.0, "cr": 10000 - 4 * 500.0, "out": 20.0}
    # an inherited context at or below the launch removes nothing from the replay part
    assert m.e2_components(r, 600.0, lau)["cr"] == 10000 - 100 - 100.0
    assert m.e2_components(r, 100.0, lau)["cr"] == 10000 - 100 - 100.0
    assert m.e1_components(r, 400.0, lau)["cr"] == 10000.0 and m.e1_components(r, 0.0, lau)["cr"] == 10000.0
    # floored at zero
    small = {"k": 4, "inp": 8, "cw": 30, "cr": 100, "out": 20}
    assert m.e2_components(small, 9000.0, lau)["cr"] == 0.0 and m.e1_components(small, 9000.0, lau)["cr"] == 0.0


# --- predictions ---------------------------------------------------------------------------------------------------
def test_predictions_first_task_is_observed_and_records_are_complete():
    recs = m.predictions(build(fresh_dk=True, grouped_dk=True, seed=3)["rows"])
    assert len(recs) == 24 and sum(r["pos"] == 1 for r in recs) == 4
    for r in recs:
        if r["pos"] == 1:
            assert r["E1"] == r["E2"] == r["E3"] == r["E0"]
        else:
            assert r["E2"]["unc"] > r["E0"]["unc"] + 30000
        assert set(r) >= {"obs", "truth", "E0", "E1", "E2", "E3", "E5", "group", "session", "pos"}
        assert r["E0"] == r["obs"]


def test_truth_is_the_mean_of_the_four_fresh_runs():
    payload = build(fresh_dk=True, seed=5)
    recs = m.predictions(payload["rows"])
    for r in recs[:6]:
        runs = [m.assemble(m.row_components(x)) for x in payload["rows"] if x["kind"] == "fresh" and x["task"] == r["group"]]
        assert len(runs) == 4
        for q in m.QUANTITIES:
            assert r["truth"][q] == pytest.approx(sum(x[q] for x in runs) / 4)


def test_e3_ratio_is_calibrated_on_other_sessions_at_positions_two_to_six():
    payload = build(fresh_dk=True, grouped_dk=True, seed=7)
    rows = payload["rows"]
    recs = m.predictions(rows)
    fresh = {}
    for x in rows:
        if x["kind"] == "fresh":
            fresh.setdefault(x["task"], []).append(m.row_components(x))
    truth = {t: {c: sum(v[c] for v in runs) / 4 for c in m.COMPONENTS} for t, runs in fresh.items()}
    for rec in recs:
        if rec["pos"] == 1:
            continue
        others = [x for x in rows if x["kind"] == "grouped" and x["session"] != rec["session"] and x["pos"] >= 2]
        assert len(others) == 15
        obs = [m.row_components(x) for x in others]
        for c in m.COMPONENTS:
            kappa = sum(truth[x["task"]][c] for x in others) / sum(o[c] for o in obs)
            mine = next(x for x in rows if x["kind"] == "grouped" and x["task"] == rec["group"])
            assert m.assemble({cc: (kappa * m.row_components(mine)[cc] if cc == c else 0) for cc in m.COMPONENTS})[
                {"unc": "unc", "cr": "cr", "out": "out"}[c]] == pytest.approx(rec["E3"][c])


def test_e3_never_calibrates_on_its_own_session():
    payload = build(fresh_dk=True, grouped_dk=True, seed=11)
    base = m.predictions(payload["rows"])
    changed = copy.deepcopy(payload)
    for x in changed["rows"]:                       # make one session's tasks wildly different in observed cache reads
        if x["kind"] == "grouped" and x["session"] == "s2":
            x["cr"] *= 3
    after = m.predictions(changed["rows"])
    for a, b in zip(base, after):
        if a["session"] == "s2":
            assert a["E3"]["cr"] != b["E3"]["cr"] or a["pos"] == 1      # its own observed cr changed
        else:
            pass
    s2_kappa_shift = [b["E3"]["cr"] / a["E3"]["cr"] for a, b in zip(base, after) if a["session"] != "s2" and a["pos"] > 1]
    assert all(x < 1 for x in s2_kappa_shift)        # the other sessions' calibration used s2's inflated cr


def test_e5_shrinks_cr_and_out_toward_the_session_mean_and_keeps_the_session_sum():
    payload = build(fresh_dk=True, grouped_dk=True, seed=13)
    recs = m.predictions(payload["rows"])
    for s in ("s1", "s2", "s3", "s4"):
        rs = [r for r in recs if r["session"] == s]
        for c, lam in m.LAMBDA.items():
            mean = sum(r["E2"][c] for r in rs) / 6
            for r in rs:
                assert r["E5"][c] == pytest.approx(lam * r["E2"][c] + (1 - lam) * mean)
        assert sum(r["E5"]["unc"] for r in rs) == pytest.approx(sum(r["E2"]["unc"] for r in rs))
        assert all(r["E5"]["unc"] == r["E2"]["unc"] for r in rs)
        for q in m.QUANTITIES:
            assert sum(r["E5"][q] for r in rs) == pytest.approx(sum(r["E2"][q] for r in rs))


# --- noise and limits -----------------------------------------------------------------------------------------------
def test_aa_errors_leave_one_out():
    groups = {"a": [{q: v for q in m.QUANTITIES} for v in (10.0, 20.0, 30.0, 40.0)]}
    out = m.aa_errors(groups)["total"]
    expect = [abs(10 / 30 - 1), abs(20 / (80 / 3) - 1), abs(30 / (70 / 3) - 1), abs(40 / 20 - 1)]
    assert out == pytest.approx(expect)


def test_effective_limits_take_the_larger_of_floor_and_noise():
    assert m.effective_limits("usd", [0.01] * 10) == (0.12, 0.25)
    med, p90 = m.effective_limits("usd", [0.30] * 10)
    assert (med, p90) == pytest.approx((0.30, 0.30))
    med, p90 = m.effective_limits("cr", list(np.linspace(0, 0.5, 11)))
    assert med == pytest.approx(0.25) and p90 == pytest.approx(np.percentile(np.linspace(0, 0.5, 11), 90))


def test_session_aa_matches_an_independent_draw_loop():
    rows = build(fresh_dk=True, seed=2)["rows"]
    got = m.session_aa(rows)
    fresh = m.fresh_groups(rows)
    tasks = sorted(fresh)
    rng = random.Random(13)
    errs = {q: [] for q in m.SESSION_QUANTITIES}
    for _ in range(4000):
        chosen = rng.sample(tasks, 6)
        picks = [(t, rng.randrange(4)) for t in chosen]
        for q in m.SESSION_QUANTITIES:
            num = sum(fresh[t][i][q] for t, i in picks)
            den = sum(np.mean([fresh[t][j][q] for j in range(4) if j != i]) for t, i in picks)
            errs[q].append(abs(num / den - 1))
    for q in m.SESSION_QUANTITIES:
        a = np.array(errs[q])
        assert got[q]["aa_median"] == pytest.approx(round(float(np.median(a)), 6))
        assert got[q]["aa_p95"] == pytest.approx(round(float(np.percentile(a, 95)), 6))
        assert got[q]["limit_median"] == pytest.approx(max(m.LIMITS[q][0], np.median(a)), abs=1e-6)
        assert got[q]["limit_max"] == pytest.approx(max(m.LIMITS[q][1], np.percentile(a, 95)), abs=1e-6)
    again = m.session_aa(rows)
    assert again == got


# --- evaluation ----------------------------------------------------------------------------------------------------
def cases_of(payload):
    return [r for r in m.predictions(payload["rows"]) if r["pos"] >= 2]


def test_evaluate_summarizes_every_estimator_and_quantity():
    payload = build(fresh_dk=True, grouped_dk=True, seed=17)
    cases = cases_of(payload)
    ev = m.evaluate(cases, m.aa_errors(m.fresh_groups(payload["rows"])))
    assert set(ev) == set(m.QUANTITIES)
    for q in m.QUANTITIES:
        for e in m.ESTIMATORS:
            errs = [abs(r[e][q] / r["truth"][q] - 1) for r in cases]
            assert ev[q][e]["median"] == pytest.approx(round(float(np.median(errs)), 6))
            assert ev[q][e]["max"] == pytest.approx(round(max(errs), 6))
            assert ev[q][e]["n"] == 20
        assert ev[q]["limit_median"] >= m.LIMITS[q][0] and ev[q]["limit_p90"] >= m.LIMITS[q][1]
        aa_q = m.aa_errors(m.fresh_groups(payload["rows"]))[q]
        assert ev[q]["aa_median"] == pytest.approx(round(float(np.median(aa_q)), 6))
        assert ev[q]["aa_p90"] == pytest.approx(round(float(np.percentile(aa_q, 90)), 6))
        for e in m.ESTIMATORS:
            signed = [r[e][q] / r["truth"][q] - 1 for r in cases]
            assert ev[q][e]["share_at_or_below_truth"] == pytest.approx(round(float(np.mean([x <= 0 for x in signed])), 6))
            assert ev[q][e]["signed_median"] == pytest.approx(round(float(np.median(signed)), 6))
            assert ev[q][e]["placebo_informative"] == (ev[q]["E0"]["median"] > ev[q]["limit_median"])
    assert ev["unc"]["E0"]["placebo_informative"] and ev["unc"]["E2"]["verdict"] == "SUPPORTED"


def test_saving_false_saving_coverage_and_near_zero_boundaries(monkeypatch):
    def rec(obs, truth, est):
        return {"obs": {"total": obs, "usd": obs}, "truth": {"total": truth, "usd": truth},
                "E2": {"total": est, "usd": est}}
    assert m.saving(80, 100) == pytest.approx(0.2)
    recs = [rec(100, 100, 100)] * 5
    assert m.false_saving(recs, "total", "E2")["n_false"] == 0
    recs[0] = rec(100, 100, 125)                          # prints a saving of 20%
    assert m.false_saving(recs, "total", "E2")["n_false"] == 1
    assert not m.false_saving(recs, "total", "E2")["ok"]   # 1 of 5 = 20% > 10%
    monkeypatch.setattr(m, "SAVE_LIMIT", 0.5)
    assert m.false_saving(recs, "total", "E2")["n_false"] == 0
    monkeypatch.undo()
    # a case whose true saving is exactly at the limit is not below it
    recs = [rec(85, 100, 100)] * 5 + [rec(100, 100, 100)] * 5
    fs = m.false_saving(recs, "total", "E2")
    assert fs["n_below_15"] == 5 and fs["n_false"] == 0
    # fewer than 5 cases: not testable, ok
    few = m.false_saving([rec(100, 100, 200)] * 4, "total", "E2")
    assert not few["testable"] and few["ok"] and few["share"] == 1.0
    assert m.false_saving([rec(50, 100, 200)] * 4, "total", "E2")["share"] is None
    # coverage: closed interval
    recs = [rec(1, 100, 100)] * 4 + [rec(1, 100, 125)]     # 100 <= 125 * 0.8 = 100: on the edge
    assert m.coverage(recs, "total", 0.2, "E2")["share"] == 1.0
    assert m.coverage([rec(1, 100, 126)], "total", 0.2, "E2")["share"] == 0.0
    cov = m.coverage([rec(1, 100, 100)] * 4 + [rec(1, 100, 200)], "total", 0.1, "E2")
    assert cov["share"] == 0.8 and cov["ok"] and cov["width"] == 0.2 and cov["half_width"] == 0.1
    assert not m.coverage([rec(1, 100, 100)] * 3 + [rec(1, 100, 200)] * 2, "total", 0.1, "E2")["ok"]
    # near zero: observed within 5% of the truth
    nz = m.near_zero([rec(104, 100, 130), rec(106, 100, 130), rec(96, 100, 100), rec(94, 100, 100)], "E2")
    assert nz == {"n": 2, "n_printing_15": 1}
    monkeypatch.setattr(m, "NEAR_ZERO", 0.5)
    assert m.near_zero([rec(150, 100, 130)], "E2")["n"] == 1
    monkeypatch.undo()
    assert m.saving_of([rec(50, 100, 0), rec(50, 300, 0)], "usd") == pytest.approx(0.75)


# --- M0 -------------------------------------------------------------------------------------------------------------
def test_m0_passes_on_the_clean_payload():
    z = m.m0_checks(build()["rows"])
    assert z["all_ok"] and z["cache_miss_calls"] == 0 and z["gap_max"] <= 10
    assert z["launch_deviation_max"]["ctx1"] <= m.CTX1_TOL


@pytest.mark.parametrize("name,mut,key", [
    ("fresh run missing", lambda p: p["rows"].remove(next(r for r in p["rows"] if r["kind"] == "fresh")), "fresh_complete"),
    ("extra fresh run", lambda p: p["rows"].append(dict(next(r for r in p["rows"] if r["kind"] == "fresh"))), "fresh_complete"),
    ("fresh model", lambda p: next(r for r in p["rows"] if r["kind"] == "fresh").update(models=["other"]), "fresh_complete"),
    ("fresh two calls", lambda p: next(r for r in p["rows"] if r["kind"] == "fresh").update(k=2), "fresh_complete"),
    ("grouped model", lambda p: next(r for r in p["rows"] if r["kind"] == "grouped").update(models=["other"]), "grouped_complete"),
    ("grouped one call", lambda p: next(r for r in p["rows"] if r["kind"] == "grouped").update(k=1), "grouped_complete"),
    ("grouped duplicate task", lambda p: [r for r in p["rows"] if r["kind"] == "grouped"][1].update(
        task=[r for r in p["rows"] if r["kind"] == "grouped"][0]["task"]), "grouped_complete"),
    ("grouped task unknown", lambda p: [r for r in p["rows"] if r["kind"] == "grouped"][0].update(task="not_a_task"), "grouped_complete"),
    ("grouped position repeated", lambda p: [r for r in p["rows"] if r["kind"] == "grouped"][1].update(pos=1), "grouped_complete"),
    ("grouped row missing", lambda p: p["rows"].remove([r for r in p["rows"] if r["kind"] == "grouped"][-1]), "grouped_complete"),
    ("cache identity", lambda p: next(r for r in p["rows"] if r["kind"] == "grouped").update(gap_max=m.GAP_TOL + 1), "cache_identity"),
])
def test_m0_failures(name, mut, key):
    p = build()
    mut(p)
    z = m.m0_checks(p["rows"])
    assert not z[key] and not z["all_ok"], name
    if key in ("fresh_complete", "grouped_complete"):
        assert z["launch_comparable"] is False and z["launch_deviation_max"] is None


def test_m0_tolerances_are_inclusive_and_launch_is_compared_to_the_fresh_median():
    p = build()
    z0 = m.m0_checks(p["rows"])
    assert z0["all_ok"]
    med = m.fresh_medians([r for r in p["rows"] if r["kind"] == "fresh"])
    first = next(r for r in p["rows"] if r["kind"] == "grouped" and r["pos"] == 1)
    for key, tol, field in (("ctx1", m.CTX1_TOL, "ctx1"), ("cw1", m.CW1_TOL, "cw1"), ("ctx2", m.CTX2_TOL, "ctx2")):
        for factor, ok in ((1 + tol * 0.99, True), (1 + tol * 1.02, False), (1 - tol * 1.02, False)):
            q = copy.deepcopy(p)
            f = next(r for r in q["rows"] if r["kind"] == "grouped" and r["pos"] == 1 and r["session"] == first["session"])
            f[field] = int(med[key] * factor)
            assert m.m0_checks(q["rows"])["launch_comparable"] is ok, (key, factor)
    q = copy.deepcopy(p)
    next(r for r in q["rows"] if r["kind"] == "grouped").update(gap_max=m.GAP_TOL)
    assert m.m0_checks(q["rows"])["cache_identity"]
    q = copy.deepcopy(p)
    next(r for r in q["rows"] if r["kind"] == "grouped").update(misses=3)
    z = m.m0_checks(q["rows"])
    assert z["all_ok"] and z["cache_miss_calls"] == 3                      # misses are counted, not excluded


def test_a_launch_that_differs_from_the_fresh_arm_stops_the_scoring():
    p = build()
    for r in p["rows"]:
        if r["kind"] == "grouped" and r["pos"] == 1:
            r["ctx1"] = int(r["ctx1"] * 1.05)
    res = m.score(p)
    assert res["verdicts"] == {"E2": "INVALID", "E5": "INVALID"} and not res["m0"]["launch_comparable"]
    assert "task_level" not in res


# --- verdicts ------------------------------------------------------------------------------------------------------
def fake(verdicts, medians=None, e3=0.5, e1=0.5, informative=True):
    """A hand-made evaluation for one estimator named E2."""
    medians = medians or {}
    ev = {}
    for q in m.QUANTITIES:
        v = verdicts.get(q, "SUPPORTED")
        ev[q] = {"limit_median": 0.1, "limit_p90": 0.2,
                 "E2": {"verdict": v, "gate_passes": v != "NOT SUPPORTED", "median": medians.get(q, 0.05),
                        "placebo_informative": informative},
                 "E3": {"median": e3}, "E1": {"median": e1}}
    return ev


def fake_recs(n=20, saving_true=0.5, est_saving=0.5, spread=0.0):
    out = []
    for i in range(n):
        truth = 100.0
        obs = truth * (1 - saving_true)
        est = obs / (1 - est_saving)
        out.append({"obs": {"total": obs, "usd": obs}, "truth": {"total": truth, "usd": truth},
                    "E2": {"total": est, "usd": est}})
    return out


SESSION_OK = {"usd": {"verdict": "SUPPORTED"}, "total": {"gate_passes": True}}
M0_OK = {"all_ok": True}


def test_judge_branches():
    recs = fake_recs()
    assert m.judge("E2", fake({}), recs, SESSION_OK, M0_OK)["verdict"] == "SUPPORTED"
    # M0 failure
    assert m.judge("E2", fake({}), recs, SESSION_OK, {"all_ok": False})["verdict"] == "INVALID"
    # usd placebo not above its limit
    assert m.judge("E2", fake({}, informative=False), recs, SESSION_OK, M0_OK)["verdict"] == "NOT INFORMATIVE"
    # cache read fails but the dollar core holds: CANDIDATE
    j = m.judge("E2", fake({"cr": "NOT SUPPORTED"}), recs, SESSION_OK, M0_OK)
    assert j["verdict"] == "CANDIDATE" and not j["G1"] and j["G2"]
    # total fails: CANDIDATE
    assert m.judge("E2", fake({"total": "NOT SUPPORTED"}), recs, SESSION_OK, M0_OK)["verdict"] == "CANDIDATE"
    # a non-informative cache-read placebo does not stop G1 (the gate itself passes)
    assert m.judge("E2", fake({"cr": "NOT INFORMATIVE"}), recs, SESSION_OK, M0_OK)["verdict"] == "SUPPORTED"
    # unc or usd must be SUPPORTED (informative and within the limits)
    assert m.judge("E2", fake({"unc": "NOT INFORMATIVE"}), recs, SESSION_OK, M0_OK)["verdict"] == "NOT SUPPORTED"
    assert m.judge("E2", fake({"usd": "NOT SUPPORTED"}), recs, SESSION_OK, M0_OK)["verdict"] == "NOT SUPPORTED"
    # G2: worse than the plain ratio on any gated quantity, or worse than the replay on unc or usd
    j = m.judge("E2", fake({}, medians={"cr": 0.06}, e3=0.05), recs, SESSION_OK, M0_OK)
    assert not j["G2"] and j["verdict"] == "NOT SUPPORTED"
    ev = fake({})
    ev["usd"]["E1"]["median"] = 0.01
    assert not m.judge("E2", ev, recs, SESSION_OK, M0_OK)["G2"]
    ev = fake({})
    ev["cr"]["E1"]["median"] = 0.001                          # E1 is only a comparator on unc and usd
    assert m.judge("E2", ev, recs, SESSION_OK, M0_OK)["G2"]
    # G3: session level
    assert m.judge("E2", fake({}), recs, {"usd": {"verdict": "NOT SUPPORTED"}, "total": {"gate_passes": True}}, M0_OK)["verdict"] == "CANDIDATE"
    assert m.judge("E2", fake({}), recs, {"usd": {"verdict": "SUPPORTED"}, "total": {"gate_passes": False}}, M0_OK)["verdict"] == "CANDIDATE"
    # G4: false savings of 15% or more printed where the truth is below 15%
    bad = fake_recs(saving_true=0.0, est_saving=0.3)
    j = m.judge("E2", fake({}), bad, SESSION_OK, M0_OK)
    assert not j["G4"]["total"]["ok"] and j["verdict"] == "CANDIDATE"
    # G5: coverage
    wide = fake_recs(est_saving=0.0)                         # truth 100, estimate 50: outside +-20%
    j = m.judge("E2", fake({}), wide, SESSION_OK, M0_OK)
    assert not j["G5"]["usd"]["ok"] and j["verdict"] == "CANDIDATE"
    assert j["near_zero"]["n"] == 0


def test_judge_uses_the_named_estimator():
    ev = fake({})
    ev["usd"]["E5"] = {"verdict": "NOT SUPPORTED", "gate_passes": False, "median": 0.3, "placebo_informative": True}
    for q in m.QUANTITIES:
        ev[q].setdefault("E5", copy.deepcopy(ev[q]["E2"]))
    recs = fake_recs()
    for r in recs:
        r["E5"] = r["E2"]
    assert m.judge("E2", ev, recs, SESSION_OK, M0_OK)["verdict"] == "SUPPORTED"
    assert m.judge("E5", ev, recs, SESSION_OK, M0_OK)["verdict"] == "NOT SUPPORTED"


# --- session level -------------------------------------------------------------------------------------------------
def test_session_level_sums_the_six_tasks_and_compares_with_b1():
    payload = build(fresh_dk=True, grouped_dk=True, seed=19)
    recs = m.predictions(payload["rows"])
    sess = m.session_level(recs, payload["rows"])
    for q in m.QUANTITIES:
        assert sess[q]["n"] == 4
    for i, s in enumerate(("s1", "s2", "s3", "s4")):
        rs = [r for r in recs if r["session"] == s]
        truth = sum(r["truth"]["usd"] for r in rs)
        assert sess["usd"]["E2"]["signed"][i] == pytest.approx(round(sum(r["E2"]["usd"] for r in rs) / truth - 1, 6))
        assert sess["usd"]["E0"]["signed"][i] == pytest.approx(round(sum(r["E0"]["usd"] for r in rs) / truth - 1, 6))
        first = next(r for r in rs if r["pos"] == 1)
        assert sess["usd"]["B1"]["signed"][i] == pytest.approx(round(6 * first["obs"]["usd"] / truth - 1, 6))
    for q in m.SESSION_QUANTITIES:
        assert {"limit_median", "limit_max", "aa_median", "aa_p95", "verdict"} <= set(sess[q])
    assert "verdict" not in sess["cr"]
    assert sess["usd"]["verdict"] == "SUPPORTED"


def test_session_verdict_rules():
    payload = build(fresh_dk=True, grouped_dk=True, seed=23)
    recs = m.predictions(payload["rows"])
    sess = m.session_level(recs, payload["rows"])
    cell = sess["usd"]
    assert cell["gate_passes"] == (cell["E2"]["median"] <= cell["limit_median"] and cell["E2"]["max"] <= cell["limit_max"])
    assert cell["placebo_informative"] == (cell["E0"]["median"] > cell["limit_median"])
    broken = copy.deepcopy(recs)
    for r in broken:
        r["E2"] = {k: v * 1.5 for k, v in r["E2"].items()}
    cell = m.session_level(broken, payload["rows"])["usd"]
    assert cell["verdict"] == "NOT SUPPORTED" and not cell["gate_passes"]
    flat = copy.deepcopy(recs)
    for r in flat:
        r["E0"] = copy.deepcopy(r["truth"])
    assert m.session_level(flat, payload["rows"])["usd"]["verdict"] == "NOT INFORMATIVE"


# --- end to end ----------------------------------------------------------------------------------------------------
def test_score_on_the_exact_mechanism_supports_e2_and_is_deterministic():
    payload = build()
    res = m.score(payload)
    assert res["m0"]["all_ok"] and res["n_cases"] == 20
    assert res["verdicts"]["E2"] == "SUPPORTED"
    # the first task's own call-2 write is counted twice in the launch terms (about 1.9% of the uncached tokens here)
    for q, bound in (("unc", 0.03), ("cr", 0.01), ("total", 0.01), ("usd", 0.02)):
        assert res["task_level"][q]["E2"]["median"] < bound
        assert res["task_level"][q]["E0"]["median"] > 5 * res["task_level"][q]["E2"]["median"]
    assert res["descriptive"]["saving_cases"]["usd"] > 0.4
    assert res["descriptive"]["accepted"] == {"grouped": 24, "of": 24, "fresh": 96}
    assert json.dumps(m.score(copy.deepcopy(payload)), sort_keys=True) == json.dumps(res, sort_keys=True)


def test_score_reports_call_noise_honestly():
    res = m.score(build(fresh_dk=True, grouped_dk=True, seed=29))
    assert res["m0"]["all_ok"]
    assert res["task_level"]["cr"]["aa_median"] > 0.0
    assert res["task_level"]["unc"]["E2"]["median"] < 0.03            # uncached does not depend on the call count much
    assert res["verdicts"]["E2"] in {"SUPPORTED", "CANDIDATE", "NOT SUPPORTED"}
    assert set(res["descriptive"]["by_position"]) == {f"pos={i}" for i in range(1, 7)}
    assert set(res["descriptive"]["by_session"]) == {"session=s1", "session=s2", "session=s3", "session=s4"}


def test_a_grouped_arm_that_writes_more_fails_the_dollar_core():
    res = m.score(build(grouped_scale=4.0))
    assert res["verdicts"]["E2"] == "NOT SUPPORTED"
    assert res["task_level"]["unc"]["E2"]["verdict"] == "NOT SUPPORTED"


def test_the_prompt_term_is_the_known_small_bias():
    exact = m.score(build())
    prompt = m.score(build(grouped_prompt=300))
    # each later task re-writes its 300-token prompt: E2 over-predicts uncached by about that much, well inside the limits
    d = prompt["task_level"]["unc"]["E2"]["signed_median"] - exact["task_level"]["unc"]["E2"]["signed_median"]
    assert 0.003 < d < 0.02 and prompt["verdicts"]["E2"] == "SUPPORTED"


def test_the_result_holds_no_paths_ids_or_text():
    res = json.dumps(m.score(build(fresh_dk=True, grouped_dk=True, seed=31)))
    assert not re.search(r"/tmp|/root|/home|session_[A-Za-z0-9]{6,}|agent-|\.jsonl|[0-9a-f]{8}-[0-9a-f]{4}-", res)
    rows = json.dumps(build()["rows"])
    assert not re.search(r"/tmp|/root|/home|session_|agent-|\.jsonl", rows)


# --- extract (synthetic transcripts) ------------------------------------------------------------------------------
def write_transcript(path, calls_by_task, prompts):
    lines, n = [], 0
    for ti, (task, calls) in enumerate(calls_by_task):
        lines.append(json.dumps({"type": "user", "message": {"content": prompts[ti]}}))
        for c in calls:
            n += 1
            lines.append(json.dumps({"type": "assistant", "message": {
                "id": f"msg{n}", "model": c["model"], "content": [{"type": "text", "text": "x"}],
                "usage": {"input_tokens": c["in"], "cache_creation_input_tokens": c["cw"],
                          "cache_read_input_tokens": c["cr"], "output_tokens": c["out"]}}}))
    path.write_text("\n".join(lines) + "\n")


def test_extract_builds_aggregate_rows_from_transcripts(tmp_path, monkeypatch):
    from bench.optimizer_lab import live_pilot as lp
    monkeypatch.setattr(lp, "check", lambda root, task, arm, fixture: (task != "b", "ok"))
    ws = tmp_path / "ws"
    k, h = 4, [700] * 3
    fresh = tmp_path / "f.jsonl"
    write_transcript(fresh, [("a", make_calls(k, h))], ["Fix it in " + str(ws / lp.folder("a", "x"))])
    sess = tmp_path / "s.jsonl"
    c1 = make_calls(k, h)
    prev = 2 + c1[-1]["cw"] + c1[-1]["cr"]
    c2 = make_calls(k, h, prev)
    write_transcript(sess, [("a", c1), ("b", c2)], [f"task in {ws / lp.folder('a', 's1')}", f"next in {ws / lp.folder('b', 's1')}"])
    runmap = {"fresh": [{"task": "a", "label": "default0", "transcript": str(fresh)}],
              "sessions": {"s1": {"transcript": str(sess), "order": ["a", "b"], "continues": {"b": 1}}}}
    out = m.extract(runmap, ws, {("a", "default0"): {"accepted": True, "continues": 0}})
    rows = out["rows"]
    assert [r["kind"] for r in rows] == ["fresh", "grouped", "grouped"]
    assert rows[0]["k"] == k and rows[0]["cw1"] == W1 + 2 and rows[0]["ctx1"] == P + W1 + 2 and rows[0]["task"] == "a"
    g1, g2 = rows[1], rows[2]
    assert (g1["pos"], g1["task"], g1["accepted"], g1["continues"]) == (1, "a", True, 0)
    assert (g2["pos"], g2["task"], g2["accepted"], g2["continues"]) == (2, "b", False, 1)
    assert g1["k"] == g2["k"] == k and g2["gap_max"] == 2 and g2["misses"] == 0
    assert g2["cr"] == sum(c["cr"] for c in c2)
    text = json.dumps(out)
    assert str(tmp_path) not in text and "x" not in {r["label"] for r in rows}
    assert out["fixture"] == "confirm3" and out["model"] == m.MODEL


def test_extract_refuses_a_task_with_no_calls(tmp_path, monkeypatch):
    from bench.optimizer_lab import live_pilot as lp
    monkeypatch.setattr(lp, "check", lambda *a: (True, "ok"))
    ws = tmp_path / "ws"
    sess = tmp_path / "s.jsonl"
    write_transcript(sess, [("a", make_calls(3, [100] * 2))], [f"in {ws / lp.folder('a', 's1')}"])
    runmap = {"fresh": [], "sessions": {"s1": {"transcript": str(sess), "order": ["a", "b"]}}}
    with pytest.raises(ValueError):
        m.extract(runmap, ws, {})


# --- added after the first mutation run: boundaries and fields the first tests did not pin --------------------------
def test_task_row_gap_is_absolute():
    calls = [{"in": 2, "cw": 100, "cr": 1000, "out": 5, "model": "x"}, {"in": 2, "cw": 40, "cr": 1100, "out": 6, "model": "x"}]
    assert m.task_row(calls, prev_ctx=900)["gap_max"] == 100       # the cache read above the previous context counts too


def test_fresh_medians_are_medians_of_the_three_launch_numbers():
    rows = [{"ctx1": v, "cw1": 2 * v, "ctx2": 3 * v} for v in (10, 20, 30, 1000)]
    assert m.fresh_medians(rows) == {"ctx1": 25.0, "cw1": 50.0, "ctx2": 75.0}


def test_extract_checks_the_first_call_of_a_later_task_against_the_previous_context(tmp_path, monkeypatch):
    from bench.optimizer_lab import live_pilot as lp
    monkeypatch.setattr(lp, "check", lambda *a: (True, "ok"))
    ws = tmp_path / "ws"
    c1 = make_calls(4, [700] * 3)
    prev = 2 + c1[-1]["cw"] + c1[-1]["cr"]
    c2 = make_calls(4, [700] * 3, prev - 300)           # its first call reads 300 tokens less than the previous context
    sess = tmp_path / "s.jsonl"
    write_transcript(sess, [("a", c1), ("b", c2)], [f"in {ws / lp.folder('a', 's1')}", f"in {ws / lp.folder('b', 's1')}"])
    out = m.extract({"fresh": [], "sessions": {"s1": {"transcript": str(sess), "order": ["a", "b"]}}}, ws, {})
    assert [r["gap_max"] for r in out["rows"]] == [2, 302]


def test_session_cells_use_the_noise_widened_limits(monkeypatch):
    rows = build(fresh_dk=True, seed=41)["rows"]
    monkeypatch.setattr(m, "LIMITS", {q: (1e-9, 1e-9) for q in m.QUANTITIES})
    got = m.session_aa(rows)
    for q in m.SESSION_QUANTITIES:
        assert got[q]["limit_median"] == pytest.approx(got[q]["aa_median"], abs=1e-6)
        assert got[q]["limit_max"] == pytest.approx(got[q]["aa_p95"], abs=1e-6)
        assert got[q]["aa_p95"] > got[q]["aa_median"] > 0


def session_recs(e0_factor, e2_factors):
    """Four sessions of six records with total and usd equal to 4 per record (truth 4); E0 = e0_factor x truth, the
    session's E2 = its factor x truth (binary fractions, so equalities are exact)."""
    recs = []
    for s, f2 in zip(("s1", "s2", "s3", "s4"), e2_factors):
        for pos in range(1, 7):
            truth = {q: 4.0 for q in m.QUANTITIES}
            recs.append({"group": f"{s}{pos}", "session": s, "pos": pos, "obs": {q: 4.0 * e0_factor for q in m.QUANTITIES},
                         "truth": truth, "E0": {q: 4.0 * e0_factor for q in m.QUANTITIES},
                         "E2": {q: 4.0 * f2 for q in m.QUANTITIES}})
    return recs


def test_session_gate_boundaries(monkeypatch):
    fixed = {q: {"aa_median": 0.0, "aa_p95": 0.0, "limit_median": 0.25, "limit_max": 0.5} for q in m.SESSION_QUANTITIES}
    monkeypatch.setattr(m, "session_aa", lambda rows: fixed)
    # the placebo must be strictly above the median limit (a 25% miss at a 25% limit is not informative)
    cell = m.session_level(session_recs(1.25, [1, 1, 1, 1]), [])["usd"]
    assert cell["E0"]["median"] == 0.25 and not cell["placebo_informative"] and cell["verdict"] == "NOT INFORMATIVE"
    cell = m.session_level(session_recs(1.5, [1, 1, 1, 1]), [])["usd"]
    assert cell["placebo_informative"] and cell["verdict"] == "SUPPORTED"
    # the median error alone: limits are inclusive
    cell = m.session_level(session_recs(2.0, [1.25, 1.25, 1.25, 1.25]), [])["usd"]
    assert cell["E2"]["median"] == 0.25 and cell["gate_passes"]
    cell = m.session_level(session_recs(2.0, [1.5, 1.5, 1.5, 1.5]), [])["usd"]
    assert cell["E2"]["max"] == 0.5 and not cell["gate_passes"]          # median 0.5 > 0.25 although max 0.5 <= 0.5
    # the max error alone
    cell = m.session_level(session_recs(2.0, [1, 1, 1, 1.5]), [])["usd"]
    assert cell["E2"]["median"] == 0.0 and cell["E2"]["max"] == 0.5 and cell["gate_passes"]
    cell = m.session_level(session_recs(2.0, [1, 1, 1, 1.75]), [])["usd"]
    assert cell["E2"]["max"] == 0.75 and not cell["gate_passes"]          # median 0 <= 0.25 but max 0.75 > 0.5


def test_false_saving_and_share_boundaries_with_binary_limits(monkeypatch):
    def rec(obs, truth, est):
        return {"obs": {"total": obs, "usd": obs}, "truth": {"total": truth, "usd": truth}, "E2": {"total": est, "usd": est}}
    monkeypatch.setattr(m, "SAVE_LIMIT", 0.5)
    assert m.false_saving([rec(100, 100, 200)] * 5, "total", "E2")["n_false"] == 5      # an exact 50% printed saving counts
    assert m.false_saving([rec(100, 100, 199)] * 5, "total", "E2")["n_false"] == 0
    assert m.false_saving([rec(50, 100, 100)] * 5, "total", "E2")["n_below_15"] == 0     # a true saving at the limit is not below it
    assert m.false_saving([rec(51, 100, 100)] * 5, "total", "E2")["n_below_15"] == 5
    monkeypatch.undo()
    five = m.false_saving([rec(100, 100, 100)] * 5, "total", "E2")
    assert five["testable"] and five["n_below_15"] == 5
    assert not m.false_saving([rec(100, 100, 100)] * 4, "total", "E2")["testable"]
    ten = [rec(100, 100, 100)] * 9 + [rec(100, 100, 200)]
    assert m.false_saving(ten, "total", "E2")["share"] == 0.1 and m.false_saving(ten, "total", "E2")["ok"]
    assert not m.false_saving(ten[1:] + [rec(100, 100, 200)] * 2, "total", "E2")["ok"]


def test_near_zero_is_judged_on_total_tokens_only():
    rec = {"obs": {"total": 104.0, "usd": 50.0}, "truth": {"total": 100.0, "usd": 100.0}, "E2": {"total": 130.0, "usd": 100.0}}
    assert m.near_zero([rec], "E2") == {"n": 1, "n_printing_15": 1}
    rec2 = {"obs": {"total": 150.0, "usd": 100.0}, "truth": {"total": 100.0, "usd": 100.0}, "E2": {"total": 130.0, "usd": 100.0}}
    assert m.near_zero([rec2], "E2")["n"] == 0


def test_judge_g4_alone_downgrades_supported():
    # estimates inside the +-20% interval of the truth, yet printing a 15%+ saving where the truth shows none
    recs = fake_recs(saving_true=0.0, est_saving=0.0)
    for r in recs:
        r["E2"] = {"total": 118.0, "usd": 118.0}      # obs 100, truth 100: printed saving 1 - 100/118 = 15.3%
    j = m.judge("E2", fake({}), recs, SESSION_OK, M0_OK)
    assert j["G5"]["total"]["ok"] and j["G5"]["usd"]["ok"] and not j["G4"]["total"]["ok"]
    assert j["verdict"] == "CANDIDATE"


def test_e5_and_e2_get_their_own_verdicts_and_drift_is_position_one():
    payload = build()
    res = m.score(payload)
    assert res["E2"]["G1"] and not res["E5"]["G1"]                      # shrinking exact per-task call counts costs accuracy
    assert res["verdicts"]["E5"] in ("CANDIDATE", "NOT SUPPORTED") and res["verdicts"]["E2"] == "SUPPORTED"
    first = [r for r in m.predictions(payload["rows"]) if r["pos"] == 1]
    for q in m.QUANTITIES:
        expect = float(np.median([abs(r["E0"][q] / r["truth"][q] - 1) for r in first]))
        assert res["descriptive"]["drift_position1_E0_median"][q] == pytest.approx(round(expect, 6))
