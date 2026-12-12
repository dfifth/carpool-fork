"""Tests for the round-24 module (`baseline_estimate_r24`, addendum Y): K6 in long sessions, the registered constants and partitions, the validity
checks (including compaction), the gates, the windows and the verdict on constructed records, an end-to-end scoring run on synthetic rows, and the
command line."""
from __future__ import annotations

import copy
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import baseline_estimate_r23 as r23
from bench.optimizer_lab import baseline_estimate_r24 as m

RES = Path("bench/optimizer_lab/results")


# --- constants and the estimator ----------------------------------------------------------------------------------
def test_constants_are_the_registered_ones():
    assert (m.C6, m.S_LONG, m.Z90, m.SEEDS, m.N_POS) == (1.30, 0.08, 1.645, (24001, 24002, 24003), 12)
    assert (m.BATCH, m.BASE, m.EARLY, m.LATE) == ("L", "A", (2, 6), (7, 12)) and m.LABELS == ("l1a", "l1b", "l2a", "l2b", "l3a", "l3b")
    assert m.P1_LIMITS == (0.10, 0.20) and m.PW_LIMITS == (0.12, 0.25) and m.P2_BASE == (0.15, 0.35)
    assert (m.SAVE_PRINT, m.SAVE_HIGH, m.FALSE_MAX, m.DETECT_MIN, m.MIN_CASES) == (0.15, 0.25, 0.10, 0.60, 10)
    assert (m.COVER_MIN, m.HALF_WIDTH_MAX, m.D1_RANGE, m.D2_MIN, m.D3_RANGE, m.D1_LATE_MIN_N) == (0.80, 0.25, (1.0, 1.6), 0.4, (-0.6, 0.6), 10)
    assert m.P6_LIMITS == {"total": (0.15, 0.25), "usd": (0.12, 0.25)} and m.SPEND_CAP == 12.0 and m.CONTINUITY_MIN == 0.98
    assert m.GATED == ("K0", "K2", "K4", "E10") and m.C6 == r23.C6 and m.MODEL == "claude-sonnet-5-5"
    assert (m.REPAIR_TASK, m.REPAIR_BATCH, m.REPAIR_FILE, m.REPAIR_ARMS, m.N_REPAIR) == (
        "to_binary_r3", "F", "baseline-estimate-r24-repair-runs.json", ("rfix0", "rfix1", "rfix2", "rfix3"), 4)


def test_the_interval_half_width_and_the_coverage_floor_follow_the_derivation_in_the_docstring():
    random_part = 0.10 * np.sqrt(5 / 11)
    s = float(np.sqrt(random_part ** 2 + 0.03 ** 2))
    assert abs(random_part - 0.0674) < 1e-4 and abs(s - 0.0738) < 1e-3 and s < m.S_LONG <= round(s + 0.005, 2) + 1e-12
    assert abs(0.9 ** 6 - 0.531) < 1e-3 and abs(0.9 ** 6 + 6 * 0.9 ** 5 * 0.1 - 0.886) < 1e-3
    assert 5 / 6 >= m.COVER_MIN > 4 / 6 and m.COVER_MIN < 0.85
    assert "0.0735" in m.__doc__ and "0.9^6 = 0.53" in m.__doc__


def test_k6_is_round_23s_estimator():
    k, e = np.array([3.0, 4.0, 5.0]), np.array([1.0, 0.0, 2.0])
    assert np.array_equal(m.k6(k, e), r23.k6(k, e)) and np.array_equal(m.k6(k, e), np.array([4.3, 4.0, 6.3]))


# --- partitions ---------------------------------------------------------------------------------------------------
def test_partitions_are_three_registered_shuffles_cut_in_two():
    tasks = r22.confirm3_tasks()
    p = m.partitions()
    assert list(p) == list(m.LABELS) and all(len(v) == 12 == len(set(v)) for v in p.values())
    for i, seed in enumerate(m.SEEDS, 1):
        order = sorted(tasks)
        random.Random(seed).shuffle(order)
        assert p[f"l{i}a"] == order[:12] and p[f"l{i}b"] == order[12:]
        assert sorted(p[f"l{i}a"] + p[f"l{i}b"]) == sorted(tasks)
    assert p["l1a"] != p["l2a"] != p["l3a"] and p == m.partitions()
    assert len({tuple(v) for v in p.values()}) == 6


# --- M0 ---------------------------------------------------------------------------------------------------------
def synth_rows(k_fn=None, carried_fn=None):
    exp = m.partitions()
    tasks = sorted(r22.confirm3_tasks())
    base = {"inp": 100, "cw": 24000, "cr": 60000, "out": 900, "ctx1": 72300, "cw1": 24300, "ctx2": 87000, "cw2": 500, "ctx_last": 90000,
            "misses": 0, "gap_max": 5, "models": [m.MODEL], "accepted": True, "continues": 0}
    fresh = [{"kind": "fresh", "task": t, "label": rep, "session": None, "pos": None, "k": 5} | base for t in tasks for rep in ("r1", "r2")]
    gr = []
    for label, order in exp.items():
        for pos, t in enumerate(order, 1):
            k = k_fn(label, pos) if k_fn else 4
            c = carried_fn(label, pos) if carried_fn else (0 if pos == 1 else 1)
            gr.append({"kind": "grouped", "batch": "L", "task": t, "label": f"session-{label}", "session": label, "pos": pos, "k": k,
                       "carried": c, "edit_files": 1, "edit_noread": c, "read_files": 0} | dict(base, ctx1=90000 + 1000 * pos, ctx_last=91000 + 1000 * pos))
    return fresh, gr


def test_m0_accepts_the_registered_sessions_and_rejects_each_violation():
    fresh, gr = synth_rows()
    for g in gr:
        if g["pos"] == 1:
            g.update(ctx1=72300)       # the launch is that of the fresh runs
    ok = m.m0(fresh + gr, m.partitions())
    assert ok["all_ok"] and ok["complete"] and ok["launch_comparable"] and ok["cache_identity"] and ok["no_compaction"]
    assert ok["continuity_min"] > 0.99 and ok["unaccepted"] == 0 and ok["continues"] == 0 and ok["cache_miss_calls"] == 0
    # a session with a missing position, a swapped order, a foreign model, a one-call turn
    assert not m.m0(fresh + [g for g in gr if not (g["session"] == "l2a" and g["pos"] == 7)], m.partitions())["complete"]
    swapped = copy.deepcopy(gr)
    a, b = [g for g in swapped if g["session"] == "l1a" and g["pos"] in (3, 4)]
    a["task"], b["task"] = b["task"], a["task"]
    assert not m.m0(fresh + swapped, m.partitions())["complete"]
    other = copy.deepcopy(gr)
    other[40]["models"] = ["x"]
    assert not m.m0(fresh + other, m.partitions())["complete"]
    short = copy.deepcopy(gr)
    short[40]["k"] = 1
    assert not m.m0(fresh + short, m.partitions())["complete"]
    assert not m.m0(fresh + gr, {k: v for k, v in m.partitions().items() if k != "l3b"})["complete"]


def test_m0_checks_each_launch_quantity_on_its_own_and_every_flag_blocks_all_ok():
    fresh, gr = synth_rows()
    for g in gr:
        if g["pos"] == 1:
            g.update(ctx1=72300)
    assert m.m0(fresh + gr, m.partitions())["all_ok"]
    for key, tol in (("ctx1", 0.01), ("cw1", 0.02), ("ctx2", 0.025)):
        base = {"ctx1": 72300, "cw1": 24300, "ctx2": 87000}[key]
        for factor, expect in ((1 + 0.5 * tol, True), (1 + 2 * tol, False)):
            rows = copy.deepcopy(gr)
            next(g for g in rows if g["pos"] == 1 and g["session"] == "l2b")[key] = base * factor
            v = m.m0(fresh + rows, m.partitions())
            assert v["launch_comparable"] is expect and v["all_ok"] is expect, (key, factor)
    gap = copy.deepcopy(gr)
    gap[5]["gap_max"] = 5000
    v = m.m0(fresh + gap, m.partitions())
    assert v["launch_comparable"] and v["no_compaction"] and v["complete"] and not v["cache_identity"] and not v["all_ok"]


def test_m0_rerun_label_stands_for_its_session_and_a_duplicate_session_is_not_complete():
    fresh, gr = synth_rows()
    for g in gr:
        if g["pos"] == 1:
            g.update(ctx1=72300)
    rerun = copy.deepcopy(gr)
    for g in rerun:
        if g["session"] == "l1b":
            g["session"] = "l1br"
            g["label"] = "session-l1br"
    assert m.m0(fresh + rerun, m.partitions())["all_ok"]
    both = gr + [dict(g, session="l1br", label="session-l1br") for g in gr if g["session"] == "l1b"]
    assert not m.m0(fresh + both, m.partitions())["complete"]


def test_m0_flags_a_context_that_shrinks_between_turns_and_a_cache_gap():
    fresh, gr = synth_rows()
    for g in gr:
        if g["pos"] == 1:
            g.update(ctx1=72300)
    bad = copy.deepcopy(gr)
    t = next(g for g in bad if g["session"] == "l1b" and g["pos"] == 8)
    t["ctx1"] = 0.5 * 90000                # a compaction: the turn starts from half the previous context
    v = m.m0(fresh + bad, m.partitions())
    assert v["complete"] and v["launch_comparable"] and not v["no_compaction"] and not v["all_ok"] and v["continuity_min"] < 0.98
    gap = copy.deepcopy(gr)
    gap[7]["gap_max"] = 5000
    assert not m.m0(fresh + gap, m.partitions())["cache_identity"]
    launch = copy.deepcopy(gr)
    next(g for g in launch if g["pos"] == 1 and g["session"] == "l3a")["cw1"] = 24300 * 1.05
    assert not m.m0(fresh + launch, m.partitions())["launch_comparable"]


# --- records, windows and the gates ---------------------------------------------------------------------------------
POS = np.arange(2, 13)
CARRIED = {2, 3, 4, 7, 8, 9}


def consistent_rec(session, early_shift=0.0, late_shift=0.0, priced=(0.05, 0.03)):
    """Positions 2 to 12: carried turns at 2, 3, 4, 7, 8, 9 (k 3, e 1, truth 4.3: avoided 1.3, true saving 30%) and the others (k 4, e 0, truth 4)."""
    e = np.array([1.0 if p in CARRIED else 0.0 for p in POS])
    k = np.where(e > 0, 3.0, 4.0)
    f = np.where(e > 0, 4.3, 4.0) * np.where(POS <= 6, 1.0 + early_shift, 1.0 + late_shift)
    return m.make_record(session, [f"t{p}" for p in POS], POS, k, e, f, {"total": priced[0], "usd": priced[1]})


def comp_cases(recs, factor):
    return [{"truth_t": r["truth_t"], "est": {e: r["truth_t"] * factor for e in ("K0", "K2", "K4", "E0h", "E10")}} for r in recs]


V_OK = {"all_ok": True}
AA = (0.05, 0.10)


def scenario(recs=None, factor=1.15, aa=AA, v=V_OK, **kw):
    recs = recs or [consistent_rec(f"s{i}", **kw) for i in range(6)]
    return m.judge(recs, comp_cases(recs, factor), aa, v)


def test_make_record_splits_the_session_into_the_two_windows():
    r = consistent_rec("s0")
    assert r["pos"].tolist() == list(range(2, 13)) and abs(r["error"]) < 1e-12 and r["early"]["f_hat"] == pytest.approx(3 * 4.3 + 2 * 4.0)
    assert r["late"]["f_hat"] == pytest.approx(3 * 4.3 + 3 * 4.0) and r["late"]["truth"] == pytest.approx(r["late"]["f_hat"])
    r2 = consistent_rec("s1", early_shift=0.2)
    assert r2["early"]["error"] == pytest.approx(1 / 1.2 - 1) and abs(r2["late"]["error"]) < 1e-12
    assert r2["early"]["k0_error"] == pytest.approx((3 * 3 + 2 * 4) / (1.2 * (3 * 4.3 + 2 * 4.0)) - 1)


def test_window_restricts_the_turns_to_the_inclusive_positions():
    recs = [consistent_rec("s0")]
    for lo, hi, n in ((2, 6, 5), (7, 12, 6), (12, 12, 1), (2, 12, 11), (5, 8, 4)):
        w = m.window(recs, lo, hi)[0]
        assert len(w["k"]) == n == len(w["e"]) == len(w["truth_t"])
    assert m.window(recs, 12, 12)[0]["e"].tolist() == [0.0] and m.window(recs, 7, 12)[0]["e"].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    r = consistent_rec("s1", early_shift=0.2)
    assert r["error"] == pytest.approx(r["f_hat"].sum() / r["truth_t"].sum() - 1) and r["k0_error"] == pytest.approx(r["k"].sum() / r["truth_t"].sum() - 1)
    assert r["k0_error"] != pytest.approx(r["error"])


def test_supported_when_every_gate_holds():
    j = scenario()
    assert j["verdict"] == "SUPPORTED" and j["valid"]
    assert all(j[g]["passes"] for g in ("P1", "P1w", "P2", "P3", "P4", "P5", "P6", "D2", "D3")) and j["D1"]["passes"] and j["D1"]["late_passes"]
    assert j["P4"]["coverage"] == 1.0 and j["P4"]["n_sessions"] == 6 and abs(j["P4"]["half_width"] - (np.exp(1.645 * 0.08) - 1)) < 1e-12
    assert j["P3"]["n_low"] == 30 and j["P3"]["n_high"] == 36 and j["P3"]["false_share"] == 0.0 and j["P3"]["detect_share"] == 1.0
    assert abs(j["D1"]["mean"] - 1.3) < 1e-12 and j["D1"]["n"] == 36 and j["D1"]["late_n"] == 18 and abs(j["D1"]["late_mean"] - 1.3) < 1e-12
    assert abs(j["D3"]["mean"]) < 1e-12 and j["D3"]["n"] == 30 and abs(j["D2"]["corr"] - 1.0) < 1e-9
    assert j["P2"]["stats"]["n"] == 66 and j["P2"]["limits"] == [0.15, 0.35]


def test_verdict_composition_clause_by_clause():
    ok = {c: True for c in m.SUPPORTED_CLAUSES}
    assert m.verdict_of(True, ok) == "SUPPORTED" and m.verdict_of(False, ok) == "NOT INFORMATIVE"
    assert m.SUPPORTED_CLAUSES == ("p1", "pw", "p2", "p3", "p4", "p5", "p6", "d1", "d1_late", "d2", "d3")
    assert m.CANDIDATE_CLAUSES == ("p1", "pw", "p3", "p5", "p6", "d1", "d1_late")
    for c in m.SUPPORTED_CLAUSES:
        flags = dict(ok, **{c: False})
        assert m.verdict_of(True, flags) == ("NOT SUPPORTED" if c in m.CANDIDATE_CLAUSES else "CANDIDATE"), c
        assert m.verdict_of(False, flags) == "NOT INFORMATIVE"
    assert m.verdict_of(True, {c: False for c in m.SUPPORTED_CLAUSES}) == "NOT SUPPORTED"
    assert m.verdict_of(True, dict(ok, p2=False, p4=False, d2=False, d3=False)) == "CANDIDATE"


def test_not_informative_when_the_batch_is_invalid():
    j = scenario(v={"all_ok": False})
    assert j["verdict"] == "NOT INFORMATIVE" and not j["valid"]


def test_p1_fails_when_the_session_errors_are_large():
    j = scenario(early_shift=0.35, late_shift=0.35)          # truth 35% above the estimate: error about -26%
    assert not j["P1"]["passes"] and not j["P1w"]["passes"] and j["verdict"] == "NOT SUPPORTED"


def test_the_late_window_is_gated_on_its_own():
    j = scenario(late_shift=0.20)          # the late window is 17% under (limit 12%) while the early window is exact; the whole session about -9%
    assert j["P1"]["passes"] and not j["P1w"]["passes"] and j["P1w"]["early"]["median"] < 1e-12 and j["P1w"]["late"]["median"] > m.PW_LIMITS[0]
    assert j["verdict"] == "NOT SUPPORTED"
    j2 = scenario(early_shift=0.20)
    assert not j2["P1w"]["passes"] and j2["P1w"]["early"]["median"] > m.PW_LIMITS[0] and j2["verdict"] == "NOT SUPPORTED"


def test_window_tail_is_the_worst_session_not_the_ninetieth_percentile():
    r = [consistent_rec(f"s{i}") for i in range(5)] + [consistent_rec("s5", late_shift=0.5)]       # one session 33% under in the late window
    j = scenario(recs=r)
    assert j["P1w"]["late"]["median"] < 1e-12 and j["P1w"]["late"]["p90"] < 0.25 < j["P1w"]["late"]["max"] and not j["P1w"]["passes"]


def test_window_limits_are_inclusive():
    f = 1 / (1 - 0.12) - 1          # truth that puts the window error at exactly -12%
    r = [consistent_rec(f"s{i}", late_shift=f) for i in range(6)]
    j = scenario(recs=r)
    assert j["P1w"]["late"]["median"] == pytest.approx(0.12) and j["P1w"]["passes"] is True


def test_p1_limits_are_ten_percent_median_and_twenty_percent_worst_session():
    r = [consistent_rec(f"s{i}", early_shift=0.0, late_shift=0.0) for i in range(6)]
    r[0] = consistent_rec("s0", early_shift=0.40, late_shift=0.40)       # one session far off: error -29%
    j = scenario(recs=r)
    assert j["P1"]["stats"]["median"] < 1e-12 and not j["P1"]["passes"] and j["P1"]["stats"]["max"] > 0.20 > j["P1"]["stats"]["p90"]     # the worst session gates, not the p90
    assert scenario(early_shift=0.1, late_shift=0.1)["P1"]["passes"] is True       # error 9.1%
    assert scenario(early_shift=0.12, late_shift=0.12)["P1"]["passes"] is False     # error 10.7%


def test_candidate_when_the_secondary_gates_fail_and_the_primary_ones_hold():
    j = scenario(aa=(0.05, 0.10))
    assert j["verdict"] == "SUPPORTED"

    def flat_for_noncarried(session):          # the other turns avoided 1.0 call each: D3 fails; the carried turns avoided 1.3: D1 holds
        r = consistent_rec(session)
        t = np.where(r["e"] > 0, 4.3, 5.0)
        return m.make_record(session, r["tasks"], r["pos"], r["k"], r["e"], t, r["priced"])
    recs = [flat_for_noncarried(f"s{i}") for i in range(6)]
    j2 = scenario(recs=recs)
    assert not j2["D3"]["passes"] and j2["D1"]["passes"] and j2["verdict"] != "SUPPORTED"


def test_candidate_needs_p1_the_windows_p3_p5_p6_and_both_d1_checks():
    # P6
    assert scenario(priced=(0.30, 0.03))["verdict"] == "NOT SUPPORTED"
    assert not scenario(priced=(0.16, 0.03))["P6"]["passes"] and not scenario(priced=(0.05, 0.13))["P6"]["passes"]
    assert scenario(priced=(0.15, 0.12))["P6"]["passes"]
    # P5: a tie with K0 is not beating it
    assert scenario(factor=1.0)["P5"]["passes"] is False and scenario(factor=1.0)["verdict"] == "NOT SUPPORTED"
    # D1 overall
    def with_avoided(av):
        def make(session):
            r = consistent_rec(session)
            t = np.where(r["e"] > 0, 3 + av, 4.0)
            return m.make_record(session, r["tasks"], r["pos"], r["k"], r["e"], t, r["priced"])
        return make
    low = [with_avoided(0.9)(f"s{i}") for i in range(6)]
    assert not scenario(recs=low)["D1"]["passes"] and scenario(recs=low)["verdict"] == "NOT SUPPORTED"
    for av in (1.0, 1.6):
        assert scenario(recs=[with_avoided(av)(f"s{i}") for i in range(6)])["D1"]["passes"] is True


def test_d1_late_needs_ten_carried_turns_and_its_mean_in_range():
    def late_avoids(av_late, carried_late=True):
        def make(session):
            e = np.array([1.0 if p in CARRIED and (p < 7 or carried_late) else 0.0 for p in POS])
            k = np.where(e > 0, 3.0, 4.0)
            f = np.where(e > 0, np.where(POS < 7, 4.3, 3 + av_late), 4.0)
            return m.make_record(session, [f"t{p}" for p in POS], POS, k, e, f, {"total": 0.05, "usd": 0.03})
        return make
    j = scenario(recs=[late_avoids(0.2)(f"s{i}") for i in range(6)])                      # late carried turns avoided only 0.2
    assert j["D1"]["late_mean"] == pytest.approx(0.2) and not j["D1"]["late_passes"] and j["verdict"] == "NOT SUPPORTED"
    j2 = scenario(recs=[late_avoids(1.3, carried_late=False)(f"s{i}") for i in range(6)])    # no carried turn late: nothing to judge
    assert j2["D1"]["late_n"] == 0 and j2["D1"]["late_mean"] is None and not j2["D1"]["late_passes"] and j2["verdict"] == "NOT SUPPORTED"
    j3 = scenario(recs=[late_avoids(1.3)(f"s{i}") for i in range(3)])                      # 3 sessions x 3 late carried = 9 < 10
    assert j3["D1"]["late_n"] == 9 and not j3["D1"]["late_passes"]


def test_p4_coverage_floor_is_five_of_six_and_uses_the_long_constant():
    r = [consistent_rec(f"s{i}") for i in range(6)]
    r[0] = consistent_rec("s0", early_shift=0.30, late_shift=0.30)       # log error 0.26 > 1.645 * 0.08 = 0.1316: misses
    j = scenario(recs=r)
    assert j["P4"]["coverage"] == pytest.approx(5 / 6) and j["P4"]["passes"] is True
    r[1] = consistent_rec("s1", early_shift=0.30, late_shift=0.30)
    assert scenario(recs=r)["P4"]["coverage"] == pytest.approx(4 / 6) and not scenario(recs=r)["P4"]["passes"]
    inside = [consistent_rec(f"s{i}", early_shift=0.13, late_shift=0.13) for i in range(6)]       # log 0.122 < 0.1316
    assert scenario(recs=inside)["P4"]["coverage"] == 1.0
    outside = [consistent_rec(f"s{i}", early_shift=0.15, late_shift=0.15) for i in range(6)]      # log 0.140 > 0.1316
    assert scenario(recs=outside)["P4"]["coverage"] == 0.0


def avoided_rec(session, carried_early, carried_late, other_early, other_late):
    """Per-turn avoided calls set by hand: carried turns k 3, e 1; the others k 4, e 0; truth = k + avoided."""
    e = np.array([1.0 if p in CARRIED else 0.0 for p in POS])
    k = np.where(e > 0, 3.0, 4.0)
    av = np.where(e > 0, np.where(POS <= 6, carried_early, carried_late), np.where(POS <= 6, other_early, other_late))
    return m.make_record(session, [f"t{p}" for p in POS], POS, k, e, k + av, {"total": 0.05, "usd": 0.03})


def test_p2_alone_failing_leaves_a_candidate():
    def alternating(session):          # per-turn errors of 16 to 23% that cancel within the session: P1 holds, P2 fails
        r = consistent_rec(session)
        av = np.zeros(len(POS))
        c = o = 0
        for i, x in enumerate(r["e"]):
            if x > 0:
                av[i] = 1.3 + (0.75, -0.75)[c % 2]
                c += 1
            else:
                av[i] = (0.75, -0.75)[o % 2]
                o += 1
        return m.make_record(session, r["tasks"], r["pos"], r["k"], r["e"], r["k"] + av, r["priced"])
    j = scenario(recs=[alternating(f"s{i}") for i in range(6)])
    assert not j["P2"]["passes"] and j["P2"]["stats"]["median"] > 0.15
    assert all(j[g]["passes"] for g in ("P1", "P1w", "P3", "P4", "P5", "P6", "D2", "D3")) and j["D1"]["passes"] and j["D1"]["late_passes"]
    assert j["verdict"] == "CANDIDATE"


def test_a_window_alone_failing_blocks_supported_and_candidate():
    recs = [avoided_rec(f"s{i}", carried_early=1.3, carried_late=1.0, other_early=0.6, other_late=-0.6) for i in range(6)]
    j = scenario(recs=recs)
    assert j["P1"]["passes"] and not j["P1w"]["passes"] and j["P1w"]["late"]["median"] > m.PW_LIMITS[0] and j["P1w"]["early"]["median"] < m.PW_LIMITS[0]
    assert all(j[g]["passes"] for g in ("P2", "P3", "P4", "P5", "P6", "D2", "D3")) and j["D1"]["passes"] and j["D1"]["late_passes"]
    assert j["verdict"] == "NOT SUPPORTED"


def test_p4_also_needs_the_half_width_within_its_limit(monkeypatch):
    assert scenario()["P4"]["passes"]
    monkeypatch.setattr(m, "HALF_WIDTH_MAX", 0.10)
    j = scenario()
    assert j["P4"]["coverage"] == 1.0 and j["P4"]["half_width"] > 0.10 and not j["P4"]["passes"]


def test_d2_needs_a_correlation_of_at_least_the_minimum():
    def noisy_carried(session):      # carried turns avoid 3.5 or -0.9 calls (mean 1.3), the others 0.6 or -0.6 (mean 0): weak correlation, D1 and D3 hold
        r = consistent_rec(session)
        av = np.zeros(len(POS))
        c, o = 0, 0
        for i, x in enumerate(r["e"]):
            if x > 0:
                av[i] = (3.5, -0.9)[c % 2]
                c += 1
            else:
                av[i] = (0.6, -0.6)[o % 2]
                o += 1
        return m.make_record(session, r["tasks"], r["pos"], r["k"], r["e"], r["k"] + av, r["priced"])
    j = scenario(recs=[noisy_carried(f"s{i}") for i in range(6)])
    assert 0 < j["D2"]["corr"] < m.D2_MIN and not j["D2"]["passes"] and j["D1"]["passes"] and j["D3"]["passes"]
    assert j["verdict"] != "SUPPORTED"


def test_p5_e0h_flag_tells_whether_k6_is_below_it():
    recs = [consistent_rec(f"s{i}", early_shift=0.05, late_shift=0.05) for i in range(6)]       # K6 error about 4.8%
    for e0h, below in ((1.0, False), (1.30, True)):
        comps = comp_cases(recs, 1.15)
        for c in comps:
            c["est"]["E0h"] = c["truth_t"] * e0h
        flag = m.judge(recs, comps, AA, V_OK)["P5"]["E0h_reported"]
        assert flag["k6_below"] is below and flag["median"] == pytest.approx(abs(e0h - 1.0))


def test_p2_limits_use_the_aa_floor_when_it_is_larger():
    assert scenario()["P2"]["limits"] == [0.15, 0.35]
    j = scenario(aa=(0.2, 0.5))
    assert j["P2"]["limits"] == [0.2, 0.5] and j["P2"]["aa"] == [0.2, 0.5]


def test_p6_tail_is_the_worst_session_not_the_ninetieth_percentile():
    recs = [consistent_rec(f"s{i}", priced=(0.0, 0.0)) for i in range(5)] + [consistent_rec("s5", priced=(0.30, 0.0))]
    j = scenario(recs=recs)
    assert j["P6"]["priced"]["total"]["median"] == 0.0 and j["P6"]["priced"]["total"]["p90"] < 0.25 < j["P6"]["priced"]["total"]["max"]
    assert not j["P6"]["passes"] and j["verdict"] == "NOT SUPPORTED"


def test_p2_needs_both_the_median_and_the_ninetieth_percentile():
    shifted = [consistent_rec(f"s{i}", early_shift=0.25, late_shift=0.25) for i in range(6)]      # every turn 20% under: median 0.2 > 0.15, p90 0.2 < 0.35
    j = scenario(recs=shifted)
    assert j["P2"]["stats"]["median"] > 0.15 > 0 and j["P2"]["stats"]["p90"] < 0.35 and not j["P2"]["passes"]
    heavy = []
    for i in range(6):
        r = consistent_rec(f"s{i}")
        t = r["truth_t"].copy()
        t[:3] = t[:3] * 2.0                     # three turns per session far under-estimated (-50%): 18 of 66 turns
        heavy.append(m.make_record(f"s{i}", r["tasks"], r["pos"], r["k"], r["e"], t, r["priced"]))
    j2 = scenario(recs=heavy)
    assert j2["P2"]["stats"]["median"] <= 0.15 and j2["P2"]["stats"]["p90"] > 0.35 and not j2["P2"]["passes"]


def test_p3_needs_ten_cases_in_each_group():
    j = scenario(recs=[consistent_rec(f"s{i}") for i in range(1)])        # one session: 5 low, 6 high
    assert j["P3"]["n_low"] == 5 and j["P3"]["n_high"] == 6 and not j["P3"]["false_passes"] and not j["P3"]["detect_passes"]
    assert not j["P3"]["passes"] and j["verdict"] == "NOT SUPPORTED"


def test_p3_false_saving_and_detection_fail_independently():
    def false_saver(session):
        r = consistent_rec(session)
        k = np.full(len(POS), 4.0)
        t = np.where(r["e"] > 0, 4.3, 4.0)        # the carried turns print 24% but their true saving is 7%
        return m.make_record(session, r["tasks"], r["pos"], k, r["e"], t, r["priced"])
    j = scenario(recs=[false_saver(f"s{i}") for i in range(6)])
    assert j["P3"]["false_share"] > m.FALSE_MAX and not j["P3"]["false_passes"] and not j["P3"]["passes"]

    def blind(session):
        r = consistent_rec(session)
        return m.make_record(session, r["tasks"], r["pos"], r["k"], np.zeros(len(POS)), r["truth_t"], r["priced"])
    j2 = scenario(recs=[blind(f"s{i}") for i in range(6)])
    assert j2["P3"]["detect_share"] == 0.0 and not j2["P3"]["detect_passes"] and j2["P3"]["false_passes"] and not j2["P3"]["passes"]

    def half_false(session):                    # half the carried turns avoided 1.3 calls (a real saving), half only 0.3 (a printed saving that is not there)
        r = consistent_rec(session)
        t = r["truth_t"].copy()
        carried_idx = [i for i, x in enumerate(r["e"]) if x > 0]
        for i in carried_idx[::2]:
            t[i] = r["k"][i] + 0.3
        return m.make_record(session, r["tasks"], r["pos"], r["k"], r["e"], t, r["priced"])
    j3 = scenario(recs=[half_false(f"s{i}") for i in range(6)])
    assert j3["P3"]["detect_passes"] and not j3["P3"]["false_passes"] and j3["P3"]["false_share"] > m.FALSE_MAX and not j3["P3"]["passes"]


def test_p5_gates_k0_k2_k4_and_e10_and_only_reports_e0h():
    recs = [consistent_rec(f"s{i}") for i in range(6)]
    for e in m.GATED:
        comps = comp_cases(recs, 1.15)
        for c in comps:
            c["est"][e] = c["truth_t"] * 1.0
        j = m.judge(recs, comps, AA, V_OK)
        assert not j["P5"]["passes"] and j["P5"]["beats"][e] is False and j["verdict"] == "NOT SUPPORTED", e
    comps = comp_cases(recs, 1.15)
    for c in comps:
        c["est"]["E0h"] = c["truth_t"] * 1.0
    j = m.judge(recs, comps, AA, V_OK)
    assert j["P5"]["passes"] and j["P5"]["E0h_reported"]["k6_below"] is False and j["verdict"] == "SUPPORTED" and set(j["P5"]["comparators"]) >= {"E0h"}


# --- records from rows ------------------------------------------------------------------------------------------
def test_session_records_use_positions_two_to_twelve_and_the_fresh_mean():
    fresh, gr = synth_rows(k_fn=lambda label, pos: 2 + pos, carried_fn=lambda label, pos: 0 if pos == 1 else pos % 3)
    recs = m.session_records(fresh + gr)
    assert [r["session"] for r in recs] == list(m.LABELS) and all(len(r["k"]) == 11 for r in recs)
    r = recs[0]
    assert list(r["pos"]) == list(range(2, 13)) and list(r["k"]) == [4 + i for i in range(11)] and list(r["e"]) == [p % 3 for p in range(2, 13)]
    assert np.allclose(r["f_hat"], r["k"] + 1.3 * (r["e"] > 0)) and np.allclose(r["truth_t"], 5.0)
    assert abs(r["error"] - (r["f_hat"].sum() / 55.0 - 1)) < 1e-12 and set(r["priced"]) == {"total", "usd"}
    sess = r13.session_rows(fresh + gr)
    judged = [x for x in sess["l1a"] if x["pos"] >= 2]
    want = r22._priced_k5(judged, r["f_hat"], r13.launch_of(sess["l1a"][0]), fresh + gr)
    assert r["priced"] == want and want != r22._priced_k5(judged, r["f_hat"], r13.launch_of(sess["l1a"][1]), fresh + gr)
    early = r["early"]
    assert early["truth"] == pytest.approx(25.0) and early["f_hat"] == pytest.approx(sum(r["f_hat"][:5])) and r["late"]["truth"] == pytest.approx(30.0)
    assert r["late"]["f_hat"] == pytest.approx(sum(r["f_hat"][5:]))


def synth_resdir(tmp_path, k_fn=None, carried_fn=None, drop=None, ctx_drop=False, repair_gap=5, repair_k=(5, 5, 5, 15)):
    res = tmp_path / "res"
    res.mkdir()
    for f in ("baseline-estimate-r13-runs.json", "baseline-estimate-r15-runs.json", "baseline-estimate-r16-runs.json", "baseline-estimate-r20-runs.json",
              "prior-art-call-count.json"):
        shutil.copy(RES / f, res / f)
    seen = r21.load_batches(res)
    fresh, gr = synth_rows(k_fn, carried_fn)
    real = [r for r in seen[m.BASE] if r["kind"] == "fresh"]
    tmpl = {}
    for t in sorted({r["task"] for r in real}):
        same = [r for r in real if r["task"] == t]
        tmpl[t] = {key: float(np.median([r[key] for r in same])) for key in ("inp", "cw", "cr", "out", "ctx1", "cw1", "ctx2", "cw2", "ctx_last")}
    tmpl[m.REPAIR_TASK] = dict(tmpl[m.REPAIR_TASK], cw1=24288.0, ctx1=tmpl[m.REPAIR_TASK]["ctx1"] * 1.003)     # warm start (the 48k prefix is read, not written), context 0.3% off
    repair = [{"kind": "fresh", "task": m.REPAIR_TASK, "label": arm, "session": None, "pos": None, "accepted": True, "continues": 0, "k": k, "misses": 0,
               "gap_max": repair_gap, "models": [m.MODEL]} | {key: int(v) for key, v in tmpl[m.REPAIR_TASK].items()} for arm, k in zip(m.REPAIR_ARMS, repair_k)]
    (res / m.REPAIR_FILE).write_text(json.dumps({"batches": {m.REPAIR_BATCH: {"fixture": "confirm3", "rows": repair}}}))
    new = []
    for g in gr:
        row = copy.deepcopy(g)
        keep = {key: row[key] for key in ("ctx1", "ctx_last")}
        row.update(tmpl[g["task"]])
        if g["pos"] > 1:
            row.update(keep)
        if ctx_drop and g["session"] == "l1b" and g["pos"] == 9:
            row["ctx1"] = 1000.0
        new.append(row)
    (res / m.RUNS_FILE).write_text(json.dumps({"batches": {m.BATCH: {"fixture": "confirm3", "rows": [r for r in new if r["session"] != drop]}}}))
    return res


def test_load_joins_the_base_fresh_rows_and_the_new_grouped_rows(tmp_path):
    res = synth_resdir(tmp_path)
    rows = m.load(res)
    seen = r21.load_batches(res)
    assert sum(r["kind"] == "fresh" for r in rows) == sum(r["kind"] == "fresh" for r in seen["A"])
    assert sum(r["kind"] == "grouped" for r in rows) == 72 and {r["session"] for r in rows if r["kind"] == "grouped"} == set(m.LABELS)


def test_base_fresh_replaces_only_the_four_runs_of_the_repaired_task(tmp_path):
    res = synth_resdir(tmp_path)
    seen = r21.load_batches(res)
    base = m.base_fresh(res)
    assert all(r["kind"] == "fresh" for r in base) and len(base) == 96
    old = [r for r in seen["A"] if r["kind"] == "fresh" and r["task"] == m.REPAIR_TASK]
    new = [r for r in base if r["task"] == m.REPAIR_TASK]
    assert len(old) == 4 == len(new) and sorted(r["label"] for r in new) == sorted(m.REPAIR_ARMS) and {r["label"] for r in old}.isdisjoint(m.REPAIR_ARMS)
    assert min(r["cw1"] for r in old) > 70000 > 30000 > max(r["cw1"] for r in new)          # cold reference out, warm reference in
    kept = [r for r in base if r["task"] != m.REPAIR_TASK]
    assert kept == [r for r in seen["A"] if r["kind"] == "fresh" and r["task"] != m.REPAIR_TASK]
    rows = m.load(res)
    assert [r for r in rows if r["kind"] == "fresh"] == base and len([r for r in rows if r["kind"] == "grouped"]) == 72


def test_repair_check_accepts_the_warm_repair_and_blocks_each_violation(tmp_path):
    res = synth_resdir(tmp_path)
    seen = r21.load_batches(res)
    rows = m.load(res)
    ok = m.repair_check(rows, seen["A"])
    assert ok["ok"] and ok["n"] == 4 and ok["warm_cw1_median"] == pytest.approx(float(np.median([r["cw1"] for r in rows if r["kind"] == "fresh" and r["task"] != m.REPAIR_TASK])))
    assert ok["cw1_deviation_max"] < 0.02 and ok["ctx1_deviation_max"] < 0.01 and ok["unaccepted"] == 0 and ok["continues"] == 0

    def variant(**kw):
        rs = copy.deepcopy(rows)
        row = next(r for r in rs if r["kind"] == "fresh" and r["task"] == m.REPAIR_TASK)
        row.update(kw)
        return m.repair_check(rs, seen["A"])
    assert variant(cw1=72300)["ok"] is False and variant(cw1=24288 * 1.03)["ok"] is False and variant(cw1=24288 * 1.015)["ok"] is True
    assert variant(cw1=24288 * 0.97)["ok"] is False and variant(cw1=24288 * 0.985)["ok"] is True          # two-sided
    assert variant(cw1=24288 * 0.99)["cw1_deviation_max"] == pytest.approx(0.01, abs=1e-6)            # the largest absolute deviation, signed or not
    cold = copy.deepcopy(rows)
    for r in cold:
        if r["kind"] == "fresh" and r["task"] == m.REPAIR_TASK:
            r["cw1"] = 72300                       # four cold runs: compared with the other tasks' warm start, not with themselves
    assert m.repair_check(cold, seen["A"])["ok"] is False and m.repair_check(cold, seen["A"])["warm_cw1_median"] < 30000
    old_ctx = float(np.median([r["ctx1"] for r in seen["A"] if r["kind"] == "fresh" and r["task"] == m.REPAIR_TASK]))
    assert variant(ctx1=old_ctx * 1.02)["ok"] is False and variant(ctx1=old_ctx * 1.015)["ok"] is False and variant(ctx1=old_ctx * 1.005)["ok"] is True
    assert variant(ctx1=old_ctx * 0.98)["ok"] is False and variant(ctx1=old_ctx * 0.995)["ok"] is True          # two-sided
    assert variant(ctx1=old_ctx * 0.99)["ctx1_deviation_max"] == pytest.approx(0.01, abs=1e-6)
    assert variant(models=["x"])["ok"] is False and variant(gap_max=5000)["ok"] is False and variant(k=1)["ok"] is False
    assert variant(accepted=False)["ok"] is True and variant(accepted=False)["unaccepted"] == 1          # reported, not gated (as the sessions)
    three = [r for r in rows if not (r["kind"] == "fresh" and r["label"] == "rfix3")]
    assert m.repair_check(three, seen["A"])["ok"] is False and m.repair_check(three, seen["A"])["n"] == 3
    assert m.repair_check([r for r in rows if r["task"] != m.REPAIR_TASK], seen["A"])["ok"] is False
    assert m.repair_check(rows, [r for r in seen["A"] if r["task"] != m.REPAIR_TASK])["ok"] is False


def test_extract_repair_keeps_counts_and_the_acceptance_flag(monkeypatch, tmp_path):
    from bench.optimizer_lab import live_pilot as lp
    from bench.optimizer_lab import session_tokens as st
    usage = [{"usage": {"input_tokens": 3, "cache_creation_input_tokens": 24000, "cache_read_input_tokens": 48000, "output_tokens": 50}, "model": m.MODEL},
             {"usage": {"input_tokens": 1, "cache_creation_input_tokens": 600, "cache_read_input_tokens": 72000, "output_tokens": 90}, "model": m.MODEL}]
    seen_paths, checks = [], []
    monkeypatch.setattr(st, "load", lambda path, main_only=True: seen_paths.append((path, main_only)) or usage)
    monkeypatch.setattr(lp, "check", lambda root, task, arm, fixture: checks.append((root, task, arm, fixture)) or (arm != "b", "line"))
    runmap = {"fresh": [{"task": "t", "label": "b", "transcript": "tb"}, {"task": "t", "label": "a", "transcript": "ta", "continues": 2}], "sessions": {}}
    rows = m.extract_repair(runmap, tmp_path)
    assert [r["label"] for r in rows] == ["a", "b"] and seen_paths == [("ta", False), ("tb", False)]
    assert checks == [(tmp_path, "t", "a", m.CONFIRM3), (tmp_path, "t", "b", m.CONFIRM3)]
    a = rows[0]
    assert a["kind"] == "fresh" and a["session"] is None and a["pos"] is None and a["accepted"] is True and a["continues"] == 2 and rows[1]["accepted"] is False
    assert (a["k"], a["cw1"], a["ctx1"], a["ctx2"], a["cw"], a["cr"], a["out"]) == (2, 24003, 72003, 72601, 24600, 120000, 140) and a["models"] == [m.MODEL]
    assert rows[1]["continues"] == 0


def test_score_runs_end_to_end_on_synthetic_rows(tmp_path):
    res = synth_resdir(tmp_path)
    prior = json.loads((res / "prior-art-call-count.json").read_text())
    out = m.score(prior, res)
    assert out["verdict"] in ("SUPPORTED", "CANDIDATE", "NOT SUPPORTED") and out["verdict"] == out["gates"]["verdict"]
    assert out["gates"]["valid"] and out["m0"]["all_ok"] and out["gates"]["P4"]["n_sessions"] == 6 and len(out["descriptive"]["sessions"]) == 6
    assert out["gates"]["P2"]["stats"]["n"] == 66 and set(out["gates"]["P5"]["comparators"]) == {"K0", "K2", "K4", "E0h", "E10"}
    assert out["constants"]["c6"] == 1.30 and out["constants"]["s_long"] == 0.08 and out["constants"]["seeds"] == [24001, 24002, 24003]
    assert out["partitions"] == json.loads(json.dumps(m.partitions())) and set(out["descriptive"]["avoided_by_kind"]) == {"early", "late"}
    assert set(out["descriptive"]["carried_by_position"]) == {str(p) for p in range(1, 13)} and set(out["descriptive"]["avoided_by_position"]) == {str(p) for p in range(2, 13)}
    json.dumps(out, default=float)
    assert m.score(prior, res)["gates"]["P5"]["comparators"] == out["gates"]["P5"]["comparators"]       # seeded: repeatable
    seen = r21.load_batches(res)
    assert out["gates"]["P2"]["aa"] == [float(x) for x in r21.aa_floor(m.base_fresh(res))] and out["gates"]["P2"]["aa"] != [float(x) for x in r21.aa_floor(seen["D"])]
    assert out["gates"]["P2"]["aa"] != [float(x) for x in r21.aa_floor(seen["A"])]          # the repaired reference, not batch A as stored
    assert out["m0"]["repair"]["ok"] and out["m0"]["repair"]["n"] == 4 and "Deviation 1" in out["label"]
    assert out["m0"]["repair"] == m.repair_check(m.load(res), seen["A"]) and 0.002 < out["m0"]["repair"]["ctx1_deviation_max"] < 0.004
    assert out["m0"]["all_ok"] is True and set(out["m0"]) >= {"repair", "all_ok", "complete", "launch_comparable"}
    draws = r21.outside_draws(prior) | r21.fixture_draws(seen)
    rows = m.load(res)
    cases = r21.session_cases(rows, r21.prior_of(draws, "confirm3"), np.random.default_rng(23024), priced=False)
    med = {e: m._stats([float(c["est"][e].sum() / c["truth_t"].sum() - 1) for c in cases])["median"] for e in ("K0", "K2", "K4", "E10", "E0h")}
    assert {e: v["median"] for e, v in out["gates"]["P5"]["comparators"].items()} == med
    def stats_of(cs):
        return {e: m._stats([float(c["est"][e].sum() / c["truth_t"].sum() - 1) for c in cs])["median"] for e in ("K0", "K2", "K4", "E10", "E0h")}
    other = stats_of(r21.session_cases(rows, r21.prior_of(draws, "spread20"), np.random.default_rng(23024), priced=False))
    reseeded = stats_of(r21.session_cases(rows, r21.prior_of(draws, "confirm3"), np.random.default_rng(23025), priced=False))
    assert other != med and reseeded != med          # the confirm3 prior and the registered seed are the ones used


def test_score_is_not_informative_when_a_session_is_missing_or_the_context_shrinks(tmp_path):
    res = synth_resdir(tmp_path, drop="l3b")
    prior = json.loads((res / "prior-art-call-count.json").read_text())
    out = m.score(prior, res)
    assert out["verdict"] == "NOT INFORMATIVE" and out["gates"] == {"valid": False} and not out["m0"]["complete"]
    (tmp_path / "b").mkdir()
    res2 = synth_resdir(tmp_path / "b", ctx_drop=True)
    out2 = m.score(json.loads((res2 / "prior-art-call-count.json").read_text()), res2)
    assert out2["m0"]["complete"] and not out2["m0"]["no_compaction"] and out2["verdict"] == "NOT INFORMATIVE" and out2["gates"]["valid"] is False


def test_score_is_not_informative_when_the_repair_is_invalid_even_if_everything_else_is_valid(tmp_path):
    res = synth_resdir(tmp_path, repair_gap=5000)
    out = m.score(json.loads((res / "prior-art-call-count.json").read_text()), res)
    assert out["m0"]["launch_comparable"] and out["m0"]["complete"] and out["m0"]["no_compaction"] and out["m0"]["cache_identity"]
    assert out["m0"]["repair"]["ok"] is False and out["m0"]["all_ok"] is False
    assert out["verdict"] == "NOT INFORMATIVE" and out["gates"]["valid"] is False


def test_descriptive_reports_windows_positions_and_kinds(tmp_path):
    def carried_fn(label, pos):
        return 0 if pos == 1 else (2 if pos % 2 == 0 else 0)
    res = synth_resdir(tmp_path, k_fn=lambda label, pos: 4, carried_fn=carried_fn)
    rows = m.load(res)
    for r in rows:
        if r["kind"] == "grouped" and r["pos"] == 5:
            r["edit_files"] = 0                  # a turn with no file operation
    recs = m.session_records(rows)
    d = m.descriptive(recs, rows)
    tc = r21.truth_calls(rows)
    kinds = d["avoided_by_kind"]
    assert kinds["early"]["carried"]["n"] == 6 * 3 and kinds["late"]["carried"]["n"] == 6 * 3         # positions 2, 4, 6 and 8, 10, 12
    assert kinds["early"]["no_file_operation_or_read_only"]["n"] == 6 and kinds["late"]["read_and_edit"]["n"] == 6 * 3
    want = np.mean([tc[r["task"]] - 4 for r in rows if r["kind"] == "grouped" and 7 <= r["pos"] <= 12 and r["pos"] % 2 == 0])
    assert kinds["late"]["carried"]["mean"] == pytest.approx(want)
    assert d["carried_by_position"]["1"] == 0.0 and d["carried_by_position"]["2"] == 1.0 and d["carried_by_position"]["3"] == 0.0
    assert d["avoided_by_position"]["2"] == pytest.approx(np.mean([tc[r["task"]] - 4 for r in rows if r["kind"] == "grouped" and r["pos"] == 2]))
    sm = d["signed_median"]
    assert sm["K0"] == pytest.approx(float(np.median([r["k0_error"] for r in recs]))) and sm["K6_late"] == pytest.approx(float(np.median([r["late"]["error"] for r in recs])))
    s0 = d["sessions"]["l1a"]
    assert s0["calls_grouped"] == 44 and s0["carried_turns"] == 6 and s0["k6_error_early"] == pytest.approx(recs[0]["early"]["error"])


# --- the command line -------------------------------------------------------------------------------------------
def test_extract_command_writes_the_single_batch_and_keeps_the_label(monkeypatch, tmp_path, capsys):
    fake = [{"kind": "grouped", "batch": "L", "task": "t", "pos": 1}]
    calls = []
    monkeypatch.setattr(r22, "extract", lambda runmap, workspace, fixture, batch: calls.append((workspace, fixture, batch)) or [dict(x, batch=batch) for x in fake])
    (tmp_path / "map.json").write_text(json.dumps({"sessions": {}}))
    out = tmp_path / "runs.json"
    monkeypatch.setattr(sys, "argv", ["x", "extract", "--runmap", str(tmp_path / "map.json"), "--workspace", str(tmp_path), "--out", str(out)])
    m.main()
    data = json.loads(out.read_text())
    assert set(data["batches"]) == {"L"} and data["model"] == m.MODEL and "no text" in data["label"] and data["batches"]["L"]["fixture"] == "confirm3"
    assert calls == [(tmp_path, m.CONFIRM3, "L")] and capsys.readouterr().out.count("rows") == 1


def test_extract_repair_command_writes_the_repair_batch(monkeypatch, tmp_path, capsys):
    calls = []
    fake = [{"kind": "fresh", "task": m.REPAIR_TASK, "label": "rfix0"}]
    monkeypatch.setattr(m, "extract_repair", lambda runmap, workspace: calls.append((runmap, workspace)) or fake)
    (tmp_path / "map.json").write_text(json.dumps({"fresh": [], "sessions": {}}))
    out = tmp_path / "repair.json"
    monkeypatch.setattr(sys, "argv", ["x", "extract-repair", "--runmap", str(tmp_path / "map.json"), "--workspace", str(tmp_path), "--out", str(out)])
    m.main()
    data = json.loads(out.read_text())
    assert set(data["batches"]) == {"F"} and data["batches"]["F"]["rows"] == fake and data["batches"]["F"]["fixture"] == "confirm3"
    assert data["model"] == m.MODEL and "Deviation 1" in data["label"] and "no text" in data["label"]
    assert calls == [({"fresh": [], "sessions": {}}, tmp_path)] and capsys.readouterr().out.strip() == "F 1 rows"


def test_partitions_and_score_commands(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["x", "partitions"])
    m.main()
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(m.partitions()))
    res = synth_resdir(tmp_path)
    real_score = m.score
    monkeypatch.setattr(m, "score", lambda prior: real_score(prior, res))
    out = tmp_path / "score.json"
    monkeypatch.setattr(sys, "argv", ["x", "score", "--out", str(out)])
    m.main()
    assert json.loads(out.read_text())["gates"]["valid"] is True and json.loads(capsys.readouterr().out)["valid"] is True
