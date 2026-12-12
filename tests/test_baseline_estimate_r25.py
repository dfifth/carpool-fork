"""Tests for the round-25 module (`baseline_estimate_r25`, addendum Z): frozen K6 on whole real packages. The registered constants and partitions, the
stage-1 stop rule, the validity checks, the gates and the verdict on constructed records, extraction on synthetic transcripts, an end-to-end scoring run
on synthetic rows, and the command line."""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r19 as r19
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import baseline_estimate_r23 as r23
from bench.optimizer_lab import baseline_estimate_r25 as m
from bench.optimizer_lab import live_r25 as l25

RES = Path("bench/optimizer_lab/results")
EXP = m.partitions()
TASKS = sorted(l25.tasks())


# --- constants and the estimator ----------------------------------------------------------------------------------
def test_constants_are_the_registered_ones():
    assert (m.C6, m.S_SESSION, m.Z90, m.SEED, m.N_POS, m.N_TASKS) == (1.30, 0.10, 1.645, 25025, 6, 18)
    assert m.P1_LIMITS == (0.10, 0.25) and m.P2_BASE == (0.15, 0.35) and m.COVER_MIN == pytest.approx(5 / 6)
    assert (r23.SAVE_PRINT, r23.SAVE_HIGH, r23.FALSE_MAX, r23.DETECT_MIN, r23.MIN_CASES) == (0.15, 0.25, 0.10, 0.60, 10)
    assert m.HALF_WIDTH_MAX == 0.25 and m.P6_LIMITS == {"total": (0.15, 0.25), "usd": (0.12, 0.25)}
    assert m.GATED == ("K0", "K2", "K4", "E10") and m.C6 == r23.C6 and m.MODEL == "claude-sonnet-5-5"
    assert (m.MAX_UNACCEPTED, m.STAGE1_MIN_ACCEPTED, m.STAGE1_MAX_USD, m.SPEND_CAP, m.CONTINUITY_MIN) == (2, 16, 13.0, 34.0, 0.98)
    assert (m.RUNS_FILE, m.FRESH_BATCHES, m.SESSION_BATCH, m.FIXTURE_NAME) == ("baseline-estimate-r25-runs.json", ("F1", "F2"), "S", "pkgs25")
    assert m.LABELS == ("p1a", "p1b", "p2a", "p2b", "p3a", "p3b") and (m.D1_RANGE, m.D2_MIN, m.D3_RANGE) == ((1.0, 1.6), 0.4, (-0.6, 0.6))


def test_k6_is_round_23s_estimator():
    k, e = np.array([3.0, 4.0, 5.0]), np.array([1.0, 0.0, 2.0])
    assert np.array_equal(m.k6(k, e), r23.k6(k, e)) and np.array_equal(m.k6(k, e), np.array([4.3, 4.0, 6.3]))


def test_partitions_are_the_registered_orders_of_each_packages_six_tasks():
    assert m.partitions() == l25.partitions() == EXP and list(EXP) == list(m.LABELS)
    assert len(TASKS) == 18 and all(len(v) == 6 == len(set(v)) for v in EXP.values())
    for pkg, a, b in (("joblib", "p1a", "p1b"), ("jsonschema", "p2a", "p2b"), ("mpmath", "p3a", "p3b")):
        names = sorted(t for t, s in l25.tasks().items() if s["package"] == pkg)
        assert len(names) == 6 and sorted(EXP[a]) == names == sorted(EXP[b]) and EXP[a] != EXP[b] and EXP[a][0] != EXP[b][0]
    assert sorted(t for v in EXP.values() for t in v) == sorted(TASKS * 2)


# --- synthetic rows -----------------------------------------------------------------------------------------------
BASE = {"inp": 100, "cw": 24000, "cr": 60000, "out": 900, "ctx1": 72300, "cw1": 24300, "ctx2": 87000, "cw2": 500, "ctx_last": 90000,
        "misses": 0, "gap_max": 5, "models": [m.MODEL], "accepted": True, "continues": 0}


def synth_rows(k_fn=None, carried_fn=None, fresh_k=None):
    fk = fresh_k or (lambda t, rep: 4 + (TASKS.index(t) + rep) % 3)       # 4, 5 or 6 calls, so the within-task variance is not zero
    fresh = [{"kind": "fresh", "batch": b, "task": t, "label": f"f{rep + 1}", "session": None, "pos": None, "k": fk(t, rep)} | BASE
             for t in TASKS for rep, b in enumerate(("F1", "F2"))]
    grouped = []
    for label, order in EXP.items():
        for pos, t in enumerate(order, 1):
            k = k_fn(label, pos) if k_fn else 4
            c = carried_fn(label, pos) if carried_fn else (0 if pos == 1 else 1)
            ctx = {"ctx1": 72300, "ctx_last": 91000} if pos == 1 else {"ctx1": 91000 + 1000 * pos, "ctx_last": 90000 + 1000 * pos}
            grouped.append({"kind": "grouped", "batch": "S", "task": t, "label": f"session-{label}", "session": label, "pos": pos, "k": k, "carried": c,
                            "edit_files": 1, "edit_noread": c, "read_files": 0} | dict(BASE, **ctx))
    return fresh, grouped


def all_rows(**kw):
    fresh, grouped = synth_rows(**kw)
    return fresh + grouped


def synth_resdir(tmp_path, rows=None, drop_batch=None):
    res = tmp_path / "res"
    res.mkdir()
    for f in list(r21.BATCHES.values()) + ["prior-art-call-count.json"]:
        shutil.copy(RES / f, res / f)
    rows = rows or all_rows()
    batches = {"F1": [r for r in rows if r.get("batch") == "F1"], "F2": [r for r in rows if r.get("batch") == "F2"],
               "S": [r for r in rows if r["kind"] == "grouped"]}
    batches.pop(drop_batch, None)
    (res / m.RUNS_FILE).write_text(json.dumps({"batches": {b: {"fixture": "pkgs25", "rows": v} for b, v in batches.items()}}))
    return res


# --- M0 ---------------------------------------------------------------------------------------------------------
def test_m0_accepts_the_registered_batch():
    v = m.m0(all_rows(), EXP)
    assert v["all_ok"] is True and v["complete"] and v["fresh_complete"] and v["launch_comparable"] and v["cache_identity"] and v["no_compaction"]
    assert v["unaccepted_judged"] == 0 and v["unaccepted_fresh"] == 0 and v["continues"] == 0 and v["cache_miss_calls"] == 0
    assert v["launch_deviation_max"] == {"ctx1": 0.0, "cw1": 0.0, "ctx2": 0.0} and v["continuity_min"] > 0.98


def mutated(fn):
    rows = copy.deepcopy(all_rows())
    fn(rows)
    return m.m0(rows, EXP)


def test_m0_rejects_an_incomplete_or_wrong_fresh_set():
    v = mutated(lambda rows: rows.remove(next(r for r in rows if r["kind"] == "fresh" and r["task"] == TASKS[0] and r["batch"] == "F2")))
    assert v["fresh_complete"] is False and v["all_ok"] is False and v["launch_comparable"] is False
    extra = mutated(lambda rows: rows.append(dict(next(r for r in rows if r["kind"] == "fresh"), label="f3", batch="F2")))
    assert extra["fresh_complete"] is False and extra["all_ok"] is False
    wrong = mutated(lambda rows: next(r for r in rows if r["kind"] == "fresh").update(models=["other"]))
    assert wrong["fresh_complete"] is False and wrong["all_ok"] is False
    one_call = mutated(lambda rows: next(r for r in rows if r["kind"] == "fresh").update(k=1))
    assert one_call["fresh_complete"] is False and one_call["all_ok"] is False
    missing_task = [r for r in all_rows() if not (r["kind"] == "fresh" and r["task"] == TASKS[3])]
    assert m.m0(missing_task, EXP)["fresh_complete"] is False


def test_m0_rejects_sessions_out_of_order_missing_wrong_model_or_with_one_call():
    def swap(rows):
        a = next(r for r in rows if r["session"] == "p2a" and r["pos"] == 2)
        b = next(r for r in rows if r["session"] == "p2a" and r["pos"] == 3)
        a["task"], b["task"] = b["task"], a["task"]
    assert mutated(swap)["complete"] is False
    assert m.m0([r for r in all_rows() if r.get("session") != "p3b"], EXP)["complete"] is False
    assert m.m0([r for r in all_rows() if not (r.get("session") == "p1a" and r.get("pos") == 4)], EXP)["complete"] is False
    assert mutated(lambda rows: next(r for r in rows if r.get("session") == "p1a").update(models=["x"]))["complete"] is False
    assert mutated(lambda rows: next(r for r in rows if r.get("session") == "p1a" and r["pos"] == 2).update(k=1))["complete"] is False
    v = mutated(lambda rows: rows.append(dict(next(r for r in rows if r.get("session") == "p1a"), session="p9z")))
    assert v["complete"] is False and v["all_ok"] is False


def test_m0_treats_a_label_ending_in_r_as_the_rerun_of_that_session():
    rows = copy.deepcopy(all_rows())
    for r in rows:
        if r.get("session") == "p2b":
            r["session"], r["label"] = "p2br", "session-p2br"
    v = m.m0(rows, EXP)
    assert v["complete"] is True and v["all_ok"] is True
    both = copy.deepcopy(rows) + [dict(r, session="p2b") for r in rows if r.get("session") == "p2br"]
    assert m.m0(both, EXP)["complete"] is False


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("key,tol", [("ctx1", r19.CTX1_TOL), ("cw1", r19.CW1_TOL), ("ctx2", r19.CTX2_TOL)])
def test_m0_launch_check_uses_the_registered_tolerances_in_both_directions(key, tol, sign):
    def shift(factor):
        return mutated(lambda rows: next(r for r in rows if r.get("session") == "p1b" and r["pos"] == 1).update({key: BASE[key] * (1 + sign * factor)}))
    inside, outside = shift(tol * 0.5), shift(tol * 1.5)
    assert inside["launch_comparable"] is True and inside["all_ok"] is True
    assert outside["launch_comparable"] is False and outside["all_ok"] is False
    assert outside["launch_deviation_max"][key] == pytest.approx(tol * 1.5, abs=1e-5)


def test_m0_launch_reference_is_the_median_of_the_tasks_fresh_runs():
    rows = copy.deepcopy(all_rows())
    task = EXP["p2a"][0]
    for r, ctx1 in zip([r for r in rows if r["kind"] == "fresh" and r["task"] == task], (72300, 74500)):
        r["ctx1"] = ctx1                                              # the median is 73400, the larger run is 1.5% above it
    first = next(r for r in rows if r.get("session") == "p2a" and r["pos"] == 1)
    first["ctx1"] = 73400
    v = m.m0(rows, EXP)
    assert v["launch_comparable"] is True and v["launch_deviation_max"]["ctx1"] == 0.0
    first["ctx1"] = 74500
    assert m.m0(rows, EXP)["launch_comparable"] is False


def test_m0_cache_gap_and_compaction():
    assert mutated(lambda rows: next(r for r in rows if r.get("session") == "p3a" and r["pos"] == 3).update(gap_max=1000))["cache_identity"] is True
    over = mutated(lambda rows: next(r for r in rows if r.get("session") == "p3a" and r["pos"] == 3).update(gap_max=1001))
    assert over["cache_identity"] is False and over["all_ok"] is False
    fresh_gap = mutated(lambda rows: next(r for r in rows if r["kind"] == "fresh").update(gap_max=50000))
    assert fresh_gap["cache_identity"] is True          # the registered check covers the sessions' calls
    ok = mutated(lambda rows: next(r for r in rows if r.get("session") == "p1a" and r["pos"] == 4).update(ctx1=0.99 * 93000 + 1000 + 1))
    assert ok["no_compaction"] is True
    shrunk = mutated(lambda rows: next(r for r in rows if r.get("session") == "p1a" and r["pos"] == 4).update(ctx1=1000.0))
    assert shrunk["no_compaction"] is False and shrunk["all_ok"] is False and shrunk["continuity_min"] < 0.98


def test_m0_allows_two_unaccepted_judged_turns_and_ignores_the_first_turn():
    def reject(n, pos=2):
        def f(rows):
            for r in [x for x in rows if x.get("session") == "p1a" and x["pos"] >= pos][:n]:
                r["accepted"] = False
        return f
    assert mutated(reject(2))["unaccepted_judged"] == 2 and mutated(reject(2))["all_ok"] is True
    assert mutated(reject(3))["unaccepted_judged"] == 3 and mutated(reject(3))["all_ok"] is False
    first = mutated(lambda rows: next(r for r in rows if r.get("session") == "p1a" and r["pos"] == 1).update(accepted=False))
    assert first["unaccepted_judged"] == 0 and first["all_ok"] is True
    fresh = mutated(lambda rows: next(r for r in rows if r["kind"] == "fresh").update(accepted=False))
    assert fresh["unaccepted_fresh"] == 1 and fresh["all_ok"] is True


# --- the stage 1 stop rule ----------------------------------------------------------------------------------------
def stage1_rows(accepted=18, usd_scale=1.0):
    rows = [r for r in all_rows() if r["kind"] == "fresh" and r["batch"] == "F1"]
    for i, r in enumerate(rows):
        r["accepted"] = i < accepted
        r["cr"] = int(r["cr"] * usd_scale)
    return rows


def test_stage1_check_boundaries():
    rows = stage1_rows()
    s = m.stage1_check(rows)
    assert s["continue"] is True and s["runs"] == 18 and s["accepted"] == 18 and s["min_accepted"] == 16 and s["max_usd"] == 13.0
    assert s["usd"] == pytest.approx(sum(r13.usd_of(r["inp"] + r["cw"], r["cr"], r["out"]) for r in rows))
    assert m.stage1_check(stage1_rows(accepted=16))["continue"] is True
    assert m.stage1_check(stage1_rows(accepted=15))["continue"] is False
    inflate = copy.deepcopy(rows)
    for r in inflate:
        r["out"] = int(r["out"] * 200)
    assert m.stage1_check(inflate)["usd"] > 13.0 and m.stage1_check(inflate)["continue"] is False
    just_under = copy.deepcopy(rows)
    for r in just_under:
        r["out"] = int(r["out"] * 100)
    assert 0 < m.stage1_check(just_under)["usd"] - 13.0 < 40 and m.stage1_check(just_under)["continue"] == (m.stage1_check(just_under)["usd"] <= 13.0)
    assert m.stage1_check(rows[:17])["continue"] is False                        # a missing run
    twice = rows[:17] + [dict(rows[0], label="f1b")]
    assert m.stage1_check(twice)["continue"] is False                            # 18 runs but only 17 tasks


# --- the records ----------------------------------------------------------------------------------------------------
def test_session_records_are_positions_2_to_6_with_the_mean_of_the_two_runs_as_truth():
    rows = all_rows(k_fn=lambda label, pos: 3 if pos == 2 else 4)
    recs = m.session_records(rows)
    assert [r["session"] for r in recs] == list(m.LABELS) and all(list(r["pos"]) == [2, 3, 4, 5, 6] for r in recs)
    tc = r21.truth_calls(rows)
    r0 = recs[0]
    assert list(r0["tasks"]) == EXP["p1a"][1:] and list(r0["truth_t"]) == [tc[t] for t in EXP["p1a"][1:]]
    assert list(r0["k"]) == [3, 4, 4, 4, 4] and list(r0["e"]) == [1, 1, 1, 1, 1]
    assert r0["f_hat"].tolist() == pytest.approx([4.3, 5.3, 5.3, 5.3, 5.3])
    assert r0["error"] == pytest.approx(r0["f_hat"].sum() / r0["truth_t"].sum() - 1) and r0["k0_error"] == pytest.approx(r0["k"].sum() / r0["truth_t"].sum() - 1)
    assert set(r0["priced"]) == {"total", "usd"} and all(np.isfinite(v) for v in r0["priced"].values())
    sess = r13.session_rows(rows)["p1a"]
    judged = [r for r in sess if r["pos"] >= 2]
    first = r22._priced_k5(judged, r0["f_hat"], r13.launch_of(sess[0]), rows)
    assert r0["priced"] == first                                                             # the priced chain starts from the first turn's launch and K6's estimate
    assert r22._priced_k5(judged, r0["f_hat"], r13.launch_of(sess[1]), rows) != first
    assert r22._priced_k5(judged, r0["k"], r13.launch_of(sess[0]), rows) != first


# --- the gates ------------------------------------------------------------------------------------------------------
POS = np.arange(2, 7)


def rec(session, car_err=0.0, oth_err=0.0, carried=(2, 3, 4), priced=(0.05, 0.03)):
    """Positions 2 to 6: carried turns k 3, e 1, estimate 4.3, others k 4, e 0, estimate 4; the truth is set so that the turn error is car_err and oth_err."""
    e = np.array([1.0 if p in carried else 0.0 for p in POS])
    k = np.where(e > 0, 3.0, 4.0)
    f_hat = k + 1.3 * e
    truth = np.where(e > 0, f_hat / (1 + car_err), f_hat / (1 + oth_err))
    return m.make_record(session, [f"t{p}" for p in POS], POS, k, e, truth, {"total": priced[0], "usd": priced[1]})


def comps(factors=None, default=1.15):
    f = {"K0": default, "K2": default, "K4": default, "E0h": default, "E10": default} | (factors or {})
    return lambda recs: [{"truth_t": r["truth_t"], "est": {e: r["truth_t"] * x for e, x in f.items()}} for r in recs]


V_OK = {"all_ok": True}
AA = (0.05, 0.10)


def scenario(recs=None, comp=None, aa=AA, v=V_OK, **kw):
    recs = recs or [rec(f"s{i}", **kw) for i in range(6)]
    return m.judge(recs, (comp or comps())(recs), aa, v)


def test_a_consistent_batch_is_supported():
    j = scenario()
    assert j["verdict"] == "SUPPORTED" and all(j[p]["passes"] for p in ("P1", "P2", "P3", "P4", "P5", "P6")) and j["valid"] is True
    assert j["P3"]["n_low"] == 12 and j["P3"]["n_high"] == 18 and j["P3"]["false_share"] == 0.0 and j["P3"]["detect_share"] == 1.0
    assert j["P1"]["stats"]["median"] == 0.0 and j["P4"]["coverage"] == 1.0 and j["P4"]["n_sessions"] == 6
    assert j["P4"]["half_width"] == pytest.approx(np.exp(1.645 * 0.10) - 1) and j["P2"]["limits"] == [0.15, 0.35]
    assert j["reported"]["D1"]["mean"] == pytest.approx(1.3 * 0 + (4.3 - 3.0)) and j["reported"]["D1"]["in_range"] is True


def session_recs(errs):
    """Six sessions whose carried turns all carry the given session error (others exact)."""
    return [rec(f"s{i}", car_err=x) for i, x in enumerate(errs)]


def test_p1_median_and_worst_session_limits():
    # carried turns err by x, the others are exact: session error = 12.9/(3 * 4.3/(1+x) + 8) - 1 ... build the sessions directly instead
    def with_session_errors(errs):
        recs = []
        for i, x in enumerate(errs):
            r = rec(f"s{i}")
            r["truth_t"] = r["f_hat"] / (1 + x)
            r["error"] = float(r["f_hat"].sum() / r["truth_t"].sum() - 1)
            recs.append(r)
        return recs
    assert scenario(with_session_errors([0.09, 0.09, 0.09, 0.0, 0.0, 0.24]))["P1"]["passes"] is True
    assert scenario(with_session_errors([0.0, 0.0, 0.0, 0.0, 0.0, 0.26]))["P1"]["passes"] is False       # worst above 25%
    assert scenario(with_session_errors([0.11, 0.11, 0.11, 0.11, 0.0, 0.0]))["P1"]["passes"] is False    # median above 10%
    j = scenario(with_session_errors([-0.24, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert j["P1"]["passes"] is True and j["P1"]["stats"]["max"] == pytest.approx(0.24, abs=1e-3)       # signs ignored


def test_p1_alone_failing_gives_not_supported():
    recs = [rec(f"s{i}") for i in range(6)]
    for r in recs[:4]:
        r["truth_t"] = r["f_hat"] / 1.12
        r["error"] = float(r["f_hat"].sum() / r["truth_t"].sum() - 1)
    j = scenario(recs=recs)
    assert j["P1"]["passes"] is False and j["verdict"] == "NOT SUPPORTED"


def test_p2_task_level_limits_and_the_a_a_floor():
    recs = [rec(f"s{i}", car_err=-0.2, oth_err=0.3) for i in range(6)]
    j = scenario(recs=recs)
    assert j["P2"]["passes"] is False and j["P2"]["stats"]["median"] == pytest.approx(0.2) and j["P2"]["stats"]["p90"] == pytest.approx(0.3)
    assert j["P1"]["passes"] and j["P3"]["passes"] and j["P4"]["passes"] and j["P5"]["passes"] and j["P6"]["passes"] and j["verdict"] == "CANDIDATE"
    floor = scenario(recs=recs, aa=(0.25, 0.50))
    assert floor["P2"]["passes"] is True and floor["P2"]["limits"] == [0.25, 0.5] and floor["verdict"] == "SUPPORTED"
    p90 = scenario(recs=[rec(f"s{i}", car_err=-0.2, oth_err=0.4) for i in range(6)])
    assert p90["P2"]["stats"]["p90"] == pytest.approx(0.4) and p90["P2"]["passes"] is False
    assert scenario(recs=[rec(f"s{i}", car_err=-0.2, oth_err=0.4) for i in range(6)], aa=(0.05, 0.45))["P2"]["passes"] is False     # median 0.2 still above 15%


def test_p2_fails_on_the_90th_percentile_alone():
    recs = [rec(f"s{i}") for i in range(6)]
    for r in recs[:2]:
        r["truth_t"] = r["truth_t"].copy()
        r["truth_t"][[0, 1]] = r["f_hat"][[0, 1]] / 2.0                   # a 100% error on two turns of each of two sessions: 4 of 30 turns
    j = scenario(recs=recs)
    assert j["P2"]["stats"]["median"] == 0.0 and j["P2"]["stats"]["p90"] > 0.35 and j["P2"]["passes"] is False


def hand(session, e, k=3.0, truth=4.3):
    e = np.array(e, dtype=float)
    return m.make_record(session, [f"t{p}" for p in POS], POS, np.full(5, float(k)), e, np.full(5, float(truth)), {"total": 0.05, "usd": 0.03})


def test_p3_detection_needs_sixty_percent_of_the_high_class():
    # k 3 and truth 4.3: a true saving of 30% (high class); the printed saving is 30% only when a carried edit was seen
    forty = scenario(recs=[hand(f"s{i}", [1, 1, 0, 0, 0]) for i in range(6)])
    assert forty["P3"]["n_high"] == 30 and forty["P3"]["detect_share"] == pytest.approx(0.4) and forty["P3"]["detect_passes"] is False
    exactly = scenario(recs=[hand(f"s{i}", [1, 1, 1, 0, 0]) for i in range(6)] + [])
    assert exactly["P3"]["detect_share"] == pytest.approx(0.6) and exactly["P3"]["detect_passes"] is True
    assert scenario(recs=[hand(f"s{i}", [1, 1, 1, 1, 0]) for i in range(6)])["P3"]["detect_share"] == pytest.approx(0.8)


def test_p4_also_needs_a_narrow_interval(monkeypatch):
    assert scenario()["P4"]["passes"] is True
    monkeypatch.setattr(m, "S_SESSION", 0.2)                                   # half-width exp(1.645 * 0.2) - 1 = 39%: coverage 6 of 6 is not enough
    j = scenario()
    assert j["P4"]["coverage"] == 1.0 and j["P4"]["half_width"] > 0.25 and j["P4"]["passes"] is False and j["verdict"] == "CANDIDATE"


def test_p1_failing_with_everything_else_but_p2_holding_is_not_supported():
    recs = [rec(f"s{i}", oth_err=0.5) for i in range(6)]
    j = scenario(recs=recs)
    assert 0.10 < j["P1"]["stats"]["median"] < 0.25 and j["P1"]["passes"] is False
    assert j["P3"]["passes"] and j["P4"]["passes"] and j["P5"]["passes"] and j["P6"]["passes"] and j["P2"]["passes"] is False
    assert j["verdict"] == "NOT SUPPORTED"


def test_the_range_check_is_inclusive_at_both_ends():
    assert m._in(1.0, (1.0, 1.6)) and m._in(1.6, (1.0, 1.6)) and m._in(1.3, (1.0, 1.6))
    assert not m._in(0.999, (1.0, 1.6)) and not m._in(1.601, (1.0, 1.6)) and not m._in(None, (1.0, 1.6))


def test_p3_needs_ten_turns_in_each_class_and_the_false_saving_and_detection_limits():
    few_high = scenario(recs=[rec(f"s{i}", carried=(2,)) for i in range(6)])
    assert few_high["P3"]["n_high"] == 6 and few_high["P3"]["detect_passes"] is False and few_high["P3"]["passes"] is False
    assert few_high["verdict"] == "NOT SUPPORTED"
    few_low = scenario(recs=[rec(f"s{i}", carried=(2, 3, 4, 5, 6)) for i in range(6)])
    assert few_low["P3"]["n_low"] == 0 and few_low["P3"]["false_passes"] is False and few_low["P3"]["passes"] is False
    exactly_ten = scenario(recs=[rec(f"s{i}", carried=(2, 3, 4)) if i < 5 else rec(f"s{i}", carried=(2, 3, 4, 5, 6)) for i in range(6)])
    assert exactly_ten["P3"]["n_low"] == 10 and exactly_ten["P3"]["false_passes"] is True and exactly_ten["P3"]["passes"] is True
    nine = scenario(recs=[rec(f"s{i}", carried=(2, 3, 4)) if i < 4 else rec(f"s{i}", carried=(2, 3, 4, 5)) if i == 4 else rec(f"s{i}", carried=(2, 3, 4, 5, 6))
                          for i in range(6)])
    assert nine["P3"]["n_low"] == 9 and nine["P3"]["false_passes"] is False and nine["P3"]["passes"] is False
    # false saving: carried turns whose truth is 30% below the estimate print a saving the truth does not have
    false = scenario(recs=[rec(f"s{i}", car_err=0.3, oth_err=-0.3) for i in range(6)])
    assert false["P3"]["false_share"] > 0.10 and false["P3"]["false_passes"] is False and false["verdict"] == "NOT SUPPORTED"
    # detection: carried turns with a truth 4% above the estimate have a true saving of 28%, so they sit in the high class and print 30%; a truth of 3.45 prints 30% against a true saving of 13%
    undetected = [rec(f"s{i}") for i in range(6)]
    for r in undetected:
        r["e"] = np.zeros(5)
    assert scenario(recs=undetected)["P3"]["passes"] is False


def test_p3_false_saving_limit_is_ten_percent_of_low_class_turns():
    def build(false_turns):
        recs = [rec(f"s{i}") for i in range(6)]
        n = 0
        for r in recs:
            for j in range(5):
                if r["e"][j] > 0 and n < false_turns:
                    r["truth_t"][j] = r["f_hat"][j] / 1.3         # truth 3.31, k 3: true saving 9%, printed 30%
                    n += 1
        return recs
    # the 12 non-carried turns plus the false-saving ones are the low class (n_low = 12 + n); the limit is 10% of that class
    assert scenario(recs=build(1))["P3"]["false_share"] == pytest.approx(1 / 13) and scenario(recs=build(1))["P3"]["false_passes"] is True
    assert scenario(recs=build(2))["P3"]["false_share"] == pytest.approx(2 / 14) and scenario(recs=build(2))["P3"]["false_passes"] is False


def test_p4_needs_five_of_six_sessions_and_a_narrow_interval():
    def with_errors(errs):
        recs = [rec(f"s{i}") for i in range(6)]
        for r, x in zip(recs, errs):
            r["truth_t"] = r["f_hat"] / (1 + x)
            r["error"] = float(r["f_hat"].sum() / r["truth_t"].sum() - 1)
        return recs
    one_out = scenario(recs=with_errors([0.0, 0.0, 0.0, 0.0, 0.0, 0.20]))
    assert one_out["P4"]["coverage"] == pytest.approx(5 / 6) and one_out["P4"]["passes"] is True
    two_out = scenario(recs=with_errors([0.0, 0.0, 0.0, 0.0, 0.18, 0.20]))
    assert two_out["P4"]["coverage"] == pytest.approx(4 / 6) and two_out["P4"]["passes"] is False
    assert two_out["P1"]["passes"] and two_out["P3"]["passes"] and two_out["P5"]["passes"] and two_out["P6"]["passes"] and two_out["verdict"] == "CANDIDATE"
    edge = scenario(recs=with_errors([0.0, 0.0, 0.0, 0.0, 0.0, np.exp(1.645 * 0.10) - 1 - 1e-9]))
    assert edge["P4"]["coverage"] == 1.0
    assert scenario()["P4"]["half_width"] <= 0.25


def test_p5_k6_must_beat_every_gated_comparator_strictly_and_ignores_e0h():
    recs = [rec(f"s{i}", car_err=0.05, oth_err=0.05) for i in range(6)]
    ok = scenario(recs=recs, comp=comps(default=1.20))
    assert ok["P5"]["passes"] is True and all(ok["P5"]["beats"].values()) and set(ok["P5"]["beats"]) == {"K0", "K2", "K4", "E10"}
    for name in ("K0", "K2", "K4", "E10"):
        bad = scenario(recs=recs, comp=comps({name: 1.03}, default=1.20))
        assert bad["P5"]["passes"] is False and bad["P5"]["beats"][name] is False and bad["verdict"] == "NOT SUPPORTED"
    tie = scenario(recs=recs, comp=comps({"K2": 1.05}, default=1.20))
    assert tie["P5"]["beats"]["K2"] is False and tie["P5"]["passes"] is False
    e0h = scenario(recs=recs, comp=comps({"E0h": 1.0}, default=1.20))
    assert e0h["P5"]["passes"] is True and e0h["P5"]["E0h_reported"]["k6_below"] is False and e0h["verdict"] == "SUPPORTED"


def test_p6_priced_chain_limits():
    def priced(total, usd, n_bad=6):
        return [rec(f"s{i}", priced=(total, usd) if i < n_bad else (0.0, 0.0)) for i in range(6)]
    assert scenario(recs=priced(0.14, 0.11))["P6"]["passes"] is True
    assert scenario(recs=priced(0.16, 0.11))["P6"]["passes"] is False         # total median above 15%
    assert scenario(recs=priced(0.14, 0.13))["P6"]["passes"] is False         # dollars median above 12%
    worst = [rec(f"s{i}") for i in range(6)]
    worst[0]["priced"]["total"] = 0.26
    assert scenario(recs=worst)["P6"]["passes"] is False                      # worst session above 25%
    worst[0]["priced"] = {"total": 0.05, "usd": 0.26}
    assert scenario(recs=worst)["P6"]["passes"] is False
    worst[0]["priced"] = {"total": 0.24, "usd": 0.24}
    assert scenario(recs=worst)["P6"]["passes"] is True
    assert scenario(recs=priced(0.20, 0.10))["verdict"] == "NOT SUPPORTED"


@pytest.mark.parametrize("valid", [True, False])
def test_verdict_rules_clause_by_clause(valid):
    ok = {c: True for c in m.SUPPORTED_CLAUSES}
    assert m.verdict_of(valid, ok) == ("SUPPORTED" if valid else "NOT INFORMATIVE")
    for c in m.SUPPORTED_CLAUSES:
        flags = dict(ok, **{c: False})
        want = ("CANDIDATE" if c in ("p2", "p4") else "NOT SUPPORTED") if valid else "NOT INFORMATIVE"
        assert m.verdict_of(valid, flags) == want, c
    both = dict(ok, p2=False, p4=False)
    assert m.verdict_of(valid, both) == ("CANDIDATE" if valid else "NOT INFORMATIVE")
    assert m.CANDIDATE_CLAUSES == ("p1", "p3", "p5", "p6") and m.SUPPORTED_CLAUSES == ("p1", "p2", "p3", "p4", "p5", "p6")


def test_an_invalid_batch_is_never_scored_as_supported():
    j = scenario(v={"all_ok": False})
    assert j["verdict"] == "NOT INFORMATIVE" and j["valid"] is False and j["P1"]["passes"] is True


# --- extraction on synthetic transcripts ---------------------------------------------------------------------------
USAGE = {"input_tokens": 10, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1000, "output_tokens": 5}


def test_extract_fresh_keeps_counts_and_the_acceptance_flag(monkeypatch, tmp_path):
    from bench.optimizer_lab import session_tokens as st
    seen, checks = [], []
    calls = [{"usage": {"input_tokens": 3, "cache_creation_input_tokens": 24000, "cache_read_input_tokens": 48000, "output_tokens": 50}, "model": m.MODEL, "blocks": [], "after": []},
             {"usage": {"input_tokens": 1, "cache_creation_input_tokens": 600, "cache_read_input_tokens": 72000, "output_tokens": 90}, "model": m.MODEL, "blocks": [], "after": []}]
    monkeypatch.setattr(st, "load", lambda path, main_only=True: seen.append((path, main_only)) or calls)
    monkeypatch.setattr(l25, "check", lambda root, task, arm: checks.append((root, task, arm)) or (arm != "f1b", "line"))
    runmap = {"fresh": [{"task": TASKS[1], "label": "f1", "transcript": "tb"}, {"task": TASKS[0], "label": "f1", "transcript": "ta", "continues": 2},
                        {"task": TASKS[0], "label": "f1b", "transcript": "tc"}]}
    rows = m.extract_fresh(runmap, tmp_path, "F1")
    assert [(r["task"], r["label"]) for r in rows] == [(TASKS[0], "f1"), (TASKS[0], "f1b"), (TASKS[1], "f1")]
    assert seen == [("ta", False), ("tc", False), ("tb", False)] and checks == [(tmp_path, TASKS[0], "f1"), (tmp_path, TASKS[0], "f1b"), (tmp_path, TASKS[1], "f1")]
    a = rows[0]
    assert a["kind"] == "fresh" and a["batch"] == "F1" and a["session"] is None and a["pos"] is None and a["accepted"] is True and a["continues"] == 2
    assert (a["k"], a["cw1"], a["ctx1"], a["ctx2"], a["cw"], a["cr"], a["out"]) == (2, 24003, 72003, 72601, 24600, 120000, 140) and a["models"] == [m.MODEL]
    assert rows[1]["accepted"] is False and rows[1]["continues"] == 0 and rows[2]["accepted"] is True
    assert "tb" not in json.dumps(rows) and "transcript" not in json.dumps(rows)


def synthetic_session_calls(order, label, file_of=lambda i: "hashing.py"):
    from bench.optimizer_lab import live_pilot as lp
    folders = [lp.folder(t, label) for t in order]
    calls = []
    for i, t in enumerate(order):
        first = {"blocks": [{"type": "tool_use", "name": "Read" if i == 0 else "Grep", "input": {"file_path": f"/w/{folders[i]}/pkg/{file_of(i)}"}}],
                 "after": [], "usage": dict(USAGE, cache_creation_input_tokens=100 + i, cache_read_input_tokens=1000 + i), "model": m.MODEL}
        edit = {"blocks": [{"type": "tool_use", "name": "Edit", "input": {"file_path": f"/w/{folders[i]}/pkg/{file_of(i)}"}}],
                "after": [{"text": f"next task in {folders[i + 1]}"}] if i + 1 < len(order) else [],
                "usage": dict(USAGE, cache_creation_input_tokens=50, cache_read_input_tokens=1200 + i), "model": m.MODEL}
        calls += [first, edit]
    return calls


def test_extract_sessions_keep_the_carried_counts_the_label_and_the_acceptance_flag(monkeypatch, tmp_path):
    from bench.optimizer_lab import session_tokens as st
    order = EXP["p1a"]
    calls = synthetic_session_calls(order, "p1a")
    monkeypatch.setattr(st, "load", lambda path, main_only=False: calls)
    monkeypatch.setattr(l25, "check", lambda root, task, arm: (task != order[3], "ok"))
    runmap = {"sessions": {"p1a": {"transcript": "x", "order": order, "continues": {order[2]: 1}}}}
    rows = m.extract(runmap, tmp_path)
    assert [r["pos"] for r in rows] == [1, 2, 3, 4, 5, 6] and all(r["k"] == 2 and r["batch"] == "S" and r["kind"] == "grouped" for r in rows)
    assert [r["carried"] for r in rows] == [0, 1, 1, 1, 1, 1] and [r["read_files"] for r in rows] == [1, 0, 0, 0, 0, 0]
    assert rows[2]["continues"] == 1 and rows[0]["continues"] == 0 and rows[0]["session"] == "p1a" and rows[0]["label"] == "session-p1a"
    assert [r["accepted"] for r in rows] == [True, True, True, False, True, True] and rows[0]["models"] == [m.MODEL]
    assert rows[1]["ctx1"] > 0 and all(r["task"] == t for r, t in zip(rows, order))
    text = json.dumps(rows)
    assert "/w/" not in text and "hashing.py" not in text and "transcript" not in text


def test_a_changing_file_name_is_not_a_carried_turn(monkeypatch, tmp_path):
    from bench.optimizer_lab import session_tokens as st
    order = EXP["p3a"]
    calls = synthetic_session_calls(order, "p3a", file_of=lambda i: f"module{i}.py")
    monkeypatch.setattr(st, "load", lambda path, main_only=False: calls)
    monkeypatch.setattr(l25, "check", lambda *a, **k: (True, "ok"))
    rows = m.extract({"sessions": {"p3a": {"transcript": "x", "order": order}}}, tmp_path)
    assert [r["carried"] for r in rows] == [0, 0, 0, 0, 0, 0]
    again = synthetic_session_calls(order, "p3a", file_of=lambda i: "linalg.py" if i in (1, 4) else f"other{i}.py")
    monkeypatch.setattr(st, "load", lambda path, main_only=False: again)
    assert [r["carried"] for r in m.extract({"sessions": {"p3a": {"transcript": "x", "order": order}}}, tmp_path)] == [0, 0, 0, 0, 1, 0]


def test_extract_stops_when_a_task_has_no_calls(monkeypatch, tmp_path):
    from bench.optimizer_lab import session_tokens as st
    monkeypatch.setattr(st, "load", lambda path, main_only=False: [{"blocks": [], "after": [], "usage": USAGE, "model": m.MODEL}])
    monkeypatch.setattr(l25, "check", lambda *a, **k: (True, "ok"))
    with pytest.raises(ValueError):
        m.extract({"sessions": {"p1a": {"transcript": "x", "order": EXP["p1a"]}}}, tmp_path)


# --- scoring on synthetic rows --------------------------------------------------------------------------------------
def test_score_runs_end_to_end_on_synthetic_rows(tmp_path):
    res = synth_resdir(tmp_path)
    prior = json.loads((res / "prior-art-call-count.json").read_text())
    out = m.score(prior, res)
    assert out["verdict"] in ("SUPPORTED", "CANDIDATE", "NOT SUPPORTED") and out["verdict"] == out["gates"]["verdict"]
    assert out["gates"]["valid"] and out["m0"]["all_ok"] and out["gates"]["P4"]["n_sessions"] == 6 and len(out["descriptive"]["sessions"]) == 6
    assert out["gates"]["P2"]["stats"]["n"] == 30 and set(out["gates"]["P5"]["comparators"]) == {"K0", "K2", "K4", "E0h", "E10"}
    assert out["constants"]["c6"] == 1.30 and out["constants"]["s_session"] == 0.10 and out["constants"]["seed"] == 25025 and out["constants"]["spend_cap_usd"] == 34.0
    assert out["constants"]["p1_limits"] == [0.10, 0.25] and out["constants"]["stage1_min_accepted"] == 16 and out["constants"]["gated_comparators"] == ["K0", "K2", "K4", "E10"]
    assert out["partitions"] == json.loads(json.dumps(m.partitions())) and "whole real packages" in out["label"]
    assert set(out["descriptive"]["carried_by_position"]) == {str(p) for p in range(1, 7)} and set(out["descriptive"]["avoided_by_position"]) == {str(p) for p in range(2, 7)}
    assert set(out["descriptive"]["by_package"]) == {"joblib", "jsonschema", "mpmath"} and out["descriptive"]["fresh"]["runs"] == 36
    assert set(out["descriptive"]["avoided_by_kind"]) == {"carried", "read_and_edit", "no_file_operation_or_read_only"}
    json.dumps(out, default=float)
    assert m.score(prior, res)["gates"]["P5"]["comparators"] == out["gates"]["P5"]["comparators"]       # seeded: repeatable
    rows = m.load(res)
    assert out["gates"]["P2"]["aa"] == [float(x) for x in r21.aa_floor(m.truth_rows(res))]
    draws = r21.outside_draws(prior) | r21.fixture_draws(r21.load_batches(res))
    cases = r21.session_cases(rows, r21.prior_of(draws, "pkgs25"), np.random.default_rng(25025), priced=False)
    med = {e: m._stats([float(c["est"][e].sum() / c["truth_t"].sum() - 1) for c in cases])["median"] for e in ("K0", "K2", "K4", "E10", "E0h")}
    assert {e: v["median"] for e, v in out["gates"]["P5"]["comparators"].items()} == med
    reseeded = r21.session_cases(rows, r21.prior_of(draws, "pkgs25"), np.random.default_rng(25026), priced=False)
    assert {e: m._stats([float(c["est"][e].sum() / c["truth_t"].sum() - 1) for c in reseeded])["median"] for e in ("K0", "K2", "K4", "E10", "E0h")} != med


def test_score_is_supported_when_k6_is_exact_and_the_comparators_are_not(tmp_path):
    """Carried turns save 1.3 calls on a truth of 4.3; the turns without a carried edit take the truth of 4: K6 is exact, K0 is not."""
    fresh = lambda t, rep: 5 if TASKS.index(t) % 2 == 0 else 4
    rows = all_rows(fresh_k=fresh)
    tc = r21.truth_calls(rows)
    out = m.score(json.loads((RES / "prior-art-call-count.json").read_text()), synth_resdir(tmp_path, rows))
    assert out["gates"]["valid"] is True and out["gates"]["P1"]["stats"]["median"] <= 0.30
    assert out["descriptive"]["fresh"]["calls_mean"] == pytest.approx(np.mean([r["k"] for r in rows if r["kind"] == "fresh"]))
    assert out["descriptive"]["sessions"]["p1a"]["truth"] == pytest.approx(sum(tc[t] for t in EXP["p1a"][1:]))


def test_score_is_not_informative_when_a_session_or_a_fresh_repetition_is_missing_or_the_context_shrinks(tmp_path):
    prior = json.loads((RES / "prior-art-call-count.json").read_text())
    rows = [r for r in all_rows() if r.get("session") != "p3b"]
    out = m.score(prior, synth_resdir(tmp_path, rows))
    assert out["verdict"] == "NOT INFORMATIVE" and out["gates"] == {"valid": False} and not out["m0"]["complete"] and "no estimator was scored" in out["note"]
    (tmp_path / "b").mkdir()
    out2 = m.score(prior, synth_resdir(tmp_path / "b", drop_batch="F2"))
    assert out2["verdict"] == "NOT INFORMATIVE" and out2["m0"]["fresh_complete"] is False and out2["gates"] == {"valid": False}
    (tmp_path / "c").mkdir()
    out3 = m.score(prior, synth_resdir(tmp_path / "c", drop_batch="S"))
    assert out3["verdict"] == "NOT INFORMATIVE" and out3["m0"]["complete"] is False
    shrunk = copy.deepcopy(all_rows())
    next(r for r in shrunk if r.get("session") == "p2a" and r["pos"] == 5)["ctx1"] = 1000.0
    (tmp_path / "d").mkdir()
    out4 = m.score(prior, synth_resdir(tmp_path / "d", shrunk))
    assert out4["m0"]["complete"] and not out4["m0"]["no_compaction"] and out4["verdict"] == "NOT INFORMATIVE" and out4["gates"]["valid"] is False


def test_the_truth_uses_both_repetitions_and_the_a_a_floor_reads_the_fresh_rows_only(tmp_path):
    fresh_k = lambda t, rep: 4 if rep == 0 else 6
    rows = all_rows(fresh_k=fresh_k)
    res = synth_resdir(tmp_path, rows)
    assert len(m.truth_rows(res)) == 36 and len(m.load(res)) == 36 + 36
    assert set(r21.truth_calls(m.load(res)).values()) == {5.0}
    out = m.score(json.loads((RES / "prior-art-call-count.json").read_text()), res)
    aa = out["gates"]["P2"]["aa"]
    assert aa[0] == pytest.approx((1 / 3 + 1 / 2) / 2) and aa[1] == pytest.approx(0.5)          # |4 / 6 - 1| = 1/3 and |6 / 4 - 1| = 1/2, 18 tasks each
    assert out["gates"]["P2"]["limits"] == [pytest.approx((1 / 3 + 1 / 2) / 2), 0.5]


# --- descriptive -----------------------------------------------------------------------------------------------------
def test_descriptive_tables_on_a_known_batch():
    rows = all_rows(k_fn=lambda label, pos: 3 if pos in (2, 3) else 4, carried_fn=lambda label, pos: 1 if pos in (2, 3) else 0)
    recs = m.session_records(rows)
    d = m.descriptive(recs, rows)
    assert set(d["sessions"]) == set(m.LABELS) and d["sessions"]["p2b"]["calls_grouped"] == 3 + 3 + 4 + 4 + 4 and d["sessions"]["p2b"]["carried_turns"] == 2
    assert d["carried_by_position"] == {"1": 0.0, "2": 1.0, "3": 1.0, "4": 0.0, "5": 0.0, "6": 0.0}
    assert d["fresh"]["runs"] == 36 and d["fresh"]["calls_min"] == 4 and d["fresh"]["calls_max"] == 6 and set(d["fresh"]["calls_mean_by_package"]) == {"joblib", "jsonschema", "mpmath"}
    tc = r21.truth_calls(rows)
    assert d["avoided_by_kind"]["carried"]["n"] == 12 and d["avoided_by_kind"]["read_and_edit"]["n"] == 18 and d["avoided_by_kind"]["no_file_operation_or_read_only"]["n"] == 0
    assert d["avoided_by_position"]["2"] == pytest.approx(np.mean([tc[EXP[s][1]] - 3 for s in EXP]))
    assert d["signed_median"]["K0"] == pytest.approx(float(np.median([r["k0_error"] for r in recs])))
    assert set(d["by_package"]) == {"joblib", "jsonschema", "mpmath"} and all(v["sessions"] == 2 for v in d["by_package"].values())


def test_descriptive_counts_a_carried_turn_once_and_signs_the_avoided_calls_truth_minus_grouped():
    rows = all_rows(k_fn=lambda label, pos: 3 if pos in (2, 3) else 4, carried_fn=lambda label, pos: {2: 2, 3: 1}.get(pos, 0))
    for r in rows:
        if r["kind"] == "grouped" and r["pos"] == 6:
            r["edit_files"], r["edit_noread"] = 0, 0                                # no edit in the turn at all
    recs = m.session_records(rows)
    d = m.descriptive(recs, rows)
    tc = r21.truth_calls(rows)
    assert d["carried_by_position"]["2"] == 1.0 and d["carried_by_position"]["3"] == 1.0 and d["carried_by_position"]["4"] == 0.0     # a share, not a mean count
    carried = [tc[t] - 3 for s in EXP for t in EXP[s][1:3]]
    plain = [tc[t] - 4 for s in EXP for t in EXP[s][3:5]]
    none = [tc[t] - 4 for s in EXP for t in EXP[s][5:6]]
    kinds = d["avoided_by_kind"]
    assert (kinds["carried"]["n"], kinds["read_and_edit"]["n"], kinds["no_file_operation_or_read_only"]["n"]) == (12, 12, 6)
    assert kinds["carried"]["mean"] == pytest.approx(np.mean(carried)) and kinds["read_and_edit"]["mean"] == pytest.approx(np.mean(plain))
    assert kinds["no_file_operation_or_read_only"]["mean"] == pytest.approx(np.mean(none))
    assert d["avoided_by_position"]["2"] == pytest.approx(np.mean([tc[EXP[s][1]] - 3 for s in EXP])) and d["avoided_by_position"]["4"] == pytest.approx(np.mean([tc[EXP[s][3]] - 4 for s in EXP]))
    joblib = [r for r in recs if r["session"] in ("p1a", "p1b")]
    assert d["by_package"]["joblib"]["k0_abs_error_median"] == pytest.approx(float(np.median([abs(r["k0_error"]) for r in joblib])))
    assert d["by_package"]["joblib"]["k6_abs_error_median"] == pytest.approx(float(np.median([abs(r["error"]) for r in joblib])))
    assert d["by_package"]["joblib"]["k6_abs_error_median"] != d["by_package"]["joblib"]["k0_abs_error_median"]


def test_the_a_a_floor_reads_fresh_rows_only_so_grouped_rows_do_not_change_it():
    rows = all_rows()
    assert r21.aa_floor(rows) == r21.aa_floor([r for r in rows if r["kind"] == "fresh"])


def test_extract_keeps_the_context_gap_between_task_turns(monkeypatch, tmp_path):
    from bench.optimizer_lab import live_pilot as lp
    from bench.optimizer_lab import session_tokens as st
    order = EXP["p2a"]
    folders = [lp.folder(t, "p2a") for t in order]
    calls, ctx = [], None
    for i in range(len(order)):
        for j in range(2):
            cr = 10000 if ctx is None else (ctx - 200 if j == 0 else ctx)        # a 200-token gap at the first call of each later turn
            ctx = cr + 1
            calls.append({"blocks": [], "after": [{"text": f"go {folders[i + 1]}"}] if (j == 1 and i + 1 < len(order)) else [],
                          "usage": {"input_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": cr, "output_tokens": 1}, "model": m.MODEL})
    monkeypatch.setattr(st, "load", lambda path, main_only=False: calls)
    monkeypatch.setattr(l25, "check", lambda *a, **k: (True, "ok"))
    rows = m.extract({"sessions": {"p2a": {"transcript": "x", "order": order}}}, tmp_path)
    assert rows[1]["gap_max"] == 200 and rows[0]["gap_max"] == 0 and all(r["gap_max"] in (0, 200) for r in rows)


# --- the command line -------------------------------------------------------------------------------------------
def test_extract_fresh_command_adds_a_batch_to_the_runs_file(monkeypatch, tmp_path, capsys):
    calls = []
    fake = [{"kind": "fresh", "task": TASKS[0], "label": "f1"}]
    monkeypatch.setattr(m, "extract_fresh", lambda runmap, workspace, batch: calls.append((workspace, batch)) or fake)
    (tmp_path / "map.json").write_text(json.dumps({"fresh": []}))
    out = tmp_path / "runs.json"
    argv = lambda b: ["x", "extract-fresh", "--runmap", str(tmp_path / "map.json"), "--workspace", str(tmp_path), "--batch", b, "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv("F1"))
    m.main()
    monkeypatch.setattr(sys, "argv", argv("F2"))
    m.main()
    data = json.loads(out.read_text())
    assert set(data["batches"]) == {"F1", "F2"} and data["model"] == m.MODEL and "no text" in data["label"] and data["batches"]["F1"]["fixture"] == "pkgs25"
    assert calls == [(tmp_path, "F1"), (tmp_path, "F2")] and capsys.readouterr().out.count("rows") == 2
    monkeypatch.setattr(sys, "argv", argv("F3"))
    with pytest.raises(SystemExit):
        m.main()


def test_extract_command_adds_the_session_batch(monkeypatch, tmp_path, capsys):
    fake = [{"kind": "grouped", "task": "t", "pos": 1}]
    calls = []
    monkeypatch.setattr(m, "extract", lambda runmap, workspace: calls.append(workspace) or fake)
    (tmp_path / "map.json").write_text(json.dumps({"sessions": {}}))
    out = tmp_path / "runs.json"
    out.write_text(json.dumps({"label": "keep", "model": m.MODEL, "batches": {"F1": {"fixture": "pkgs25", "rows": [1]}}}))
    monkeypatch.setattr(sys, "argv", ["x", "extract", "--runmap", str(tmp_path / "map.json"), "--workspace", str(tmp_path), "--out", str(out)])
    m.main()
    data = json.loads(out.read_text())
    assert set(data["batches"]) == {"F1", "S"} and data["batches"]["F1"]["rows"] == [1] and data["batches"]["S"]["rows"] == fake and data["label"] == "keep"
    assert calls == [tmp_path] and capsys.readouterr().out.strip() == "S 1 rows"


def test_stage1_partitions_and_score_commands(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["x", "partitions"])
    m.main()
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(m.partitions()))
    rows = [r for r in all_rows() if r["kind"] == "fresh"]
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps({"batches": {"F1": {"fixture": "pkgs25", "rows": [r for r in rows if r["batch"] == "F1"]}}}))
    monkeypatch.setattr(sys, "argv", ["x", "stage1", "--runs", str(runs)])
    m.main()
    s = json.loads(capsys.readouterr().out)
    assert s["continue"] is True and s["runs"] == 18 and s["accepted"] == 18
    res = synth_resdir(tmp_path / "x") if (tmp_path / "x").mkdir() is None else None
    real_score = m.score
    monkeypatch.setattr(m, "score", lambda prior: real_score(prior, res))
    out = tmp_path / "score.json"
    monkeypatch.setattr(sys, "argv", ["x", "score", "--out", str(out)])
    m.main()
    assert json.loads(out.read_text())["gates"]["valid"] is True and json.loads(capsys.readouterr().out)["valid"] is True


# --- privacy of the stored rows ---------------------------------------------------------------------------------------
def test_stored_rows_hold_counts_only():
    path = RES / m.RUNS_FILE
    if not path.exists():
        pytest.skip("the runs file is written when the first batch is extracted")
    data = json.loads(path.read_text())
    text = path.read_text()
    assert data["model"] == m.MODEL and set(data["batches"]) <= {"F1", "F2", "S"}
    for forbidden in ("/home/", "/tmp/", "transcript", "agent-", "session_", "@", "http"):
        assert forbidden not in text, forbidden
    allowed_str = {"kind", "batch", "task", "label", "session"}
    for b, v in data["batches"].items():
        assert v["fixture"] == "pkgs25"
        for r in v["rows"]:
            assert r["task"] in l25.tasks() and r["kind"] in ("fresh", "grouped")
            for key, val in r.items():
                assert isinstance(val, (int, float, bool, list, type(None))) or key in allowed_str, key


def test_score_command_reports_an_invalid_batch(monkeypatch, tmp_path, capsys):
    (tmp_path / "x").mkdir()
    res = synth_resdir(tmp_path / "x", [r for r in all_rows() if r.get("session") != "p3b"])
    real_score = m.score
    monkeypatch.setattr(m, "score", lambda prior: real_score(prior, res))
    out = tmp_path / "score.json"
    monkeypatch.setattr(sys, "argv", ["x", "score", "--out", str(out)])
    m.main()
    assert json.loads(out.read_text())["verdict"] == "NOT INFORMATIVE" and json.loads(capsys.readouterr().out) == {"verdict": "NOT INFORMATIVE", "valid": False}
