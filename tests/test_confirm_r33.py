"""Tests for round 33's scoring (`confirm_r33`): labels of re-runs, which rows stand, validity with one solo run per task (the launch on ctx1
and cw1 only), the frozen estimators (C for calls, F for dollars as free-tested), the per-currency gate and the constants. Synthetic rows only;
the stored round-33 rows do not exist before the run."""
from __future__ import annotations

import pytest

from bench.optimizer_lab import confirm_r33 as cr
from bench.optimizer_lab import cycle3_c_r30 as c3
from bench.optimizer_lab import cycle6_f_r31 as c6
from bench.optimizer_lab import live_r33 as l33


def fresh(task, label, k, folder=None, out=500):
    return {"kind": "fresh", "task": task, "label": label, "folder_label": folder or label, "session": None, "pos": None, "k": k, "inp": 100,
            "cw": 900 + 300 * k, "cr": 15000 * k, "out": out, "cw1": 3500, "cw2": 1000, "ctx1": 17000, "ctx2": 18000, "accepted": True,
            "models": [cr.MODEL], "continues": 0}


def grouped(task, session, pos, k, label=None, carried=0):
    return {"kind": "grouped", "task": task, "session": session, "pos": pos, "k": k, "carried": carried, "label": label or f"session-{session}",
            "inp": 100, "cw": 1500 + 200 * k, "cr": 30000 * k, "out": 400, "cw1": 3500 if pos == 1 else 600, "cw2": 1000 if pos == 1 else 400,
            "ctx1": 17000, "ctx2": 18000, "accepted": True, "models": [cr.MODEL], "continues": 0, "gap_max": 0, "ctx_last": 17000, "misses": 0}


def batch(pkg_index=1, solo=4, grp=3):
    p = l33.partitions()
    a, b = f"q{pkg_index}a", f"q{pkg_index}b"
    rows = []
    for t in sorted(p[a] + p[b]):
        rows.append(fresh(t, "f1", solo))
    for s in (a, b):
        rows += [grouped(t, s, i, grp) for i, t in enumerate(p[s], 1)]
    return rows


def test_rerun_labels_stand_for_their_originals():
    assert cr.solo_label("f1r") == "f1" and cr.solo_label("f2") == "f2" and cr.solo_label("f3r") == "f3r"
    assert cr.session_name("q2ar") == "q2a" and cr.session_name("q2a") == "q2a" and cr.session_name("q9zr") == "q9zr"


def test_a_rerun_replaces_its_original_and_nothing_else():
    rows = [fresh("t", "f1", 4), fresh("t", "f1", 5, folder="f1r"), fresh("t", "f2", 6), fresh("u", "f1", 3)]
    rows += [grouped("t", "q1a", 1, 3), grouped("t", "q1a", 1, 2, label="session-q1ar"), grouped("u", "q1b", 1, 3)]
    kept = cr.resolve(rows)
    assert sorted((r["task"], r["label"], r["k"]) for r in kept if r["kind"] == "fresh") == [("t", "f1", 5), ("t", "f2", 6), ("u", "f1", 3)]
    assert sorted((r["session"], r["label"]) for r in kept if r["kind"] == "grouped") == [("q1a", "session-q1ar"), ("q1b", "session-q1b")]


BASE = {"complete": True, "fresh_complete": True, "launch_comparable": False, "cache_identity": True, "no_compaction": True,
        "unaccepted_judged": 3, "unaccepted_fresh": 6, "launch_deviation_max": {"ctx1": 0.01, "cw1": 0.02, "ctx2": 0.3}}


def test_the_launch_is_judged_on_ctx1_and_cw1_only(monkeypatch):
    monkeypatch.setattr(cr.c30, "m0", lambda rows, expected, names: dict(BASE))
    res = cr.m0([])
    assert res["launch_ok"] is True and res["all_ok"] is True and res["launch_comparable"] is False
    for key, val in (("ctx1", 0.0101), ("cw1", 0.0201)):
        monkeypatch.setattr(cr.c30, "m0", lambda rows, expected, names, key=key, val=val: BASE | {"launch_deviation_max": BASE["launch_deviation_max"] | {key: val}})
        assert cr.m0([])["all_ok"] is False
    monkeypatch.setattr(cr.c30, "m0", lambda rows, expected, names: BASE | {"launch_deviation_max": None})
    assert cr.m0([])["all_ok"] is False


def test_the_other_validity_clauses_and_limits(monkeypatch):
    for change in ({"unaccepted_judged": 4}, {"complete": False}, {"fresh_complete": False}, {"cache_identity": False},
                   {"no_compaction": False}):
        monkeypatch.setattr(cr.c30, "m0", lambda rows, expected, names, change=change: BASE | change)
        assert cr.m0([])["all_ok"] is False
    seen = {}
    monkeypatch.setattr(cr.c30, "m0", lambda rows, expected, names: seen.update(expected=expected, names=names) or dict(BASE))
    cr.m0([])
    assert seen["expected"] == l33.partitions() and seen["names"] == sorted(l33.tasks())


def test_the_calls_score_uses_c_with_the_frozen_parameters():
    sessions = c3.batch_sessions(cr.FAMILY, batch(), cr.package)
    res = cr.score_calls(sessions)
    est = c3.estimate(5, [4.0] * 7 + [3.0], 15.0, cr.S0, cr.V_R)
    point, lo, hi = c3.saving_range(15.0, est["f_c"], est["v_c"])
    r = res["rows"][0]
    assert (r["point_pct"], r["low_pct"], r["high_pct"]) == pytest.approx((point, lo, hi)) and r["truth_pct"] == pytest.approx(25.0)
    assert res["n_sessions"] == 2 and res["n_packages"] == 1 and res["inside"] == sum(x["inside"] for x in res["rows"])


def test_the_dollar_score_is_candidate_f_with_the_given_calibration():
    rows = batch()
    cal = {"b": {"total": 0.05, "usd": 0.165}, "v_s": {"total": 0.001, "usd": 0.0087}, "n_cal": 12}
    res = cr.score_usd(c6.inputs(cr.FAMILY, rows), cal)
    want = c6.score(c6.inputs(cr.FAMILY, rows), cal)["currencies"]["usd"]
    assert [r["point_pct"] for r in res["rows"]] == pytest.approx([r["point_pct"] for r in want["rows"]])
    assert res["inside"] == want["inside"] and res["median_half_width"] == pytest.approx(want["median_half_width"])
    other = cr.score_usd(c6.inputs(cr.FAMILY, rows), cal | {"b": {"total": 0.05, "usd": 0.0}})
    assert other["rows"][0]["point_pct"] != pytest.approx(res["rows"][0]["point_pct"])


def test_f_calibration_is_the_registered_one():
    cal = cr.f_calibration()
    assert (round(cal["b"]["usd"], 3), round(cal["v_s"]["usd"], 4), cal["n_cal"]) == (0.165, 0.0087, 12)
    cr.check_frozen()


def test_the_gate_per_currency():
    ok = {"n_sessions": 8, "n_packages": 4, "coverage": 0.875, "median_half_width": 15.0}
    assert cr.gate(ok, True, "usd")["go"] is True and cr.gate(ok | {"median_half_width": 15.01}, True, "usd")["go"] is False
    assert cr.gate(ok | {"median_half_width": 20.0}, True, "calls")["go"] is True
    assert cr.gate(ok | {"median_half_width": 20.01}, True, "calls")["go"] is False
    assert cr.gate(ok, False, "usd")["go"] is False and cr.gate(ok | {"n_sessions": 7}, True, "usd")["go"] is False
    assert cr.gate(ok | {"n_packages": 3}, True, "usd")["go"] is False and cr.gate(ok | {"coverage": 0.84}, True, "usd")["go"] is False
    assert cr.gate(ok | {"coverage": 0.85}, True, "usd")["go"] is True


def test_history_stays_inside_the_package():
    rows = batch(1, 4, 3) + batch(2, 9, 7)
    sessions = {s["session"]: s for s in c3.batch_sessions(cr.FAMILY, rows, cr.package)}
    assert sessions["q1a"]["h"]["calls"] == [4.0] * 7 + [3.0] and sessions["q2b"]["h"]["calls"] == [9.0] * 7 + [7.0]


def test_constants_are_the_registered_ones():
    assert (cr.S0, cr.V_R, cr.F_BIAS_USD, cr.F_VS_USD, cr.F_NCAL) == (0.320874, 0.023220, 0.165, 0.0087, 12)
    assert (cr.COVERAGE_MIN, cr.LIMITS, cr.MIN_SESSIONS, cr.MIN_PACKAGES, cr.MAX_UNACCEPTED_JUDGED, cr.MAX_UNACCEPTED_SOLO) == (
        0.85, {"calls": 20.0, "usd": 15.0}, 8, 4, 3, 3)
    assert cr.FAMILY == "pkgs32" and cr.RUNS_FILE == "confirm-r33-runs.json" and cr.package("transaction__manager_a") == "transaction"


def test_visibility_counts_judged_turns_with_carried_edits():
    rows = [grouped("a", "s", 1, 3, carried=2), grouped("b", "s", 2, 3, carried=1), grouped("c", "s", 3, 3)]
    assert cr.visibility(rows) == {"judged_turns": 2, "with_carried": 1}


def test_score_scores_each_package_with_its_own_history(monkeypatch):
    rows = batch(1, 4, 3) + batch(2, 9, 7)
    cal = {"b": {"total": 0.05, "usd": 0.165}, "v_s": {"total": 0.001, "usd": 0.0087}, "n_cal": 12}
    valid = {"all_ok": True}
    monkeypatch.setattr(cr, "check_frozen", lambda: None)
    monkeypatch.setattr(cr, "f_calibration", lambda: cal)
    monkeypatch.setattr(cr, "load", lambda res_dir=None: rows)
    monkeypatch.setattr(cr, "m0", lambda r: valid)
    res = cr.score()
    want = cr.score_calls(c3.batch_sessions(cr.FAMILY, rows, cr.package))
    assert res["calls"]["n_sessions"] == 4 and res["calls"]["n_packages"] == 2
    assert [r["point_pct"] for r in res["calls"]["rows"]] == pytest.approx([r["point_pct"] for r in want["rows"]])
    assert res["usd"]["n_packages"] == 2 and res["visibility"]["judged_turns"] == 20
    assert res["descriptive"]["measured_saving_pct"]["calls"]["q2a"] == pytest.approx(100.0 * (1 - 7 / 9))
    assert res["verdict"] == {"calls": "NO GO", "usd": "NO GO", "valid": True}


def full():
    return [r for i in range(1, 5) for r in batch(i)]


def test_one_solo_run_per_task_makes_a_valid_batch():
    res = cr.m0(full())
    assert res["all_ok"] is True and res["fresh_complete"] is True and res["launch_deviation_max"] == {"ctx1": 0.0, "cw1": 0.0, "ctx2": 0.0}
    assert res["unaccepted_fresh"] == 0 and res["unaccepted_judged"] == 0


def test_a_missing_or_second_solo_run_breaks_completeness():
    rows = full()
    gone = rows[:]
    gone.remove(next(r for r in gone if r["kind"] == "fresh"))
    assert cr.m0(gone)["fresh_complete"] is False and cr.m0(gone)["all_ok"] is False
    two = rows + [fresh(rows[0]["task"], "f2", 4)]
    assert cr.m0(two)["fresh_complete"] is False and cr.m0(two)["all_ok"] is False
    relabelled = [r | {"label": "f2"} if r is rows[0] else r for r in rows]
    assert rows[0]["kind"] == "fresh" and cr.m0(relabelled)["fresh_complete"] is False


def test_unaccepted_solo_runs_are_counted_once_against_three():
    rows = full()
    solo = [r for r in rows if r["kind"] == "fresh"]
    for r in solo[:3]:
        r["accepted"] = False
    res = cr.m0(rows)
    assert res["unaccepted_fresh"] == 3 and res["all_ok"] is True
    solo[3]["accepted"] = False
    assert cr.m0(rows)["all_ok"] is False


def test_unaccepted_judged_turns_against_three_and_first_turns_not_counted():
    rows = full()
    judged = [r for r in rows if r["kind"] == "grouped" and r["pos"] >= 2]
    for r in [r for r in rows if r["kind"] == "grouped" and r["pos"] == 1] + judged[:3]:
        r["accepted"] = False
    assert cr.m0(rows)["unaccepted_judged"] == 3 and cr.m0(rows)["all_ok"] is True
    judged[3]["accepted"] = False
    assert cr.m0(rows)["all_ok"] is False


def test_the_launch_against_the_one_solo_run_on_ctx1_and_cw1():
    rows = full()
    first = next(r for r in rows if r["kind"] == "grouped" and r["pos"] == 1)
    first["ctx2"] = 18000 * 1.3
    assert cr.m0(rows)["all_ok"] is True
    first["ctx1"] = 17000 * 1.011
    assert cr.m0(rows)["launch_ok"] is False and cr.m0(rows)["all_ok"] is False
