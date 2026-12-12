"""Tests for round 31's scoring (`confirm_r31`): labels of re-runs, which rows stand, the history of a session, the frozen estimator, the gate,
the validity limits and the descriptive block. Synthetic rows only; the stored round-31 rows do not exist before the run."""
from __future__ import annotations

import pytest

from bench.optimizer_lab import confirm_r31 as cr
from bench.optimizer_lab import cycle3_c_r30 as c3
from bench.optimizer_lab import live_r31 as l31


def fresh(task, label, k, folder=None, out=500):
    return {"kind": "fresh", "task": task, "label": label, "folder_label": folder or label, "session": None, "pos": None, "k": k, "inp": 100,
            "cw": 900, "cr": 15000 * k, "out": out, "cw1": 3500, "cw2": 1000, "ctx1": 17000, "ctx2": 18000, "accepted": True}


def grouped(task, session, pos, k, label=None, carried=0):
    return {"kind": "grouped", "task": task, "session": session, "pos": pos, "k": k, "carried": carried, "label": label or f"session-{session}",
            "inp": 100, "cw": 900, "cr": 30000 * k, "out": 400, "cw1": 3500, "cw2": 1000, "ctx1": 17000, "ctx2": 18000, "accepted": True}


def batch():
    """One package (glom) with its registered sessions q1a and q1b: solo calls 4 (f1) and 6 (f2) per task, grouped calls 3."""
    p = l31.partitions()
    rows = []
    for t in sorted(p["q1a"] + p["q1b"]):
        rows += [fresh(t, "f1", 4), fresh(t, "f2", 6)]
    for s in ("q1a", "q1b"):
        rows += [grouped(t, s, i, 3) for i, t in enumerate(p[s], 1)]
    return rows


def test_rerun_labels_stand_for_their_originals():
    assert cr.solo_label("f1r") == "f1" and cr.solo_label("f2") == "f2" and cr.solo_label("f3r") == "f3r"
    assert cr.session_name("q2ar") == "q2a" and cr.session_name("q2a") == "q2a" and cr.session_name("q9zr") == "q9zr"


def test_a_rerun_replaces_its_original_and_nothing_else():
    rows = [fresh("t", "f1", 4), fresh("t", "f1", 5, folder="f1r"), fresh("t", "f2", 6), fresh("u", "f1", 3)]
    rows += [grouped("t", "q1a", 1, 3), grouped("t", "q1a", 1, 2, label="session-q1ar"), grouped("u", "q1b", 1, 3)]
    kept = cr.resolve(rows)
    f = sorted((r["task"], r["label"], r["k"]) for r in kept if r["kind"] == "fresh")
    assert f == [("t", "f1", 5), ("t", "f2", 6), ("u", "f1", 3)]
    g = sorted((r["session"], r["label"]) for r in kept if r["kind"] == "grouped")
    assert g == [("q1a", "session-q1ar"), ("q1b", "session-q1b")]


def test_each_session_has_eight_history_values_from_the_f1_runs_and_its_first_turn():
    sessions = cr.sessions_of(batch())
    assert [s["session"] for s in sessions] == ["q1a", "q1b"]
    for s in sessions:
        assert s["n_j"] == 5 and s["history_tasks"] == 7 and len(s["h"]["calls"]) == 8
        assert s["h"]["calls"] == [4.0] * 7 + [3.0]
        assert s["g"]["calls"] == 15.0 and s["f"]["calls"] == 25.0 and s["f_replay"]["calls"] == 15.0


def test_the_calls_score_uses_the_frozen_parameters():
    sessions = cr.sessions_of(batch())
    res = cr.score_calls(sessions)
    est = c3.estimate(5, [4.0] * 7 + [3.0], 15.0, cr.S0, cr.V_R)
    point, lo, hi = c3.saving_range(15.0, est["f_c"], est["v_c"])
    r = res["rows"][0]
    assert (r["point_pct"], r["low_pct"], r["high_pct"]) == pytest.approx((point, lo, hi))
    assert r["truth_pct"] == pytest.approx(40.0) and r["history"] == 8
    assert res["n_sessions"] == 2 and res["n_packages"] == 1 and res["inside"] == sum(x["inside"] for x in res["rows"])
    other = cr.score_calls(sessions, s0=0.1, v_r=0.5)
    assert other["rows"][0]["half_width"] != pytest.approx(r["half_width"])


def test_the_gate_needs_validity_eight_sessions_four_packages_coverage_and_width():
    ok = {"n_sessions": 8, "n_packages": 4, "coverage": 0.875, "median_half_width": 20.0}
    assert cr.gate(ok, True)["go"] is True
    assert cr.gate(ok, False)["go"] is False
    assert cr.gate(ok | {"n_sessions": 7}, True)["go"] is False
    assert cr.gate(ok | {"n_packages": 3}, True)["go"] is False
    assert cr.gate(ok | {"coverage": 0.84}, True)["go"] is False
    assert cr.gate(ok | {"coverage": 0.85}, True)["go"] is True
    assert cr.gate(ok | {"median_half_width": 20.01}, True)["go"] is False


def test_validity_uses_this_rounds_limits(monkeypatch):
    base = {"complete": True, "fresh_complete": True, "launch_comparable": True, "cache_identity": True, "no_compaction": True,
            "unaccepted_judged": 3, "unaccepted_fresh": 6}
    monkeypatch.setattr(cr.c30, "m0", lambda rows, expected, names: dict(base))
    assert cr.m0([])["all_ok"] is True
    monkeypatch.setattr(cr.c30, "m0", lambda rows, expected, names: base | {"unaccepted_judged": 4})
    assert cr.m0([])["all_ok"] is False
    monkeypatch.setattr(cr.c30, "m0", lambda rows, expected, names: base | {"unaccepted_fresh": 7})
    assert cr.m0([])["all_ok"] is False
    for key in ("complete", "fresh_complete", "launch_comparable", "cache_identity", "no_compaction"):
        monkeypatch.setattr(cr.c30, "m0", lambda rows, expected, names, key=key: base | {key: False})
        assert cr.m0([])["all_ok"] is False


def test_validity_is_checked_against_the_registered_plan(monkeypatch):
    seen = {}

    def spy(rows, expected, names):
        seen["expected"], seen["names"] = expected, names
        return {"complete": True, "fresh_complete": True, "launch_comparable": True, "cache_identity": True, "no_compaction": True,
                "unaccepted_judged": 0, "unaccepted_fresh": 0}
    monkeypatch.setattr(cr.c30, "m0", spy)
    cr.m0([])
    assert seen["expected"] == l31.partitions() and seen["names"] == sorted(l31.tasks())


def test_visibility_counts_judged_turns_with_carried_edits():
    rows = [grouped("a", "s", 1, 3, carried=2), grouped("b", "s", 2, 3, carried=1), grouped("c", "s", 3, 3)]
    assert cr.visibility(rows) == {"judged_turns": 2, "with_carried": 1}


def test_the_registered_parameters_are_what_the_stored_sessions_give():
    cr.check_frozen()
    stored, logs = c3.collect()
    p = c3.params(stored, logs, "none")["calls"]
    assert (round(p["s0"], 6), round(p["v_r"], 6)) == (cr.S0, cr.V_R) == (0.320874, 0.023220)


def test_the_descriptive_block_reports_both_screened_candidates_and_the_savings():
    rows = batch()
    d = cr.descriptive(cr.sessions_of(rows), rows)
    assert set(d) == {"measured_saving_pct", "C", "D"}
    assert set(d["C"]) == set(d["D"]) == {"total", "usd"}
    assert d["measured_saving_pct"]["calls"] == {"q1a": pytest.approx(40.0), "q1b": pytest.approx(40.0)}
    for name in ("C", "D"):
        for q in ("total", "usd"):
            assert d[name][q]["n"] == 2 and 0 <= d[name][q]["inside"] <= 2 and d[name][q]["median_half_width"] > 0


def test_constants_are_the_registered_ones():
    assert (cr.COVERAGE_MIN, cr.LIMIT, cr.MIN_SESSIONS, cr.MIN_PACKAGES, cr.MAX_UNACCEPTED_JUDGED, cr.MAX_UNACCEPTED_SOLO) == (0.85, 20.0, 8, 4, 3, 6)
    assert cr.FAMILY == "pkgs31" and cr.RUNS_FILE == "confirm-r31-runs.json" and cr.package("simplejson___init___a") == "simplejson"


def test_history_stays_inside_the_package_when_several_packages_are_scored():
    p = l31.partitions()
    rows = batch()
    for t in sorted(p["q2a"] + p["q2b"]):
        rows += [fresh(t, "f1", 9), fresh(t, "f2", 9)]
    for s in ("q2a", "q2b"):
        rows += [grouped(t, s, i, 7) for i, t in enumerate(p[s], 1)]
    sessions = {s["session"]: s for s in cr.sessions_of(rows)}
    assert len(sessions) == 4
    assert sessions["q1a"]["h"]["calls"] == [4.0] * 7 + [3.0] and sessions["q2b"]["h"]["calls"] == [9.0] * 7 + [7.0]
    assert {s["package"] for s in sessions.values()} == {"glom", "pint"}
