"""Tests for the round-30 confirmation module (`confirm_r30`): the registered constants and the frozen error bounds, extraction on synthetic transcripts,
the validity checks, the ranges and the gate on constructed sessions, the verdict, and an end-to-end scoring run on synthetic rows."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import baseline_estimate_r25 as r25
from bench.optimizer_lab import confirm_r30 as m
from bench.optimizer_lab import cycle2_b_r30 as c2
from bench.optimizer_lab import live_r30 as l30

EXP = l30.partitions()
TASKS = sorted(l30.tasks())
BASE = {"inp": 100, "cw": 24000, "cr": 60000, "out": 900, "ctx1": 72300, "cw1": 24300, "ctx2": 87000, "cw2": 500, "ctx_last": 90000,
        "misses": 0, "gap_max": 5, "models": [m.MODEL], "accepted": True, "continues": 0}


def test_constants_are_the_registered_ones():
    assert m.E_REGISTERED == {"calls": 0.1931, "total": 0.2083, "usd": 0.1245} and m.LIMITS == {"usd": 15.0, "total": 25.0, "calls": 20.0}
    assert (m.COVERAGE_MIN, m.MIN_SESSIONS, m.MIN_PACKAGES, m.MAX_UNACCEPTED, m.CONTINUITY_MIN) == (0.85, 8, 4, 3, 0.98)
    assert (m.RUNS_FILE, m.FRESH_BATCHES, m.FRESH_LABEL, m.SESSION_BATCH, m.MODEL, m.CURRENCIES) == ("confirm-r30-runs.json", ("F1", "F2"), {"F1": "f1", "F2": "f2"}, "S", "claude-sonnet-5-5", ("calls", "total", "usd"))
    assert r25.C6 == 1.30 and m.N_TASKS == 24 and m.N_POS == 6


def test_the_frozen_bounds_are_the_90th_percentile_of_the_24_stored_sessions():
    e = m.frozen_e()
    stored = c2.collect()
    assert len(stored) == 24
    for c in m.CURRENCIES:
        err = [abs(s["fhat"][c] / s["f"][c] - 1.0) for s in stored]
        assert e[c] == pytest.approx(float(np.percentile(err, 90))) and round(e[c], 4) == m.E_REGISTERED[c]


def test_frozen_e_refuses_a_stored_set_that_does_not_match_the_registration(monkeypatch):
    stored = c2.collect()
    monkeypatch.setattr(c2, "collect", lambda: stored[:-3])
    with pytest.raises(ValueError):
        m.frozen_e()


# --- extraction ---------------------------------------------------------------------------------------------------
USAGE = {"input_tokens": 10, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1000, "output_tokens": 5}


def test_extract_fresh_keeps_counts_and_the_acceptance_flag_of_one_repetition(monkeypatch, tmp_path):
    from bench.optimizer_lab import session_tokens as st
    seen, checks = [], []
    calls = [{"usage": {"input_tokens": 3, "cache_creation_input_tokens": 24000, "cache_read_input_tokens": 48000, "output_tokens": 50}, "model": m.MODEL, "blocks": [], "after": []},
             {"usage": {"input_tokens": 1, "cache_creation_input_tokens": 600, "cache_read_input_tokens": 72000, "output_tokens": 90}, "model": m.MODEL, "blocks": [], "after": []}]
    monkeypatch.setattr(st, "load", lambda path, main_only=True: seen.append((path, main_only)) or calls)
    monkeypatch.setattr(l30, "check", lambda root, task, arm, fixture=l30.FIXTURE: checks.append((root, task, arm)) or (task != TASKS[0], "line"))
    runmap = {"fresh": [{"task": TASKS[1], "label": "f1", "transcript": "tb", "continues": 1}, {"task": TASKS[0], "label": "f1", "transcript": "ta"},
                        {"task": TASKS[0], "label": "f2", "transcript": "tc"}]}
    rows = m.extract_fresh(runmap, tmp_path, "F1")
    assert [(r["task"], r["label"]) for r in rows] == [(TASKS[0], "f1"), (TASKS[1], "f1")]
    assert seen == [("ta", False), ("tb", False)] and checks == [(tmp_path, TASKS[0], "f1"), (tmp_path, TASKS[1], "f1")]
    a, b = rows
    assert a["kind"] == "fresh" and a["batch"] == "F1" and a["session"] is None and a["pos"] is None and a["accepted"] is False and a["continues"] == 0
    assert b["accepted"] is True and b["continues"] == 1
    assert (a["k"], a["cw1"], a["ctx1"], a["ctx2"], a["cw"], a["cr"], a["out"]) == (2, 24003, 72003, 72601, 24600, 120000, 140) and a["models"] == [m.MODEL]
    assert "transcript" not in json.dumps(rows)
    second = m.extract_fresh(runmap, tmp_path, "F2")
    assert [(r["task"], r["label"], r["batch"]) for r in second] == [(TASKS[0], "f2", "F2")]


def synthetic_session_calls(order, label, file_of=lambda i: "generic.py"):
    folders = [__import__("bench.optimizer_lab.live_pilot", fromlist=["folder"]).folder(t, label) for t in order]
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
    monkeypatch.setattr(l30, "check", lambda root, task, arm, fixture=l30.FIXTURE: (task != order[3], "ok"))
    runmap = {"sessions": {"p1a": {"transcript": "x", "order": order, "continues": {order[2]: 1}}}}
    rows = m.extract(runmap, tmp_path)
    assert [r["pos"] for r in rows] == [1, 2, 3, 4, 5, 6] and all(r["k"] == 2 and r["batch"] == "S" and r["kind"] == "grouped" for r in rows)
    assert [r["carried"] for r in rows] == [0, 1, 1, 1, 1, 1] and [r["accepted"] for r in rows] == [True, True, True, False, True, True]
    assert rows[2]["continues"] == 1 and rows[0]["continues"] == 0 and rows[0]["session"] == "p1a" and rows[0]["label"] == "session-p1a"
    assert [r["task"] for r in rows] == order and rows[0]["models"] == [m.MODEL]
    text = json.dumps(rows)
    assert "/w/" not in text and "generic.py" not in text and "transcript" not in text


def test_extract_stops_when_a_task_has_no_calls(monkeypatch, tmp_path):
    from bench.optimizer_lab import session_tokens as st
    monkeypatch.setattr(st, "load", lambda path, main_only=False: [{"blocks": [], "after": [], "usage": USAGE, "model": m.MODEL}])
    monkeypatch.setattr(l30, "check", lambda *a, **k: (True, "ok"))
    with pytest.raises(ValueError):
        m.extract({"sessions": {"p1a": {"transcript": "x", "order": EXP["p1a"]}}}, tmp_path)


# --- synthetic rows and M0' --------------------------------------------------------------------------------------
def synth_rows(k_fn=None, carried_fn=None, fresh_k=None):
    fk = fresh_k or (lambda t, rep: 4 + (TASKS.index(t) + rep) % 3)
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
    return fresh + grouped


def test_m0_accepts_the_registered_batch():
    r = m.m0(synth_rows())
    assert r["all_ok"] and r["complete"] and r["fresh_complete"] and r["launch_comparable"] and r["cache_identity"] and r["no_compaction"]
    assert r["unaccepted_judged"] == 0 and r["unaccepted_fresh"] == 0 and r["continuity_min"] >= 0.98


def mutated(fn):
    rows = copy.deepcopy(synth_rows())
    fn(rows)
    return rows


def test_m0_rejects_incomplete_or_wrong_sets():
    assert not m.m0(mutated(lambda rows: rows.remove(next(r for r in rows if r["kind"] == "fresh"))))["all_ok"]
    assert not m.m0(mutated(lambda rows: rows.append(dict(next(r for r in rows if r["kind"] == "fresh")))))["fresh_complete"]
    assert not m.m0(mutated(lambda rows: next(r for r in rows if r["kind"] == "fresh" and r["label"] == "f2").update(label="f1")))["fresh_complete"]
    assert not m.m0(mutated(lambda rows: next(r for r in rows if r["kind"] == "fresh").update(models=["other"])))["fresh_complete"]
    assert not m.m0(mutated(lambda rows: next(r for r in rows if r["kind"] == "fresh").update(k=1)))["fresh_complete"]
    assert not m.m0(mutated(lambda rows: rows.remove(next(r for r in rows if r["kind"] == "grouped" and r["pos"] == 6))))["complete"]
    assert not m.m0(mutated(lambda rows: next(r for r in rows if r["kind"] == "grouped").update(models=["x"])))["complete"]
    assert not m.m0(mutated(lambda rows: next(r for r in rows if r["kind"] == "grouped").update(k=1)))["complete"]

    def swap(rows):
        a = [r for r in rows if r["session"] == "p1a"]
        a[0]["task"], a[1]["task"] = a[1]["task"], a[0]["task"]
    assert not m.m0(mutated(swap))["complete"]
    assert not m.m0(mutated(lambda rows: next(r for r in rows if r["kind"] == "grouped" and r["session"] == "p2a").update(session="p9z")))["complete"]


@pytest.mark.parametrize("key,tol", [("ctx1", r22.CTX1_TOL), ("cw1", r22.CW1_TOL), ("ctx2", r22.CTX2_TOL)])
@pytest.mark.parametrize("sign", [1, -1])
def test_m0_launch_check_uses_the_registered_tolerances_in_both_directions(key, tol, sign):
    def shift(factor):
        def f(rows):
            r = next(x for x in rows if x["kind"] == "grouped" and x["pos"] == 1)
            r[key] = BASE[key] * (1 + sign * factor)
        return f
    assert m.m0(mutated(shift(tol * 0.9)))["launch_comparable"]
    assert not m.m0(mutated(shift(tol * 1.1)))["launch_comparable"]


def test_m0_launch_is_compared_with_the_median_of_the_same_tasks_two_solo_runs():
    def move(rows):
        r = next(x for x in rows if x["kind"] == "grouped" and x["pos"] == 1)
        for f in [x for x in rows if x["kind"] == "fresh" and x["task"] == r["task"]]:
            f["ctx1"] = f["ctx1"] * 2
    assert not m.m0(mutated(move))["launch_comparable"]

    def one_run_off(rows):                                      # the median of two runs is their mean: one run 2x off moves it by 50%
        r = next(x for x in rows if x["kind"] == "grouped" and x["pos"] == 1)
        f = next(x for x in rows if x["kind"] == "fresh" and x["task"] == r["task"])
        f["ctx1"] = f["ctx1"] * 1.0001
    assert m.m0(mutated(one_run_off))["launch_comparable"]


def test_m0_cache_gap_compaction_and_unaccepted_limits():
    assert not m.m0(mutated(lambda rows: next(r for r in rows if r["kind"] == "grouped").update(gap_max=r22.GAP_TOL + 1)))["cache_identity"]
    assert not m.m0(mutated(lambda rows: next(r for r in rows if r["kind"] == "grouped" and r["pos"] == 2).update(ctx1=50000)))["no_compaction"]

    def reject(n, pos=2, kind="grouped"):
        def f(rows):
            for r in [x for x in rows if x["kind"] == kind and (x["pos"] is None or x["pos"] >= pos)][:n]:
                r["accepted"] = False
        return f
    assert m.m0(mutated(reject(3)))["all_ok"] and not m.m0(mutated(reject(4)))["all_ok"]
    assert m.m0(mutated(reject(3, kind="fresh")))["all_ok"] and not m.m0(mutated(reject(4, kind="fresh")))["all_ok"]
    first = m.m0(mutated(lambda rows: [r.update(accepted=False) for r in rows if r["kind"] == "grouped" and r["pos"] == 1]))
    assert first["all_ok"] and first["unaccepted_judged"] == 0                # the first turn is not judged


# --- ranges, coverage and the gate -------------------------------------------------------------------------------
def sess(session, package, g, f, fhat):
    return {"family": "new", "session": session, "package": package, "g": {"calls": g, "total": g, "usd": g}, "f": {"calls": f, "total": f, "usd": f},
            "fhat": {"calls": fhat, "total": fhat, "usd": fhat}}


E = {"calls": 0.1, "total": 0.1, "usd": 0.1}


def test_the_range_and_the_truth_are_the_registered_formulas():
    out = m.score_sessions([sess("a", "p", 40.0, 100.0, 100.0)], E)["usd"]["rows"][0]
    assert out["low_pct"] == pytest.approx(56.0) and out["high_pct"] == pytest.approx(64.0) and out["point_pct"] == pytest.approx(60.0)
    assert out["truth_pct"] == pytest.approx(60.0) and out["inside"] and out["point_error_pts"] == pytest.approx(0.0)
    out = m.score_sessions([sess("a", "p", 40.0, 130.0, 100.0)], E)["usd"]["rows"][0]
    assert out["truth_pct"] == pytest.approx(100 * (1 - 40 / 130)) and out["inside"] is False and out["point_error_pts"] == pytest.approx(60 - 100 * (1 - 40 / 130))
    out = m.score_sessions([sess("a", "p", 40.0, 90.0, 100.0)], {"calls": 0.1, "total": 0.1, "usd": 1.0})["usd"]["rows"][0]
    assert out["low_pct"] == -np.inf and out["inside"]                          # an error bound of 1 or more has no lower end


def eight(inside_count, packages=("a", "b", "c", "d")):
    out = []
    for i in range(8):
        f = 100.0 if i < inside_count else 150.0
        out.append(sess(f"s{i}", packages[i // 2 % len(packages)], 40.0, f, 100.0))
    return out


def test_coverage_median_half_width_and_by_package():
    r = m.score_sessions(eight(7), E)["usd"]
    assert r["coverage"] == pytest.approx(7 / 8) and r["inside"] == 7 and r["n_sessions"] == 8 and r["n_packages"] == 4
    assert r["median_half_width"] == pytest.approx(4.0) and r["max_half_width"] == pytest.approx(4.0)
    assert r["coverage_by_package"] == {"a": 1.0, "b": 1.0, "c": 1.0, "d": 0.5} and r["median_abs_point_error"] == pytest.approx(0.0)


def test_the_gate_needs_sessions_packages_coverage_width_and_validity():
    ok = m.gate(m.score_sessions(eight(7), E), True)
    assert all(v["go"] for v in ok.values())
    assert not any(v["go"] for v in m.gate(m.score_sessions(eight(7), E), False).values())
    assert not any(v["coverage_ok"] for v in m.gate(m.score_sessions(eight(6), E), True).values())            # 6 of 8 = 75%
    assert not any(v["go"] for v in m.gate(m.score_sessions(eight(8)[:7], E), True).values())                  # 7 sessions
    assert not any(v["enough_sessions"] for v in m.gate(m.score_sessions(eight(8, ("a", "b", "c", "c")), E), True).values())   # 3 packages
    wide = m.gate(m.score_sessions(eight(8), {"calls": 0.6, "total": 0.6, "usd": 0.6}), True)                  # half-width 24 points
    assert wide["usd"]["width_ok"] is False and wide["total"]["width_ok"] is True and wide["calls"]["width_ok"] is False


def test_each_currency_has_its_own_limit_and_inclusive_boundaries():
    s = eight(8)
    for c, lim in m.LIMITS.items():
        e = lim / 40.0 * (1 - 1e-9)                                  # the width limit itself passes (floating point aside), 1% above fails
        r = m.score_sessions(s, {k: e for k in m.CURRENCIES})
        assert r[c]["median_half_width"] == pytest.approx(lim, rel=1e-6) and m.gate(r, True)[c]["width_ok"] is True
        r = m.score_sessions(s, {k: lim / 40.0 * 1.01 for k in m.CURRENCIES})
        assert m.gate(r, True)[c]["width_ok"] is False
    e = {"calls": 0.1, "total": 0.1, "usd": 0.1}
    assert m.gate(m.score_sessions(eight(8), e), True)["usd"]["coverage_ok"]
    nine = [sess(f"s{i}", "abcd"[i % 4], 40.0, 100.0 if i < 17 else 150.0, 100.0) for i in range(20)]            # 17 of 20 = 85%
    assert m.gate(m.score_sessions(nine, e), True)["usd"]["coverage_ok"] is True
    sixteen = [sess(f"s{i}", "abcd"[i % 4], 40.0, 100.0 if i < 16 else 150.0, 100.0) for i in range(20)]            # 16 of 20 = 80%
    assert m.gate(m.score_sessions(sixteen, e), True)["usd"]["coverage_ok"] is False


def test_verdict_lists_closed_and_failed_currencies():
    g = {"calls": {"go": False}, "total": {"go": True}, "usd": {"go": True}}
    assert m.verdict(g, True) == {"valid": True, "closed": ["total", "usd"], "failed": ["calls"]}
    assert m.verdict({c: {"go": False} for c in g}, False) == {"valid": False, "closed": [], "failed": ["calls", "total", "usd"]}


# --- end to end on synthetic rows --------------------------------------------------------------------------------------
def synth_resdir(tmp_path, rows=None):
    res = tmp_path / "res"
    res.mkdir()
    rows = rows or synth_rows()
    batches = {"F1": [r for r in rows if r["kind"] == "fresh" and r["batch"] == "F1"], "F2": [r for r in rows if r["kind"] == "fresh" and r["batch"] == "F2"],
               "S": [r for r in rows if r["kind"] == "grouped"]}
    (res / m.RUNS_FILE).write_text(json.dumps({"batches": {b: {"fixture": "pkgs30", "rows": v} for b, v in batches.items()}}))
    return res


def test_sessions_are_positions_2_to_6_with_the_mean_of_the_two_solo_runs_as_truth(tmp_path):
    rows = synth_rows()
    ss = m.sessions_of(rows)
    assert [s["session"] for s in ss] == list(EXP) and all(s["family"] == "new" for s in ss)
    first = ss[0]
    order = EXP["p1a"]
    solo = {t: [r for r in rows if r["kind"] == "fresh" and r["task"] == t] for t in TASKS}
    assert first["f"]["calls"] == pytest.approx(sum(np.mean([r["k"] for r in solo[t]]) for t in order[1:])) and first["g"]["calls"] == 20.0
    assert first["package"] == "einops"
    comp = [r13.assemble(r13.row_components(next(r for r in rows if r["session"] == "p1a" and r["pos"] == pos))) for pos in range(2, 7)]
    assert first["g"]["total"] == pytest.approx(sum(a["total"] for a in comp)) and first["g"]["usd"] == pytest.approx(sum(a["usd"] for a in comp))
    assert {s["package"] for s in ss} == {"einops", "jeepney", "networkx", "referencing"}


def test_score_runs_end_to_end_and_is_repeatable(tmp_path):
    res = synth_resdir(tmp_path)
    out = m.score(res)
    assert out["m0"]["all_ok"] and out["verdict"]["valid"] and set(out["currencies"]) == {"calls", "total", "usd"}
    assert all(v["n_sessions"] == 12 and v["n_packages"] == 4 for v in out["currencies"].values())
    assert out["constants"]["c6"] == 1.30 and out["constants"]["cap_usd"] == 20.0 and out["constants"]["model"] == "claude-sonnet-5-5"
    assert out["constants"]["e"] == m.frozen_e() and out["constants"]["limits"] == m.LIMITS
    assert sorted(out["verdict"]["closed"] + out["verdict"]["failed"]) == ["calls", "total", "usd"]
    json.dumps(out, default=float)
    assert m.score(res)["currencies"]["usd"]["rows"] == out["currencies"]["usd"]["rows"]


def test_an_invalid_batch_closes_nothing(tmp_path):
    rows = mutated(lambda rs: [r.update(accepted=False) for r in rs if r["kind"] == "grouped" and r["pos"] >= 2])
    out = m.score(synth_resdir(tmp_path, rows))
    assert out["m0"]["all_ok"] is False and out["verdict"]["closed"] == [] and out["verdict"]["valid"] is False


def test_the_command_line_extract_and_score(tmp_path, monkeypatch, capsys):
    import sys
    from bench.optimizer_lab import session_tokens as st
    calls = [{"usage": USAGE, "model": m.MODEL, "blocks": [], "after": []}] * 2
    monkeypatch.setattr(st, "load", lambda path, main_only=False: calls)
    monkeypatch.setattr(l30, "check", lambda *a, **k: (True, "ok"))
    (tmp_path / "runmap.json").write_text(json.dumps({"fresh": [{"task": TASKS[0], "label": "f1", "transcript": "x"}], "sessions": {}}))
    out = tmp_path / "runs.json"
    monkeypatch.setattr(sys, "argv", ["confirm_r30", "extract", "--runmap", str(tmp_path / "runmap.json"), "--workspace", str(tmp_path), "--out", str(out)])
    m.main()
    data = json.loads(out.read_text())
    assert set(data["batches"]) == {"F1"} and data["batches"]["F1"]["fixture"] == "pkgs30" and len(data["batches"]["F1"]["rows"]) == 1
    assert data["model"] == "claude-sonnet-5-5" and "transcript" not in json.dumps(data)


# --- closing the gaps found by the injected-fault check ----------------------------------------------------------------
def test_a_cache_miss_between_turns_is_counted_from_the_previous_turns_last_context(monkeypatch, tmp_path):
    from bench.optimizer_lab import session_tokens as st
    order = EXP["p1a"]
    calls = synthetic_session_calls(order, "p1a")
    calls[1] = dict(calls[1], usage=dict(USAGE, cache_creation_input_tokens=50, cache_read_input_tokens=60000))      # the context at the end of turn 1
    calls[2] = dict(calls[2], usage=dict(USAGE, cache_creation_input_tokens=50, cache_read_input_tokens=0))          # the first call of turn 2 reads nothing
    monkeypatch.setattr(st, "load", lambda path, main_only=False: calls)
    monkeypatch.setattr(l30, "check", lambda *a, **k: (True, "ok"))
    rows = m.extract({"sessions": {"p1a": {"transcript": "x", "order": order}}}, tmp_path)
    assert [r["misses"] for r in rows][:3] == [0, 1, 0]


def test_m0_needs_the_positions_one_two_three_and_each_gate_alone_blocks_all_ok():
    def dup(rows):
        a = [r for r in rows if r["session"] == "p1a"]
        a[1]["pos"] = 1
    r = m.m0(mutated(dup))
    assert r["complete"] is False and r["all_ok"] is False
    gap = m.m0(mutated(lambda rows: next(x for x in rows if x["kind"] == "grouped").update(gap_max=r22.GAP_TOL + 1)))
    assert gap["cache_identity"] is False and gap["all_ok"] is False and gap["launch_comparable"] and gap["no_compaction"]
    cmp_ = m.m0(mutated(lambda rows: next(x for x in rows if x["kind"] == "grouped" and x["pos"] == 1).update(ctx1=1.0)))
    assert cmp_["launch_comparable"] is False and cmp_["all_ok"] is False


def test_the_range_ends_are_inclusive_in_binary_exact_numbers():
    low = m.score_sessions([sess("a", "p", 48.0, 64.0, 96.0)], {k: 0.5 for k in m.CURRENCIES})["usd"]["rows"][0]
    assert (low["truth_pct"], low["low_pct"], low["high_pct"], low["point_pct"]) == (25.0, 25.0, 75.0, 50.0) and low["inside"] is True
    high = m.score_sessions([sess("a", "p", 32.0, 128.0, 64.0)], {k: 0.5 for k in m.CURRENCIES})["usd"]["rows"][0]
    assert (high["truth_pct"], high["low_pct"], high["high_pct"]) == (75.0, 25.0, 75.0) and high["inside"] is True


def test_width_summaries_are_the_median_and_the_maximum_of_the_session_half_widths_and_the_limit_is_inclusive():
    ss = [sess("a", "p", 1.0, 2.0, 2.0), sess("b", "p", 2.0, 4.0, 2.0), sess("c", "q", 4.0, 8.0, 2.0)]        # half-widths 25, 50, 100 at e = 0.5
    r = m.score_sessions(ss, {k: 0.5 for k in m.CURRENCIES})["total"]
    assert r["median_half_width"] == 50.0 and r["max_half_width"] == 100.0
    exact = m.score_sessions([sess("a", "p", 1.0, 2.0, 2.0)], {k: 0.5 for k in m.CURRENCIES})
    assert exact["total"]["median_half_width"] == 25.0 and m.gate(exact, True)["total"]["width_ok"] is True      # the limit itself passes
    assert m.gate(exact, True)["usd"]["width_ok"] is False and m.gate(exact, True)["calls"]["width_ok"] is False


def test_an_error_bound_of_one_or_more_gives_an_unbounded_half_width():
    r = m.score_sessions([sess("a", "p", 40.0, 100.0, 100.0)], {k: 1.0 for k in m.CURRENCIES})["usd"]
    assert r["median_half_width"] == np.inf and m.gate({"usd": r}, True)["usd"]["width_ok"] is False


def test_the_point_error_is_signed_in_the_rows_and_absolute_in_the_median():
    ss = [sess("a", "p", 40.0, 100.0, 120.0), sess("b", "p", 40.0, 100.0, 80.0)]
    r = m.score_sessions(ss, E)["usd"]
    assert r["rows"][0]["point_error_pts"] == pytest.approx(100 * (1 - 40 / 120) - 60.0) and r["rows"][1]["point_error_pts"] == pytest.approx(100 * (1 - 40 / 80) - 60.0)
    assert r["rows"][0]["point_error_pts"] > 0 > r["rows"][1]["point_error_pts"]
    assert r["median_abs_point_error"] == pytest.approx(np.mean([abs(100 * (1 - 40 / 120) - 60.0), abs(100 * (1 - 40 / 80) - 60.0)]))


def test_the_command_line_extracts_both_batches_and_records_the_spend(tmp_path, monkeypatch):
    import sys
    from bench.optimizer_lab import session_tokens as st
    order = EXP["p1a"]
    monkeypatch.setattr(st, "load", lambda path, main_only=False: synthetic_session_calls(order, "p1a") if path == "sess" else [{"usage": USAGE, "model": m.MODEL, "blocks": [], "after": []}] * 2)
    monkeypatch.setattr(l30, "check", lambda *a, **k: (True, "ok"))
    (tmp_path / "runmap.json").write_text(json.dumps({"fresh": [{"task": TASKS[0], "label": "f1", "transcript": "x"}, {"task": TASKS[0], "label": "f2", "transcript": "x"}],
                                                      "sessions": {"p1a": {"transcript": "sess", "order": order}}}))
    out = tmp_path / "runs.json"
    monkeypatch.setattr(sys, "argv", ["confirm_r30", "extract", "--runmap", str(tmp_path / "runmap.json"), "--workspace", str(tmp_path), "--out", str(out),
                                      "--spend-usd", "1.23456"])
    m.main()
    data = json.loads(out.read_text())
    assert set(data["batches"]) == {"F1", "F2", "S"} and len(data["batches"]["S"]["rows"]) == 6 and data["spend_usd"] == {"F1": 1.2346, "F2": 1.2346, "S": 1.2346}
    assert "transcript" not in json.dumps(data)


def test_a_solo_row_of_an_unknown_task_or_two_runs_that_differ_around_the_session_launch():
    assert not m.m0(mutated(lambda rows: rows.append(dict(next(r for r in rows if r["kind"] == "fresh"), task="not_a_task"))))["fresh_complete"]

    def spread(rows):
        r = next(x for x in rows if x["kind"] == "grouped" and x["pos"] == 1)
        a, b = [x for x in rows if x["kind"] == "fresh" and x["task"] == r["task"]]
        a["ctx1"], b["ctx1"] = BASE["ctx1"] * (1 + 1.5 * r22.CTX1_TOL), BASE["ctx1"] * (1 - 1.5 * r22.CTX1_TOL)       # the median is the base: comparable
    assert m.m0(mutated(spread))["launch_comparable"]


# --- re-runs of sessions that failed the launch check (registered 2026-12-12, after scoring run 1 returned INVALID) ----------------------------
def test_a_rerun_label_is_the_session_label_plus_r_and_only_for_a_known_session():
    assert m.RERUN_BATCH == "R"
    assert m.is_rerun("p1ar") and m.is_rerun("p4cr") and not m.is_rerun("p1a") and not m.is_rerun("p9zr") and not m.is_rerun("r") and not m.is_rerun("p1arr")
    assert m.is_rerun("p1as") and m.is_rerun("p3bs") and not m.is_rerun("p9zs") and not m.is_rerun("p1at") and not m.is_rerun("p1bx") and not m.is_rerun("p1az") and not m.is_rerun("p4cz")


def test_extract_takes_first_batch_sessions_for_S_and_reruns_for_R(monkeypatch, tmp_path):
    from bench.optimizer_lab import session_tokens as st
    order = EXP["p1a"]
    calls = {"x": synthetic_session_calls(order, "p1a"), "y": synthetic_session_calls(order, "p1ar")}
    monkeypatch.setattr(st, "load", lambda path, main_only=False: calls[path])
    seen = []
    monkeypatch.setattr(l30, "check", lambda root, task, arm, fixture=l30.FIXTURE: (seen.append(arm) or True, "ok"))
    runmap = {"sessions": {"p1a": {"transcript": "x", "order": order}, "p1ar": {"transcript": "y", "order": order, "continues": {order[1]: 1}}}}
    first = m.extract(runmap, tmp_path)
    assert {r["session"] for r in first} == {"p1a"} and {r["batch"] for r in first} == {"S"} and set(seen) == {"p1a"}
    seen.clear()
    rerun = m.extract(runmap, tmp_path, m.RERUN_BATCH)
    assert len(rerun) == 6 and {r["session"] for r in rerun} == {"p1a"} and {r["label"] for r in rerun} == {"session-p1ar"} and {r["batch"] for r in rerun} == {"R"}
    assert set(seen) == {"p1ar"} and [r["task"] for r in rerun] == order and rerun[1]["continues"] == 1 and first[1]["continues"] == 0
    assert all(r["k"] == 2 for r in rerun) and [r["pos"] for r in rerun] == [1, 2, 3, 4, 5, 6]


def synth_resdir_with_reruns(tmp_path, rerun_sessions=("p1a", "p2c"), rerun_fn=None):
    """First batch for all twelve sessions; the named sessions re-run (rows keep the session name and get the label of the re-run and k = 7)."""
    rows = synth_rows()
    res = synth_resdir(tmp_path, rows)
    reruns = []
    for r in copy.deepcopy([x for x in rows if x["kind"] == "grouped" and x["session"] in rerun_sessions]):
        r.update(batch="R", label=f"session-{r['session']}r", k=7)
        reruns.append(r)
    if rerun_fn:
        rerun_fn(reruns)
    data = json.loads((res / m.RUNS_FILE).read_text())
    data["batches"]["R"] = {"fixture": "pkgs30", "rows": reruns}
    (res / m.RUNS_FILE).write_text(json.dumps(data))
    return res


def test_load_replaces_the_superseded_sessions_by_their_reruns(tmp_path):
    res = synth_resdir_with_reruns(tmp_path)
    rows = m.load(res)
    assert m.replaced_sessions(res) == ["p1a", "p2c"]
    gr = [r for r in rows if r["kind"] == "grouped"]
    assert len(gr) == 72 and sorted({r["session"] for r in gr}) == sorted(EXP)
    for s in ("p1a", "p2c"):
        mine = [r for r in gr if r["session"] == s]
        assert len(mine) == 6 and {r["batch"] for r in mine} == {"R"} and {r["label"] for r in mine} == {f"session-{s}r"} and {r["k"] for r in mine} == {7}
    assert {r["batch"] for r in gr if r["session"] not in ("p1a", "p2c")} == {"S"} and len([r for r in rows if r["kind"] == "fresh"]) == 48


def test_load_without_reruns_is_the_first_batch_and_replaces_nothing(tmp_path):
    res = synth_resdir(tmp_path)
    assert m.replaced_sessions(res) == [] and len(m.load(res)) == 48 + 72
    assert m.score(res)["replaced_sessions"] == []


def test_the_score_uses_the_rerun_rows_and_lists_the_replaced_sessions(tmp_path):
    res = synth_resdir_with_reruns(tmp_path)
    out = m.score(res)
    assert out["replaced_sessions"] == ["p1a", "p2c"] and out["m0"]["all_ok"]
    by = {r["session"]: r for r in out["currencies"]["calls"]["rows"]}
    (tmp_path / "base").mkdir()
    base = {r["session"]: r for r in m.score(synth_resdir(tmp_path / "base"))["currencies"]["calls"]["rows"]}
    assert by["p1a"]["point_pct"] != base["p1a"]["point_pct"] and by["p2c"]["point_pct"] != base["p2c"]["point_pct"]      # k = 7 instead of 4
    assert by["p3a"] == base["p3a"]


def test_a_first_batch_session_that_fails_the_launch_check_is_valid_once_it_is_replaced_by_a_passing_rerun(tmp_path):
    def break_first(rows):
        next(r for r in rows if r["session"] == "p2c" and r["pos"] == 1).update(ctx2=BASE["ctx2"] * 1.5)
    broken = mutated(break_first)
    assert m.m0(broken)["launch_comparable"] is False
    res = tmp_path / "res"
    res.mkdir()
    fresh = [r for r in broken if r["kind"] == "fresh"]
    gr = [r for r in broken if r["kind"] == "grouped"]
    fixed = [dict(copy.deepcopy(r), batch="R", label="session-p2cr", ctx2=BASE["ctx2"]) for r in gr if r["session"] == "p2c"]
    (res / m.RUNS_FILE).write_text(json.dumps({"batches": {"F1": {"rows": [r for r in fresh if r["batch"] == "F1"]}, "F2": {"rows": [r for r in fresh if r["batch"] == "F2"]},
                                                          "S": {"rows": gr}, "R": {"rows": fixed}}}))
    out = m.score(res)
    assert out["m0"]["launch_comparable"] is True and out["m0"]["all_ok"] is True and out["replaced_sessions"] == ["p2c"]


def test_a_rerun_that_fails_the_launch_check_again_leaves_the_batch_invalid(tmp_path):
    def break_again(reruns):
        next(r for r in reruns if r["session"] == "p2c" and r["pos"] == 1).update(ctx2=BASE["ctx2"] * 1.5)
    res = synth_resdir_with_reruns(tmp_path, rerun_fn=break_again)
    out = m.score(res)
    assert out["m0"]["launch_comparable"] is False and out["verdict"]["valid"] is False and out["verdict"]["closed"] == []


def test_the_command_line_extracts_the_rerun_batch_without_touching_the_first_batch(tmp_path, monkeypatch):
    import sys
    from bench.optimizer_lab import session_tokens as st
    order = EXP["p1a"]
    calls = {"x": synthetic_session_calls(order, "p1a"), "y": synthetic_session_calls(order, "p1ar")}
    monkeypatch.setattr(st, "load", lambda path, main_only=False: calls[path])
    monkeypatch.setattr(l30, "check", lambda *a, **k: (True, "ok"))
    (tmp_path / "runmap.json").write_text(json.dumps({"fresh": [], "sessions": {"p1a": {"transcript": "x", "order": order}, "p1ar": {"transcript": "y", "order": order}}}))
    out = tmp_path / "runs.json"
    monkeypatch.setattr(sys, "argv", ["confirm_r30", "extract", "--runmap", str(tmp_path / "runmap.json"), "--workspace", str(tmp_path), "--out", str(out)])
    m.main()
    data = json.loads(out.read_text())
    assert set(data["batches"]) == {"S", "R"} and {r["label"] for r in data["batches"]["S"]["rows"]} == {"session-p1a"}
    assert {r["label"] for r in data["batches"]["R"]["rows"]} == {"session-p1ar"} and {r["session"] for r in data["batches"]["R"]["rows"]} == {"p1a"}
    only_rerun = tmp_path / "runs2.json"
    (tmp_path / "runmap2.json").write_text(json.dumps({"fresh": [], "sessions": {"p1ar": {"transcript": "y", "order": order}}}))
    monkeypatch.setattr(sys, "argv", ["confirm_r30", "extract", "--runmap", str(tmp_path / "runmap2.json"), "--workspace", str(tmp_path), "--out", str(only_rerun)])
    m.main()
    assert set(json.loads(only_rerun.read_text())["batches"]) == {"R"}


def test_a_second_attempt_label_stands_for_the_session_it_replaces(monkeypatch, tmp_path):
    from bench.optimizer_lab import session_tokens as st
    order = EXP["p2c"]
    monkeypatch.setattr(st, "load", lambda path, main_only=False: synthetic_session_calls(order, "p2cs"))
    seen = []
    monkeypatch.setattr(l30, "check", lambda root, task, arm, fixture=l30.FIXTURE: (seen.append(arm) or True, "ok"))
    rows = m.extract({"sessions": {"p2cs": {"transcript": "z", "order": order}}}, tmp_path, m.RERUN_BATCH)
    assert {r["session"] for r in rows} == {"p2c"} and {r["label"] for r in rows} == {"session-p2cs"} and set(seen) == {"p2cs"}
    assert m.extract({"sessions": {"p2cs": {"transcript": "z", "order": order}}}, tmp_path) == []
