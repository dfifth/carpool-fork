"""Tests for the round-22 module (`baseline_estimate_r22`, addendum W): the carried-edit extraction on synthetic turns, the estimator, the
registered partitions, the validity check, the gates and the verdict on constructed records, an end-to-end scoring run on synthetic rows,
and the replay of the estimator on the stored flow counts of the seen batches."""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r22 as m

RES = Path("bench/optimizer_lab/results")


# --- extraction -------------------------------------------------------------------------------------------------
def call(*tools):
    return {"blocks": [{"type": "tool_use", "name": n, "input": i} for n, i in tools], "after": [], "usage": {}, "model": m.MODEL}


def test_turn_ops_keeps_file_tools_only_with_basenames():
    c = [call(("Read", {"file_path": "/w/a-1/solution.py"}), ("Grep", {"pattern": "x", "path": "/w/a-1/solution.py"})),
         call(("Edit", {"file_path": "/w/a-1/solution.py"}), ("Bash", {"command": "cat x.py"})),
         call(("MultiEdit", {"file_path": "/w/a-1/util.py"}), ("Write", {"file_path": "/w/new.py"})),
         {"blocks": [{"type": "text", "text": "ok"}, "plain"], "after": [], "usage": {}}]
    assert m.turn_ops(c) == [("Read", "solution.py"), ("Edit", "solution.py"), ("MultiEdit", "util.py"), ("Write", "new.py")]
    assert m.turn_ops([call(("Read", {}), ("Edit", {"file_path": ""}))]) == []


def test_carried_first_turn_is_zero_even_without_read():
    assert m.carried_by_turn([[("Edit", "a.py")]]) == [0]


def test_carried_counts_edit_without_read_after_an_earlier_read_edit_or_write():
    turns = [[("Read", "a.py"), ("Edit", "a.py"), ("Write", "w.py")],
             [("Edit", "a.py")],                       # read earlier, edited with no Read now: carried
             [("Edit", "w.py")],                       # written earlier: carried
             [("Edit", "a.py"), ("Edit", "w.py")]]     # both known: two
    assert m.carried_by_turn(turns) == [0, 1, 1, 2]


def test_carried_only_edit_earlier_counts_and_new_files_do_not():
    assert m.carried_by_turn([[("Edit", "a.py")], [("Edit", "a.py")]]) == [0, 1]
    assert m.carried_by_turn([[("Read", "a.py")], [("Edit", "b.py")]]) == [0, 0]


def test_carried_a_read_in_the_same_turn_cancels_it_and_duplicates_count_once():
    turns = [[("Read", "a.py")], [("Read", "a.py"), ("Edit", "a.py")], [("Edit", "a.py"), ("MultiEdit", "a.py"), ("Edit", "a.py")]]
    assert m.carried_by_turn(turns) == [0, 0, 1]


def test_carried_write_this_turn_is_not_an_edit_and_edit_tools_are_the_registered_two():
    assert m.EDIT_TOOLS == ("Edit", "MultiEdit")
    assert m.carried_by_turn([[("Read", "a.py")], [("Write", "a.py")]]) == [0, 0]
    assert m.carried_by_turn([[("Read", "a.py")], [("MultiEdit", "a.py")]]) == [0, 1]


def test_carried_is_by_basename_across_folders():
    assert m.carried_by_turn([[("Read", "solution.py")], [("Edit", "solution.py")], [("Edit", "solution.py")]]) == [0, 1, 1]


def test_flow_fields_counts():
    ops = [("Read", "a.py"), ("Read", "a.py"), ("Edit", "a.py"), ("Edit", "b.py"), ("MultiEdit", "c.py")]
    assert m.flow_fields(ops, 2) == {"carried": 2, "edit_files": 3, "edit_noread": 2, "read_files": 1}


def test_split_raw_assigns_calls_by_the_last_prompt():
    calls = [{"after": [{"text": "go in fA-1"}]}, {"after": []}, {"after": [{"text": "now fB-2 please"}]}, {"after": []}, {"after": []}]
    parts = m.split_raw(calls, [("a", "fA-1"), ("b", "fB-2")])
    assert [len(parts["a"]), len(parts["b"])] == [3, 2]
    assert parts["a"][0] is calls[0] and parts["b"][-1] is calls[-1]


# --- estimator -------------------------------------------------------------------------------------------------
def test_k5_is_calls_plus_one_per_carried_file_and_constants_are_registered():
    assert (m.C_CARRY, m.S_SESSION, m.Z90, m.SEED) == (1.0, 0.105, 1.645, 22022)
    assert np.array_equal(m.k5(np.array([3, 4]), np.array([1, 0])), np.array([4.0, 4.0]))
    assert np.array_equal(m.k5(np.array([3.0]), np.array([2.0]), 0.5), np.array([4.0]))


def test_gate_constants_are_the_registered_ones():
    assert m.P1_LIMITS == (0.10, 0.20) and m.P1G_LIMITS == (0.15, 0.30) and m.P2_BASE == (0.15, 0.35)
    assert (m.SAVE_PRINT, m.SAVE_HIGH, m.FALSE_MAX, m.DETECT_MIN, m.MIN_CASES) == (0.15, 0.25, 0.10, 0.60, 10)
    assert (m.COVER_MIN, m.HALF_WIDTH_MAX, m.D1_RANGE, m.D2_MIN) == (0.85, 0.25, (0.7, 1.4), 0.4)
    assert m.P6_LIMITS == {"total": (0.15, 0.25), "usd": (0.12, 0.25)} and m.SPEND_CAP == 20.0


# --- partitions ----------------------------------------------------------------------------------------------
def test_e_partitions_are_the_registered_seeds_and_follow_the_rule():
    tasks = m.confirm3_tasks()
    earlier = m.earlier_confirm3(tasks)
    s1 = m.find_seed_e(tasks, earlier, m.SEED_E["E1"])
    p1 = m.r13.partition(sorted(tasks), s1)
    s2 = m.find_seed_e(tasks, earlier + [p1], m.SEED_E["E2"])
    assert (s1, s2) == (20267976, 20268109)
    p = m.partitions_e()
    assert list(p["E1"].values()) == p1 and list(p["E2"]) == list(m.LABELS["E2"])
    for b, prior in (("E1", earlier), ("E2", earlier + [p1])):
        parts = list(p[b].values())
        assert sorted(t for s in parts for t in s) == sorted(tasks)
        assert all(len(set(x) & set(y)) <= 3 for batch in prior for y in batch for x in parts)
    assert not any(a == b_ for a, b_ in zip(sum(p["E1"].values(), []), sum(earlier[-1], [])))  # not a trivial copy


def test_partition_ok_rejects_overlap_and_repeated_positions():
    a = [["t1", "t2", "t3", "t4", "t5", "t6"], ["u1", "u2", "u3", "u4", "u5", "u6"]]
    assert m.partition_ok([["t2", "t3", "t1", "x", "y", "z"]], [a]) is True
    assert m.partition_ok([["t1", "t2", "t3", "x", "y", "z"]], [a]) is False        # t1, t2, t3 at their old positions
    assert m.partition_ok([["t1", "t2", "t3", "t4", "y", "z"]], [a]) is False       # four shared tasks
    assert m.partition_ok([["x", "y", "z", "t4", "u9", "u8"]], [a]) is False        # t4 at its old position
    assert m.partition_ok([["x", "y", "z", "u9", "t4", "u8"]], [a]) is True


def test_f_partition_covers_the_fixture_with_two_modules_per_session():
    ids = sorted(json.loads((m.SPREAD20 / "tasks.json").read_text()))
    p = m.partition_f()
    assert list(p) == ["f1", "f2", "f3", "f4"] and sorted(t for s in p.values() for t in s) == ids
    for s in p.values():
        mods = [t.rsplit("_", 1)[0] for t in s]
        assert len(s) == 6 and len(set(mods)) == 2 and sorted(mods.count(x) for x in set(mods)) == [2, 4]
        assert m.shared_positions(s) == 4
    assert m.SEED_F == 20269001 and m.partition_f(m.SEED_F) == p and m.partition_f(1) != p
    assert m.expected_partitions()["F"] == p


def test_shared_positions():
    assert m.shared_positions(["a_a", "b_a", "a_b", "b_b", "a_c", "a_d"]) == 4
    assert m.shared_positions(["a_a", "b_a", "c_a"]) == 0


# --- M0 -------------------------------------------------------------------------------------------------------
def synth_batch(batch: str, k_fn=None, carried_fn=None):
    """Complete synthetic rows for one batch: the fresh rows of two runs per task plus grouped rows in the registered order."""
    exp = m.expected_partitions()[batch]
    fresh, gr = [], []
    tasks = sorted(t for o in exp.values() for t in o)
    base = {"inp": 100, "cw": 24000, "cr": 60000, "out": 900, "ctx1": 72300, "cw1": 24300, "ctx2": 87000, "cw2": 500, "ctx_last": 90000,
            "misses": 0, "gap_max": 5, "models": [m.MODEL], "accepted": True, "continues": 0}
    for t in tasks:
        for rep in ("r1", "r2"):
            fresh.append({"kind": "fresh", "task": t, "label": rep, "session": None, "pos": None, "k": 5} | base)
    for label, order in exp.items():
        for pos, t in enumerate(order, 1):
            k = k_fn(label, pos) if k_fn else 4
            c = carried_fn(label, pos) if carried_fn else (0 if pos == 1 else 1)
            gr.append({"kind": "grouped", "batch": batch, "task": t, "label": f"session-{label}", "session": label, "pos": pos, "k": k,
                       "carried": c, "edit_files": 1, "edit_noread": c, "read_files": 0} | {x: y for x, y in base.items()})
    return fresh, gr


def test_m0_accepts_a_complete_batch_and_a_rerun_label():
    fresh, gr = synth_batch("E1")
    exp = m.expected_partitions()["E1"]
    out = m.m0_batch(fresh + gr, exp)
    assert out["all_ok"] and out["complete"] and out["launch_comparable"] and out["cache_identity"] and out["unaccepted"] == 0
    for r in gr:
        if r["session"] == "e1b":
            r["session"] = "e1br"
    assert m.m0_batch(fresh + gr, exp)["complete"]


@pytest.mark.parametrize("fault", ["missing_session", "wrong_order", "wrong_model", "gap", "ctx1", "cw1", "ctx2", "one_call", "missing_pos"])
def test_m0_rejects_each_fault(fault):
    fresh, gr = synth_batch("F")
    exp = m.expected_partitions()["F"]
    if fault == "missing_session":
        gr = [r for r in gr if r["session"] != "f4"]
    elif fault == "wrong_order":
        a, b = [r for r in gr if r["session"] == "f1" and r["pos"] in (2, 3)]
        a["task"], b["task"] = b["task"], a["task"]
    elif fault == "wrong_model":
        gr[7]["models"] = ["other"]
    elif fault == "gap":
        gr[3]["gap_max"] = m.GAP_TOL + 1
    elif fault == "ctx1":
        next(r for r in gr if r["pos"] == 1)["ctx1"] *= 1.02
    elif fault == "cw1":
        next(r for r in gr if r["pos"] == 1)["cw1"] *= 1.03
    elif fault == "ctx2":
        next(r for r in gr if r["pos"] == 1)["ctx2"] *= 1.03
    elif fault == "one_call":
        gr[9]["k"] = 1
    elif fault == "missing_pos":
        gr = [r for r in gr if not (r["session"] == "f2" and r["pos"] == 6)]
    assert not m.m0_batch(fresh + gr, exp)["all_ok"]


def test_m0_reports_unaccepted_and_continues_without_failing():
    fresh, gr = synth_batch("E2")
    gr[5]["accepted"], gr[6]["continues"] = False, 2
    out = m.m0_batch(fresh + gr, m.expected_partitions()["E2"])
    assert out["all_ok"] and out["unaccepted"] == 1 and out["continues"] == 2


# --- task-level quantities and gates --------------------------------------------------------------------------
def rec(session, error, k, e, f, priced=(0.05, 0.03)):
    k, e, f = np.array(k, float), np.array(e, float), np.array(f, float)
    f_hat = k + e
    truth = f_hat / (1.0 + error)
    truth = truth * (f.sum() / truth.sum()) if False else truth
    return {"session": session, "k": k, "e": e, "truth_t": truth, "f_hat": f_hat, "error": float(f_hat.sum() / truth.sum() - 1),
            "k0_error": float(k.sum() / truth.sum() - 1), "priced": {"total": priced[0], "usd": priced[1]}}


def consistent_rec(session, shift=0.0, priced=(0.05, 0.03)):
    """Three 'high saving' turns (k 3, e 1, f 4.2) and two 'no saving' turns (k 4, e 0, f 4): D1 1.2, D2 1; truth scaled by 1 + shift."""
    k = [3, 3, 3, 4, 4]
    e = [1, 1, 1, 0, 0]
    f = np.array([4.2, 4.2, 4.2, 4.0, 4.0]) * (1.0 + shift)
    f_hat = np.array(k) + np.array(e)
    return {"session": session, "k": np.array(k, float), "e": np.array(e, float), "truth_t": f, "f_hat": f_hat.astype(float),
            "error": float(f_hat.sum() / f.sum() - 1), "k0_error": float(np.sum(k) / f.sum() - 1), "priced": {"total": priced[0], "usd": priced[1]}}


def comp_cases(recs, factor):
    return [{"truth_t": r["truth_t"], "est": {e: r["truth_t"] * factor for e in ("K0", "K2", "K4", "E0h", "E10")}} for r in recs]


M0_OK = {b: {"all_ok": True} for b in m.BATCHES}
AA = (0.12, 0.30)


def scenario(shifts=None, factor=1.15, priced=(0.05, 0.03), m0=None):
    shifts = shifts or {}
    recs = {b: [consistent_rec(f"{b}{i}", shifts.get(b, 0.0), priced) for i in range(4)] for b in m.BATCHES}
    comps = {b: comp_cases(recs[b], factor) for b in m.BATCHES}
    return m.judge(recs, comps, AA, m0 or M0_OK)


def test_task_level_hand_example():
    r = [{"k": np.array([3.0, 4.0, 3.0, 5.0]), "e": np.array([1.0, 0.0, 1.0, 1.0]), "truth_t": np.array([4.2, 4.0, 3.6, 6.0])}]
    t = m.task_level(r)
    assert t["n"] == 4 and t["n_low"] == 1 and t["n_high"] == 1 and t["false_share"] == 0.0 and t["detect_share"] == 1.0
    assert t["sum_e"] == 3.0 and abs(t["sum_f_minus_g"] - 2.8) < 1e-9 and abs(t["d1_ratio"] - 2.8 / 3.0) < 1e-9
    assert np.allclose(t["errors"], np.array([4.0, 4.0, 4.0, 6.0]) / np.array([4.2, 4.0, 3.6, 6.0]) - 1)
    assert t["d2_corr"] is not None and -1 <= t["d2_corr"] <= 1


def test_task_level_without_carried_files_has_no_correlation_or_ratio():
    t = m.task_level([{"k": np.array([3.0, 4.0]), "e": np.array([0.0, 0.0]), "truth_t": np.array([3.0, 4.0])}])
    assert t["d1_ratio"] is None and t["d2_corr"] is None and t["false_share"] == 0.0


def test_supported_when_every_gate_holds():
    j = scenario()
    assert j["verdict"] == "SUPPORTED" and j["valid"]
    assert all(j[g]["passes"] for g in ("P1", "P1g", "P2", "P3", "P4", "P5", "P6", "D1", "D2"))
    assert j["P4"]["coverage"] == 1.0 and abs(j["P4"]["half_width"] - (np.exp(1.645 * 0.105) - 1)) < 1e-12
    assert j["P3"]["n_low"] == 24 and j["P3"]["n_high"] == 36


def test_p1_fails_when_the_session_error_is_large_and_the_verdict_follows():
    j = scenario({"F": 0.35})       # F's truth 35% above the estimate: error about -26%
    assert not j["P1"]["passes"] and not j["P1g"]["passes"] and j["verdict"] in ("CANDIDATE", "NOT SUPPORTED")
    j2 = scenario({"E1": 0.35, "E2": 0.35})
    assert j2["verdict"] == "NOT SUPPORTED" and not j2["candidate_reading_E"]["candidate"]


def test_candidate_when_e_holds_and_f_fails_the_guard():
    j = scenario({"F": 0.40})
    assert j["verdict"] == "CANDIDATE" and j["candidate_reading_E"]["candidate"] and not j["P1g"]["passes"]


def test_not_informative_when_a_batch_is_invalid():
    bad = dict(M0_OK, F={"all_ok": False})
    assert scenario(m0=bad)["verdict"] == "NOT INFORMATIVE"


def test_p5_needs_k5_to_beat_every_comparator():
    assert not scenario(factor=1.01)["P5"]["passes"] and scenario(factor=1.01)["verdict"] != "SUPPORTED"
    j = scenario(factor=1.15)
    assert j["P5"]["passes"] and set(j["P5"]["beats"]) == {"K0", "E0h", "K2", "K4"}


def test_p6_priced_chain_limits_total_and_dollars():
    assert not scenario(priced=(0.16, 0.03))["P6"]["passes"]
    assert not scenario(priced=(0.05, 0.13))["P6"]["passes"]
    assert scenario(priced=(0.15, 0.12))["P6"]["passes"]
    assert not scenario(priced=(0.05, 0.03))["P6"]["priced"]["total"]["p90"] > 0.25


def test_p3_needs_ten_cases_in_each_group():
    recs = {b: [consistent_rec(f"{b}{i}") for i in range(1)] for b in m.BATCHES}
    j = m.judge(recs, {b: comp_cases(recs[b], 1.15) for b in m.BATCHES}, AA, M0_OK)      # 3 sessions: 6 low, 9 high
    assert j["P3"]["n_low"] == 6 and not j["P3"]["passes"] and j["verdict"] != "SUPPORTED"


def test_p3_false_saving_share_over_ten_percent_fails():
    def noisy(session):
        r = consistent_rec(session)
        r["k"], r["e"] = np.array([4.0, 4.0, 4.0, 4.0, 4.0]), np.array([1.0, 1.0, 0.0, 0.0, 0.0])    # two printed savings with f = 4.2 (true 5%)
        r["truth_t"] = np.array([4.2, 4.2, 4.0, 4.0, 4.0])
        r["f_hat"] = r["k"] + r["e"]
        r["error"] = float(r["f_hat"].sum() / r["truth_t"].sum() - 1)
        return r
    recs = {b: [noisy(f"{b}{i}") for i in range(4)] for b in m.BATCHES}
    j = m.judge(recs, {b: comp_cases(recs[b], 1.15) for b in m.BATCHES}, AA, M0_OK)
    assert j["P3"]["false_share"] > m.FALSE_MAX and not j["P3"]["false_passes"] and not j["P3"]["passes"]


def test_d1_and_d2_fail_when_the_carried_count_is_unrelated():
    def flat(session):
        r = consistent_rec(session)
        r["truth_t"] = r["k"].copy()          # the fresh run made the calls the grouped turn made: no saving, whatever e says
        r["f_hat"] = r["k"] + r["e"]
        r["error"] = float(r["f_hat"].sum() / r["truth_t"].sum() - 1)
        return r
    recs = {b: [flat(f"{b}{i}") for i in range(4)] for b in m.BATCHES}
    j = m.judge(recs, {b: comp_cases(recs[b], 1.15) for b in m.BATCHES}, AA, M0_OK)
    assert not j["D1"]["passes"] and not j["D2"]["passes"] and j["verdict"] != "SUPPORTED"


def test_p2_limits_use_the_aa_floor_when_it_is_larger():
    j = scenario()
    assert j["P2"]["limits"] == [0.15, 0.35] or j["P2"]["limits"] == [max(0.15, AA[0]), max(0.35, AA[1])]
    assert j["P2"]["limits"] == [0.15, 0.35]
    j2 = m.judge({b: [consistent_rec(f"{b}{i}") for i in range(4)] for b in m.BATCHES},
                 {b: comp_cases([consistent_rec(f"{b}{i}") for i in range(4)], 1.15) for b in m.BATCHES}, (0.2, 0.5), M0_OK)
    assert j2["P2"]["limits"] == [0.2, 0.5]


def test_interval_coverage_uses_the_registered_session_constant():
    j = scenario({"E1": 0.25})       # truth 25% above f_hat: log error 0.22 > 1.645 * 0.105 = 0.1727, four of 12 sessions miss
    assert abs(j["P4"]["coverage"] - 8 / 12) < 1e-12 and not j["P4"]["passes"]


# --- end to end on synthetic rows -----------------------------------------------------------------------------
def synth_resdir(tmp_path, k_fn=None, carried_fn=None, drop=None):
    res = tmp_path / "res"
    res.mkdir()
    for f in ("baseline-estimate-r13-runs.json", "baseline-estimate-r15-runs.json", "baseline-estimate-r16-runs.json", "baseline-estimate-r20-runs.json",
              "prior-art-call-count.json"):
        shutil.copy(RES / f, res / f)
    seen = r21.load_batches(res)
    batches = {}
    for b in m.BATCHES:
        fresh, gr = synth_batch(b, k_fn, carried_fn)
        real = [r for r in seen[m.BASE[b]] if r["kind"] == "fresh"]
        # use the real fresh rows of the base fixture so that launch counters and tokens are real; keep the synthetic grouped rows
        tmpl = {}
        for t in sorted({r["task"] for r in real}):
            same = [r for r in real if r["task"] == t]
            tmpl[t] = {key: float(np.median([r[key] for r in same])) for key in ("inp", "cw", "cr", "out", "ctx1", "cw1", "ctx2", "cw2", "ctx_last")}
        new = []
        for g in gr:
            t = tmpl[g["task"]]
            row = copy.deepcopy(g)
            for key in ("inp", "cw", "cr", "out", "ctx1", "cw1", "ctx2", "cw2", "ctx_last"):
                row[key] = t[key]
            new.append(row)
        batches[b] = {"fixture": m.FIXTURE_OF[b], "rows": [r for r in new if not (drop and r["session"] == drop)]}
    (res / m.RUNS_FILE).write_text(json.dumps({"batches": batches}))
    return res


def test_score_runs_end_to_end_on_synthetic_rows(tmp_path):
    res = synth_resdir(tmp_path)
    prior = json.loads((res / "prior-art-call-count.json").read_text())
    out = m.score(prior, res)
    assert out["verdict"] in ("SUPPORTED", "CANDIDATE", "NOT SUPPORTED", "NOT INFORMATIVE")
    assert out["gates"]["valid"] and set(out["m0"]) == set(m.BATCHES) and all(v["all_ok"] for v in out["m0"].values())
    assert out["gates"]["P4"]["n_sessions"] == 12 and len(out["descriptive"]["sessions"]) == 12
    assert set(out["descriptive"]["c_sensitivity"]["F"]) == {"0.5", "1", "1.17"}
    assert set(out["gates"]["P5"]["comparators"]) == {"K0", "K2", "K4", "E0h", "E10"}
    json.dumps(out, default=float)
    assert m.score(prior, res)["gates"]["P5"]["comparators"] == out["gates"]["P5"]["comparators"]       # seeded: repeatable


def test_score_is_not_informative_when_a_session_is_missing(tmp_path):
    res = synth_resdir(tmp_path)
    data = json.loads((res / m.RUNS_FILE).read_text())
    data["batches"]["F"]["rows"] = [r for r in data["batches"]["F"]["rows"] if r["session"] != "f4"]
    (res / m.RUNS_FILE).write_text(json.dumps(data))
    prior = json.loads((res / "prior-art-call-count.json").read_text())
    out = m.score(prior, res)
    assert out["verdict"] == "NOT INFORMATIVE" and out["gates"] == {"valid": False} and not out["m0"]["F"]["complete"] and out["m0"]["E1"]["all_ok"]


# --- extraction on a synthetic transcript ------------------------------------------------------------------------
def test_extract_and_flow_on_a_synthetic_transcript(monkeypatch, tmp_path):
    from bench.optimizer_lab import live_pilot as lp
    from bench.optimizer_lab import session_tokens as st
    exp = m.expected_partitions()["E1"]["e1a"]
    folders = [lp.folder(t, "e1a") for t in exp]
    calls = []
    for i, t in enumerate(exp):
        first = {"blocks": [{"type": "tool_use", "name": "Read" if i == 0 else "Grep", "input": {"file_path": f"/w/{folders[i]}/solution.py"}}],
                 "after": [], "usage": {"input_tokens": 10, "cache_creation_input_tokens": 100 + i, "cache_read_input_tokens": 1000 + i, "output_tokens": 5}, "model": m.MODEL}
        edit = {"blocks": [{"type": "tool_use", "name": "Edit", "input": {"file_path": f"/w/{folders[i]}/solution.py"}}],
                "after": [{"text": f"next task in {folders[i + 1]}"}] if i + 1 < len(exp) else [],
                "usage": {"input_tokens": 10, "cache_creation_input_tokens": 50, "cache_read_input_tokens": 1200 + i, "output_tokens": 7}, "model": m.MODEL}
        calls += [first, edit]
    monkeypatch.setattr(st, "load", lambda path, main_only=False: calls)
    monkeypatch.setattr(lp, "check", lambda *a, **k: (True, "ok"))
    runmap = {"sessions": {"e1a": {"transcript": "x", "order": exp, "continues": {exp[2]: 1}}}}
    rows = m.extract(runmap, tmp_path, m.CONFIRM3, "E1")
    assert [r["pos"] for r in rows] == [1, 2, 3, 4, 5, 6] and all(r["k"] == 2 and r["batch"] == "E1" for r in rows)
    assert [r["carried"] for r in rows] == [0, 1, 1, 1, 1, 1] and [r["read_files"] for r in rows] == [1, 0, 0, 0, 0, 0]
    assert rows[2]["continues"] == 1 and rows[0]["continues"] == 0 and all(r["accepted"] for r in rows) and rows[0]["session"] == "e1a"
    assert rows[0]["label"] == "session-e1a" and rows[0]["models"] == [m.MODEL]
    flow = m.extract_flow(runmap, "E1")
    assert [f["carried"] for f in flow] == [0, 1, 1, 1, 1, 1] and all(f["k"] == 2 for f in flow)
    text = json.dumps(rows) + json.dumps(flow)
    assert "/w/" not in text and "solution.py" not in text


def test_extract_stops_when_a_task_has_no_calls(monkeypatch, tmp_path):
    from bench.optimizer_lab import live_pilot as lp
    from bench.optimizer_lab import session_tokens as st
    exp = m.expected_partitions()["F"]["f1"]
    calls = [{"blocks": [], "after": [], "usage": {}, "model": m.MODEL}]
    monkeypatch.setattr(st, "load", lambda path, main_only=False: calls)
    monkeypatch.setattr(lp, "check", lambda *a, **k: (True, "ok"))
    with pytest.raises(ValueError):
        m.extract({"sessions": {"f1": {"transcript": "x", "order": exp}}}, tmp_path, m.SPREAD20, "F")


# --- the seen batches ----------------------------------------------------------------------------------------------
def test_seen_replay_reproduces_the_development_numbers():
    flow = json.loads((RES / m.FLOW_FILE).read_text())["rows"]
    assert len(flow) == 96 and {f["batch"] for f in flow} == {"A", "B", "C", "D"}
    rep = m.seen_replay(r21.load_batches(RES), flow)
    assert rep["confirm3"]["n_sessions"] == 12 and rep["spread20"]["n_sessions"] == 4
    assert (rep["confirm3"]["k5"]["median"], rep["confirm3"]["k5"]["p90"]) == (0.10101, 0.134815)
    assert (rep["spread20"]["k5"]["median"], rep["spread20"]["k5"]["p90"]) == (0.099114, 0.137865)
    assert abs(rep["log_residual_rms_all"] - m.S_SESSION) < 0.0005
    assert rep["confirm3"]["k0"]["median"] > 0.3 and rep["spread20"]["k0"]["median"] < 0.1
    assert [f["carried"] for f in flow if f["pos"] == 1] == [0] * 16


def test_flow_file_has_counts_only():
    text = (RES / m.FLOW_FILE).read_text()
    for bad in ("/home", "/tmp", "/root", "transcript", "agent-", "solution.py"):
        assert bad not in text
    rows = json.loads(text)["rows"]
    assert all(set(r) == {"batch", "session", "task", "pos", "k", "carried", "edit_files", "edit_noread", "read_files"} for r in rows)


# --- gaps found by the injected-fault check ----------------------------------------------------------------------
def test_registered_seeds_and_a_read_with_only_a_path_key():
    assert m.SEED_E == {"E1": 20267001, "E2": 20268001} and m.SEED_F == 20269001
    assert m.turn_ops([call(("Read", {"path": "/w/x.py"}))]) == [("Read", "x.py")]


def test_m0_rejects_a_duplicated_session_and_uses_the_median_of_the_fresh_runs():
    fresh, gr = synth_batch("E1")
    exp = m.expected_partitions()["E1"]
    dup = [dict(r, session="e1br") for r in gr if r["session"] == "e1b"]
    assert not m.m0_batch(fresh + gr + dup, exp)["complete"]
    # two fresh runs per task that differ: the first task's grouped launch sits on their median, 1.2% above the lower run
    for r in fresh:
        if r["label"] == "r2":
            r["ctx1"] = 74000
    for r in gr:
        if r["pos"] == 1:
            r["ctx1"] = 73150
    out = m.m0_batch(fresh + gr, exp)
    assert out["launch_comparable"] and out["all_ok"]


def test_session_records_use_positions_two_to_six_carried_counts_and_the_fresh_mean():
    fresh, gr = synth_batch("E1", k_fn=lambda label, pos: 3, carried_fn=lambda label, pos: 0 if pos == 1 else (2 if pos == 2 else 0))
    for r in gr:
        r["edit_noread"] = 7
    recs = m.session_records(fresh + gr)
    assert len(recs) == 4 and all(len(r["k"]) == 5 for r in recs)
    for r in recs:
        assert list(r["e"]) == [2, 0, 0, 0, 0] and list(r["f_hat"]) == [5, 3, 3, 3, 3] and list(r["truth_t"]) == [5] * 5
        assert abs(r["error"] - (17 / 25 - 1)) < 1e-12 and abs(r["k0_error"] - (15 / 25 - 1)) < 1e-12
    hi = m.session_records(fresh + gr, 0.5)
    assert all(abs(x["error"] - (16 / 25 - 1)) < 1e-12 and "priced" not in x for x in hi)


def test_priced_chain_matches_an_independent_computation(tmp_path):
    res = synth_resdir(tmp_path, k_fn=lambda label, pos: 4, carried_fn=lambda label, pos: 0 if pos == 1 else 1)
    rows = m.load(res)["F"]
    recs = m.session_records(rows)
    sess = r13.session_rows(rows)
    fresh = r21.fresh_by_task(rows)
    for rec in recs:
        rs = sess[rec["session"]]
        launch = r13.launch_of(rs[0])
        est = {"total": 0.0, "usd": 0.0}
        truth = {"total": 0.0, "usd": 0.0}
        for r in rs[1:]:
            a = r13.assemble(m.r14.e8_components(r, launch, 5.0))
            mq = r13.mean_quantities([r13.assemble(r13.row_components(x)) for x in fresh[r["task"]]])
            for q in est:
                est[q] += a[q]
                truth[q] += mq[q]
        for q in est:
            assert abs(rec["priced"][q] - (est[q] / truth[q] - 1)) < 1e-12


def test_task_level_printed_share_boundaries_and_the_correlation():
    # k 6, e 1, f 6.3 (true saving 4.8%): prints 1 / 7 = 14.3%, below 15%; k 3.6, e 1, f 4.0 (true saving 10%): prints 21.7%, a false saving
    r = [{"k": np.array([6.0, 3.6, 3.0, 4.0]), "e": np.array([1.0, 1.0, 1.0, 0.0]), "truth_t": np.array([6.3, 4.0, 4.0, 4.0])}]
    t = m.task_level(r)
    assert t["n_low"] == 3 and t["n_high"] == 1 and abs(t["false_share"] - 1 / 3) < 1e-12 and t["detect_share"] == 1.0
    f_minus_k = np.array([0.3, 0.4, 1.0, 0.0])
    assert abs(t["d2_corr"] - np.corrcoef(np.array([1.0, 1.0, 1.0, 0.0]), f_minus_k)[0, 1]) < 1e-12
    assert abs(t["d1_ratio"] - 1.7 / 3.0) < 1e-12


def comp_cases_by(recs, factors):
    return [{"truth_t": r["truth_t"], "est": {e: r["truth_t"] * factors.get(e, 1.15) for e in ("K0", "K2", "K4", "E0h", "E10")}} for r in recs]


def custom(session, k, e, f, priced=(0.05, 0.03)):
    k, e, f = np.array(k, float), np.array(e, float), np.array(f, float)
    f_hat = k + e
    return {"session": session, "k": k, "e": e, "truth_t": f, "f_hat": f_hat, "error": float(f_hat.sum() / f.sum() - 1),
            "k0_error": float(k.sum() / f.sum() - 1), "priced": {"total": priced[0], "usd": priced[1]}}


def run(recs, comps=None, m0=None):
    comps = comps or {b: comp_cases_by(recs[b], {}) for b in m.BATCHES}
    return m.judge(recs, comps, AA, m0 or M0_OK)


def e_session(i, b):
    return custom(f"{b}{i}", [3, 3, 3, 4, 4], [1, 1, 1, 0, 0], [4.0, 4.0, 4.0, 4.0, 4.0])


def test_guard_alone_blocks_supported_and_the_candidate_reading_remains():
    recs = {"E1": [e_session(i, "E1") for i in range(4)], "E2": [e_session(i, "E2") for i in range(4)],
            "F": [custom(f"F{i}", [3] * 5, [1] * 5, [4.734] * 5) for i in range(4)]}
    j = run(recs)
    assert j["P1"]["passes"] and j["P4"]["passes"] and j["P2"]["passes"] and j["P3"]["passes"] and j["P5"]["passes"] and j["P6"]["passes"]
    assert j["D1"]["passes"] and j["D2"]["passes"] and not j["P1g"]["passes"]
    assert j["verdict"] == "CANDIDATE"


def test_d2_alone_blocks_supported():
    def s(b, i):
        return custom(f"{b}{i}", [3, 3, 3, 6, 6], [1, 1, 1, 1, 1], [4.3, 4.3, 4.3, 6, 6])      # e constant: no correlation; D1 = 0.78
    recs = {b: [s(b, i) for i in range(4)] for b in m.BATCHES}
    j = run(recs)
    assert j["D1"]["passes"] and j["D2"]["corr"] is None and not j["D2"]["passes"]
    assert all(j[g]["passes"] for g in ("P1", "P1g", "P2", "P3", "P4", "P5", "P6"))
    assert j["verdict"] == "CANDIDATE" and j["candidate_reading_E"]["candidate"]


def test_candidate_needs_the_priced_chain_on_e():
    recs = {b: [e_session(i, b) for i in range(4)] for b in m.BATCHES}
    assert run(recs)["verdict"] == "SUPPORTED"
    bad = {b: [custom(f"{b}{i}", [3, 3, 3, 4, 4], [1, 1, 1, 0, 0], [4.0] * 5, priced=(0.20, 0.03)) for i in range(4)] for b in m.BATCHES}
    j = run(bad)
    assert not j["candidate_reading_E"]["P6_passes"] and j["verdict"] == "NOT SUPPORTED"


def test_p3_parts_are_judged_separately_and_need_ten_cases():
    # eight low-saving turns (fewer than ten) and twelve high ones that print: detection holds, the false-saving test lacks cases
    few_low = {b: [e_session(i, b) for i in range(1)] for b in m.BATCHES}
    j = run(few_low)
    assert j["P3"]["n_low"] == 6 and not j["P3"]["false_passes"]
    four = {"E1": [e_session(i, "E1") for i in range(4)], "E2": [], "F": []}
    j2 = run(four, {b: comp_cases_by(four[b], {}) for b in m.BATCHES}) if False else None
    # high-saving turns that print nothing (e = 0): the false-saving share is fine, the detection is not
    noprint = {b: [custom(f"{b}{i}", [3, 3, 3, 4, 4], [0, 0, 0, 0, 0], [4.0] * 5) for i in range(4)] for b in m.BATCHES}
    j3 = run(noprint)
    assert j3["P3"]["false_passes"] and not j3["P3"]["detect_passes"] and not j3["P3"]["passes"] and j3["P3"]["detect_share"] == 0.0
    # ten or more low-saving turns that print 15% or more (k 3.6, e 1, f 4.0): detection fine, the false-saving share is not
    false = {b: [custom(f"{b}{i}", [3, 3, 3, 3.6, 3.6], [1, 1, 1, 1, 1], [4.0] * 5) for i in range(4)] for b in m.BATCHES}
    j4 = run(false)
    assert j4["P3"]["detect_passes"] and not j4["P3"]["false_passes"] and not j4["P3"]["passes"]


def test_p5_needs_every_comparator_and_the_pooled_sessions():
    recs = {b: [e_session(i, b) for i in range(4)] for b in m.BATCHES}
    comps = {b: comp_cases_by(recs[b], {"K2": 1.0}) for b in m.BATCHES}          # K2 is exact: K5 (error 0.0 here) ties it
    j = run({b: [custom(f"{b}{i}", [3, 3, 3, 4, 4], [1, 1, 1, 0, 0], [4.2, 4.2, 4.2, 4.0, 4.0]) for i in range(4)] for b in m.BATCHES}, comps)
    assert not j["P5"]["beats"]["K2"] and j["P5"]["beats"]["K0"] and not j["P5"]["passes"]
    # a comparator that is only good on F: pooled over all twelve sessions K5 still beats it
    sess = {b: [custom(f"{b}{i}", [3, 3, 3, 4, 4], [1, 1, 1, 0, 0], [4.2, 4.2, 4.2, 4.0, 4.0]) for i in range(4)] for b in m.BATCHES}
    c2 = {b: comp_cases_by(sess[b], {} if b != "F" else {"K0": 1.0, "K2": 1.0, "K4": 1.0, "E0h": 1.0, "E10": 1.0}) for b in m.BATCHES}
    assert run(sess, c2)["P5"]["passes"]


def test_score_reproduces_the_comparators_and_the_aa_floor(tmp_path):
    res = synth_resdir(tmp_path, k_fn=lambda label, pos: 3 + (pos % 2), carried_fn=lambda label, pos: 0 if pos == 1 else 1)
    prior_art = json.loads((res / "prior-art-call-count.json").read_text())
    out = m.score(prior_art, res)
    seen = r21.load_batches(res)
    draws = r21.outside_draws(prior_art) | r21.fixture_draws(seen)
    rng = np.random.default_rng(m.SEED)
    rows = m.load(res)
    pooled = {e: [] for e in ("K0", "K2", "K4", "E0h", "E10")}
    for b in m.BATCHES:
        for c in r21.session_cases(rows[b], r21.prior_of(draws, m.FIXTURE_OF[b]), rng, priced=False):
            for e in pooled:
                pooled[e].append(float(c["est"][e].sum() / c["truth_t"].sum() - 1))
    for e, v in pooled.items():
        assert out["gates"]["P5"]["comparators"][e] == m._stats(v)
    aa = [r21.aa_floor(seen[b]) for b in ("A", "D")]
    assert out["gates"]["P2"]["aa"] == [float(np.mean([a[0] for a in aa])), float(np.mean([a[1] for a in aa]))]
    sens = out["descriptive"]["c_sensitivity"]["E1"]
    assert sens["0.5"]["median"] != sens["1.17"]["median"] and sens["0.5"]["median"] != sens["1"]["median"]


def test_extract_keeps_the_context_gap_between_task_turns(monkeypatch, tmp_path):
    from bench.optimizer_lab import live_pilot as lp
    from bench.optimizer_lab import session_tokens as st
    exp = m.expected_partitions()["F"]["f2"]
    folders = [lp.folder(t, "f2") for t in exp]
    calls, ctx = [], None
    for i, t in enumerate(exp):
        for j in range(2):
            cr = 10000 if ctx is None else (ctx - 200 if j == 0 else ctx)        # a 200-token gap at the first call of each later turn
            ctx = cr + 1
            calls.append({"blocks": [], "after": [{"text": f"go {folders[i + 1]}"}] if (j == 1 and i + 1 < len(exp)) else [],
                          "usage": {"input_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": cr, "output_tokens": 1}, "model": m.MODEL})
    monkeypatch.setattr(st, "load", lambda path, main_only=False: calls)
    monkeypatch.setattr(lp, "check", lambda *a, **k: (True, "ok"))
    rows = m.extract({"sessions": {"f2": {"transcript": "x", "order": exp}}}, tmp_path, m.SPREAD20, "F")
    assert rows[1]["gap_max"] == 200 and rows[0]["gap_max"] == 0


def test_candidate_reading_pools_both_e_batches_for_the_comparators():
    recs = {"E1": [e_session(i, "E1") for i in range(4)], "E2": [e_session(i, "E2") for i in range(4)],
            "F": [custom(f"F{i}", [3] * 5, [1] * 5, [4.734] * 5) for i in range(4)]}
    allk = {e: 1.0 for e in ("K0", "K2", "K4", "E0h", "E10")}
    comps = {"E1": comp_cases_by(recs["E1"], allk), "E2": comp_cases_by(recs["E2"], {e: 1.5 for e in allk}), "F": comp_cases_by(recs["F"], {})}
    j = run(recs, comps)
    assert j["candidate_reading_E"]["P5_passes"] and j["verdict"] == "CANDIDATE"
