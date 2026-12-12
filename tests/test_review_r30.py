"""Tests for the round 30 review (`bench/optimizer_lab/review_r30.py`): the Bash classifier, the file sets of a turn, the Bash-aware carried count, the
running-total check, the corrected spend, the gate's power, and the stored result (`results/review-r30.json`)."""
from __future__ import annotations

import json

import pytest

from bench.optimizer_lab import confirm_r30 as c30
from bench.optimizer_lab import review_r30 as m

RES = m.c30.RES


def bash(cmd):
    return {"type": "tool_use", "name": "Bash", "input": {"command": cmd}}


def tool(name, path):
    return {"type": "tool_use", "name": name, "input": {"file_path": path}}


def test_bash_kind_separates_edits_reads_and_the_rest():
    assert m.bash_kind("sed -i 's/a/b/' pkg/mod.py") == "edit"
    assert m.bash_kind("python - <<'X'\np = open('pkg/mod.py', 'w')\nX") == "edit"
    assert m.bash_kind("python -c \"import pathlib; pathlib.Path('m.py').write_text(s)\"") == "edit"
    assert m.bash_kind("cat > pkg/new.py <<'X'\nX") == "edit"
    assert m.bash_kind("cat pkg/mod.py") == "read" and m.bash_kind("sed -n '1,40p' pkg/mod.py") == "read"
    assert m.bash_kind("grep -n def pkg/mod.py") == "read"
    assert m.bash_kind("python run_tests.py") == "other" and m.bash_kind("ls -la") == "other"


def test_turn_work_collects_tool_and_bash_file_work():
    w = m.turn_work([{"blocks": [bash("cat a/x.py"), tool("Read", "/w/y.py"), {"type": "text", "text": "z.py"}]},
                     {"blocks": [bash("sed -i 's/1/2/' a/z.py"), tool("Edit", "/w/q.py"), bash("python run.py")]}])
    assert w["read"] == {"x.py", "y.py"} and w["edit"] == {"z.py", "q.py"} and w["tool_edit"] and w["bash_edit"]
    assert w["names"] == {"Bash": 3, "Read": 1, "Edit": 1} and w["kinds"] == {"read": 1, "edit": 1, "other": 1}
    w2 = m.turn_work([{"blocks": [bash("cat a.py")]}])
    assert not w2["tool_edit"] and not w2["bash_edit"] and w2["edit"] == set()


def test_carried_counts_files_edited_without_a_read_that_an_earlier_turn_touched():
    t = [m.turn_work([{"blocks": [bash("cat a.py")]}]),
         m.turn_work([{"blocks": [bash("sed -i 's/x/y/' a.py"), bash("sed -i 's/x/y/' b.py")]}]),     # a seen, b new
         m.turn_work([{"blocks": [bash("cat b.py"), bash("sed -i 's/x/y/' b.py")]}]),               # read in the turn
         m.turn_work([{"blocks": [tool("Edit", "/w/b.py"), tool("Write", "/w/a.py")]}])]            # both seen, no read
    assert m.carried(t) == [0, 1, 0, 2]
    t2 = [m.turn_work([{"blocks": [bash("sed -i 's/x/y/' c.py")]}]), m.turn_work([{"blocks": [bash("sed -i 's/y/z/' c.py")]}])]
    assert m.carried(t2) == [0, 1]                               # a file first touched by an edit is seen too


def test_posthoc_k6_adds_c6_to_judged_turns_with_a_carried_edit():
    rows = [{"kind": "fresh", "task": t, "k": k} for t, k in (("a", 4), ("a", 6), ("b", 5), ("b", 5), ("c", 2), ("c", 2))]
    rows += [{"kind": "grouped", "session": "p9a", "pos": p, "task": t, "k": k} for p, t, k in ((1, "a", 5), (2, "b", 4), (3, "c", 2))]
    turns = [m.turn_work([{"blocks": [bash("cat x.py")]}]), m.turn_work([{"blocks": [bash("sed -i 's/1/2/' x.py")]}]),
             m.turn_work([{"blocks": [bash("python run.py")]}])]
    out = m.posthoc_k6({"p9a": turns}, rows)
    s = out["sessions"][0]
    assert s["judged_turns_carried"] == 1
    g, f, fhat = 4 + 2, 5 + 2, 4 + m.C6 + 2                        # truth from the fresh means, fhat adds C6 at position 2 only
    assert s["truth_pct"] == pytest.approx(round(100 * (1 - g / f), 2)) and s["point_pct"] == pytest.approx(round(100 * (1 - g / fhat), 2))
    lo, hi = 100 * (1 - g * (1 + m.E_CALLS) / fhat), 100 * (1 - g * (1 - m.E_CALLS) / fhat)
    assert s["inside"] == (lo <= 100 * (1 - g / f) <= hi) and out["inside"] == int(s["inside"])
    late = [turns[0], turns[2], turns[1]]                            # the carried edit in the last turn: still counted
    rows2 = [dict(r, task={"b": "c", "c": "b"}.get(r["task"], r["task"]), k={2: 2, 3: 4}.get(r.get("pos"), r["k"])) if r["kind"] == "grouped" else r
             for r in rows]
    s2 = m.posthoc_k6({"p9a": late}, rows2)["sessions"][0]
    assert s2["judged_turns_carried"] == 1 and s2["point_pct"] == pytest.approx(round(100 * (1 - 6 / (6 + m.C6)), 2))


def test_running_total_ratios_are_one_for_a_running_total_and_not_for_increments():
    rows = [{"kind": "grouped", "label": "session-p9a", "pos": p, "inp": 0, "cw": 1000 * p, "cr": 0, "out": 0} for p in (1, 2, 3)]
    inc = [m.CLI_SCALE * m.r13.usd_of(1000 * p, 0, 0) for p in (1, 2, 3)]
    running = {("p9a", p): sum(inc[:p]) for p in (1, 2, 3)}
    assert m.running_total_ratios(running, rows)["p9a"] == pytest.approx([1.0, 1.0, 1.0])
    per_turn = {("p9a", p): inc[p - 1] for p in (1, 2, 3)}
    assert m.running_total_ratios(per_turn, rows)["p9a"][2] == pytest.approx(3 / 6)


def test_corrected_spend_takes_each_conversations_last_figure(monkeypatch):
    monkeypatch.setattr(m, "STAGES", {"sessions_stage_2": ("p1a",), "aborted_first_rerun_attempt": ("p1ar",), "second_rerun_attempt": ("p1as",)})
    entries = [{"label": "warm-up", "turn": 0, "cost": 0.04}, {"label": "t-f1", "turn": 1, "cost": 0.03}, {"label": "t-f2", "turn": 1, "cost": 0.02},
               {"label": "p1a", "turn": 1, "cost": 0.1}, {"label": "p1a", "turn": 2, "cost": 0.3}, {"label": "p1ar", "turn": 1, "cost": 0.05},
               {"label": "p1as", "turn": 1, "cost": 0.2}, {"label": "p1as", "turn": 2, "cost": 0.25}]
    out = m.corrected_spend(entries)
    assert out == {"solo_stages_0_and_1": 0.09, "sessions_stage_2": 0.3, "aborted_first_rerun_attempt": 0.05, "second_rerun_attempt": 0.25,
                   "ledger_total": 0.69, "as_logged": 0.99}


def test_gate_power_is_the_binomial_tail():
    g = m.gate_power(12, 0.85, (0.85, 0.90, 0.95))
    assert g["inside_needed"] == 11 and g["pass_probability"] == {"0.85": 0.4435, "0.90": 0.659, "0.95": 0.8816}
    assert m.gate_power(8, 0.85, (0.9,))["inside_needed"] == 7


# --- the stored result --------------------------------------------------------------------------------------------
STORED = json.loads((RES / "review-r30.json").read_text())


def test_the_stored_review_matches_the_corrected_spend_and_has_no_private_text():
    sp, runs = STORED["spend"], json.loads((RES / c30.RUNS_FILE).read_text())["spend_usd"]
    for k in ("solo_stages_0_and_1", "sessions_stage_2", "aborted_first_rerun_attempt", "second_rerun_attempt", "ledger_total"):
        assert sp["corrected_usd"][k] == pytest.approx(runs[k], abs=1e-4)
    assert sp["corrected_usd"]["as_logged"] == pytest.approx(runs["as_logged_before_correction"]["ledger_total"])
    assert sp["running_total_ratio"]["conversations"] == 14 and 0.999 <= sp["running_total_ratio"]["min"] <= sp["running_total_ratio"]["max"] <= 1.001
    assert sp["cli_over_formula_solo"]["n"] == 48 and 0.4995 <= sp["cli_over_formula_solo"]["min"] <= sp["cli_over_formula_solo"]["max"] <= 0.5005
    text = json.dumps(STORED)
    for bad in ("/tmp", "/home", "/root", "sk-ant", "apirun", "transcript", "session_01", '"command":', "file_path"):      # no command text or path key
        assert bad not in text


def test_the_stored_review_signal_and_posthoc_numbers():
    t = STORED["signal"]["turns"]
    assert t["judged"]["turns"] == 60 and t["judged"]["any_edit"] == 60 and t["judged"]["tool_edit"] == 2 and t["judged"]["bash_edit"] == 58
    assert t["first"]["turns"] == 12 and t["first"]["any_edit"] == 12 and STORED["signal"]["stored_rows_with_edit_files"] == {"first": 3, "judged": 2}
    p = STORED["posthoc_bash_aware_k6"]
    assert len(p["sessions"]) == 12 and p["inside"] == 7 == sum(s["inside"] for s in p["sessions"])
    final = {r["session"]: r for r in json.loads((RES / "confirm-r30.json").read_text())["currencies"]["calls"]["rows"]}
    for s in p["sessions"]:
        assert s["truth_pct"] == pytest.approx(final[s["session"]]["truth_pct"], abs=0.01)     # the same truth as the scored result
    assert STORED["gate_power"] == m.gate_power()
