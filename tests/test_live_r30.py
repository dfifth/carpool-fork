"""Tests for the round-30 workspace and runner (`live_r30`): the registered partitions and constants, the command line of an invocation, the result
parser (counts only), the ledger and the cap, the continue rule, the session flow with resume, the stage rules and the fixture."""
from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.optimizer_lab import live_pilot as lp
from bench.optimizer_lab import live_r30 as l


def _packages_installed() -> bool:
    man = json.loads((l.FIXTURE / "manifest.json").read_text())
    return all(importlib.util.find_spec(p) is not None for p in man["packages"])


needs_pkgs = pytest.mark.skipif(not _packages_installed(), reason="the fixture's packages are not installed (pip install -e \".[study]\")")


def test_constants_are_the_registered_ones():
    assert (l.MODEL, l.CAP_USD, l.CALL_BUDGET_USD, l.STAGE1_MAX_USD, l.MAX_CONTINUES, l.PARALLEL, l.SEED_FIRST) == ("claude-sonnet-5-5", 20.0, 1.5, 6.0, 1, 3, 30001)
    assert l.SOLO_REPS == ("f1", "f2")
    assert l.WARMUP_PROMPT == "Reply with the single word ok." and l.SOLO_FIRST == "networkx_generic_a" and l.PERMISSION_MODE == "acceptEdits" and l.INVOCATION_TIMEOUT == 1500
    assert l.ALLOWED_TOOLS == "Bash,Read,Edit,Write,Glob,Grep" and l.DISALLOWED_TOOLS == "Agent,Task,WebFetch,WebSearch,NotebookEdit"


def test_partitions_are_the_registered_orders_of_each_packages_six_tasks():
    p = l.partitions()
    assert list(p) == [f"p{i}{x}" for i in range(1, 5) for x in "abc"] == list(l.session_labels())
    assert [t.split("_", 1)[1] for t in p["p1a"]] == ["parsing_a", "einops_a", "einops_b", "einops_c", "parsing_c", "parsing_b"]
    assert [t.split("_", 1)[1] for t in p["p4b"]] == ["_core_c", "jsonschema_b", "jsonschema_c", "_core_b", "_core_a", "jsonschema_a"]
    tasks = l.tasks()
    assert len(tasks) == 24
    for i, pkg in enumerate(("einops", "jeepney", "networkx", "referencing"), 1):
        names = sorted(t for t, s in tasks.items() if s["package"] == pkg)
        orders = [p[f"p{i}{x}"] for x in "abc"]
        assert len(names) == 6 and all(sorted(o) == names for o in orders) and len({tuple(o) for o in orders}) == 3 and len({o[0] for o in orders}) == 3


def test_the_fixture_is_four_new_packages_with_six_tasks_each():
    tasks = l.tasks()
    assert {s["package"] for s in tasks.values()} == {"einops", "jeepney", "networkx", "referencing"}
    for pkg in ("einops", "jeepney", "networkx", "referencing"):
        variants = sorted(s["variant"] for s in tasks.values() if s["package"] == pkg)
        assert variants == (["fix1"] * 5 + ["fix2"] if pkg == "referencing" else ["fix1"] * 4 + ["fix2"] * 2)
        assert len({s["module"] for s in tasks.values() if s["package"] == pkg}) == 2
    man = json.loads((l.FIXTURE / "manifest.json").read_text())
    assert set(man["packages"]) == {"einops", "jeepney", "networkx", "referencing"} and len(man["tasks"]) == 24
    for name, spec in man["tasks"].items():
        assert len(spec["changes"]) == (2 if spec["variant"] == "fix2" else 1) and spec["failing_at_start"] >= 1
        assert (l.FIXTURE / name / spec["module"]).is_file()
    assert "EINOPS_TEST_BACKENDS" in (l.FIXTURE / "run_tests.py").read_text()


@needs_pkgs
def test_the_fixture_matches_the_installed_packages():
    from bench.optimizer_lab.fixtures import make_pkgs25 as mp
    man = json.loads((l.FIXTURE / "manifest.json").read_text())
    for pkg, info in man["packages"].items():
        assert mp.tree_hash(mp.pkg_root(pkg)) == info["tree_hash"]


# --- one invocation ---------------------------------------------------------------------------------------------
def test_command_has_the_registered_flags_and_a_session_id_only_on_the_first_turn():
    first = l.command("claude", "PROMPT", "sid-1", False)
    later = l.command("claude", "PROMPT", "sid-1", True)
    for cmd in (first, later):
        assert cmd[:3] == ["claude", "-p", "PROMPT"]
        assert cmd[cmd.index("--model") + 1] == "claude-sonnet-5-5" and cmd[cmd.index("--output-format") + 1] == "stream-json" and "--verbose" in cmd
        assert cmd[cmd.index("--permission-mode") + 1] == "acceptEdits" and cmd[cmd.index("--max-budget-usd") + 1] == "1.5"
        assert cmd[cmd.index("--allowedTools") + 1] == l.ALLOWED_TOOLS and cmd[cmd.index("--disallowedTools") + 1] == l.DISALLOWED_TOOLS
    assert first[-2:] == ["--session-id", "sid-1"] and "--resume" not in first
    assert later[-2:] == ["--resume", "sid-1"] and "--session-id" not in later


def result_line(**kw):
    return json.dumps({"type": "result", "subtype": "success", "is_error": False, "total_cost_usd": 0.31, "num_turns": 7, "session_id": "s",
                       "result": "SECRET REPLY TEXT"} | kw)


def test_parse_result_keeps_counts_only_and_flags_failures():
    out = l.parse_result("noise\n" + json.dumps({"type": "assistant", "message": "x"}) + "\n" + result_line() + "\n")
    assert out == {"ok": True, "cost": 0.31, "subtype": "success", "num_turns": 7, "session_id": "s"}
    assert "SECRET" not in json.dumps(out)
    assert l.parse_result(result_line(is_error=True))["ok"] is False
    assert l.parse_result(result_line(subtype="error_max_budget_usd"))["ok"] is False
    assert l.parse_result("")["ok"] is False and l.parse_result("not json\n{broken")["subtype"] == "no_result"
    assert l.parse_result(result_line(total_cost_usd=None))["cost"] == 0.0


# --- the ledger and the cap --------------------------------------------------------------------------------------
def test_ledger_sums_with_the_starting_offset_and_stops_at_the_cap(tmp_path):
    led = l.Ledger(tmp_path / "ledger.jsonl", cap=2.0, start=0.25)
    assert led.spent() == 0.25
    led.add("a", 1, 0.5)
    led.add("a", 2, 0.25)
    assert led.spent() == pytest.approx(1.0)
    led.reserve(1.0)                                            # 1.0 + 1.0 = cap exactly: allowed
    led.add("b", 1, 0.0001)
    with pytest.raises(l.StopRun):
        led.reserve(1.0)
    assert set(json.loads((tmp_path / "ledger.jsonl").read_text().splitlines()[0])) == {"label", "turn", "cost"}


def test_ledger_is_thread_safe(tmp_path):
    led = l.Ledger(tmp_path / "ledger.jsonl", cap=100.0)
    ts = [threading.Thread(target=lambda: [led.add("x", 1, 0.01) for _ in range(50)]) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == 200 and led.spent() == pytest.approx(2.0)


def fake_run(log, cost=0.4, ok=True):
    def run(cmd, **kw):
        log.append((cmd, kw))
        return SimpleNamespace(stdout=result_line(total_cost_usd=cost, is_error=not ok), returncode=0 if ok else 1)
    return run


def test_invoke_reserves_before_the_call_and_records_the_cost(tmp_path):
    led = l.Ledger(tmp_path / "led.jsonl", cap=1.6)
    log: list = []
    res = l.invoke("claude", "P", "sid", False, tmp_path, {"HOME": "h"}, led, "lab", 1, run=fake_run(log))
    assert res["ok"] and res["cost"] == 0.4 and res["returncode"] == 0 and led.spent() == pytest.approx(0.4)
    assert log[0][1]["cwd"] == str(tmp_path) and log[0][1]["env"] == {"HOME": "h"} and log[0][1]["timeout"] == l.INVOCATION_TIMEOUT
    with pytest.raises(l.StopRun):                              # 0.4 + 1.5 > 1.6: no second call is made
        l.invoke("claude", "P", "sid", True, tmp_path, {}, led, "lab", 2, run=fake_run(log))
    assert len(log) == 1


# --- the continue rule and the sessions --------------------------------------------------------------------------
def test_a_task_turn_continues_once_while_the_check_fails():
    calls = []

    def call(p, resume, turn):
        calls.append((p, resume, turn))
        return {"ok": True}
    task = "einops_einops_a"
    out = l.run_task_turn(task, "f1", 1, "first", "sid", False, Path("."), l.FIXTURE, call, lambda t, a: (False, ""))
    assert out == {"continues": 1, "ok": True} and [c[1] for c in calls] == [False, True]
    assert calls[1][0] == l.continue_prompt(task) and "einops/tests/test_ops.py" in calls[1][0]
    calls.clear()
    out = l.run_task_turn(task, "f1", 1, "first", "sid", False, Path("."), l.FIXTURE, call, lambda t, a: (True, ""))
    assert out["continues"] == 0 and len(calls) == 1


def test_a_failed_invocation_is_not_continued():
    calls = []
    out = l.run_task_turn("einops_einops_a", "f1", 1, "first", "sid", False, Path("."), l.FIXTURE,
                          lambda p, r, t: calls.append(p) or {"ok": False}, lambda t, a: (False, ""))
    assert out == {"continues": 0, "ok": False} and len(calls) == 1


def test_run_session_resumes_one_conversation_and_counts_continues(tmp_path, monkeypatch):
    plan = {"p9a": {"order": ["t1", "t2", "t3"], "prompts": ["one", "two", "three"]}}
    (tmp_path / "sessions.json").write_text(json.dumps(plan))
    monkeypatch.setattr(l, "tasks", lambda fixture=l.FIXTURE: {"t1": {"testfile": "x1"}, "t2": {"testfile": "x2"}, "t3": {"testfile": "x3"}})
    accepted = {"t1": True, "t2": False, "t3": True}
    monkeypatch.setattr(l, "check", lambda root, task, arm, fixture=l.FIXTURE: (accepted[task], ""))
    log: list = []
    led = l.Ledger(tmp_path / "led.jsonl")
    out = l.run_session("p9a", tmp_path, tmp_path / "home", tmp_path, {}, led, "claude", run=fake_run(log))
    cmds = [c for c, _ in log]
    assert [c[2] for c in cmds] == ["one", "two", "The tests in x2 still fail. Continue until they pass.", "three"]
    assert "--session-id" in cmds[0] and all("--resume" in c for c in cmds[1:])
    sids = {c[c.index("--session-id") + 1] if "--session-id" in c else c[c.index("--resume") + 1] for c in cmds}
    assert len(sids) == 1
    assert out["continues"] == {"t1": 0, "t2": 1, "t3": 0} and out["ok"] and out["order"] == ["t1", "t2", "t3"] and out["transcript"] is None


def test_run_session_stops_after_a_failed_turn(tmp_path, monkeypatch):
    (tmp_path / "sessions.json").write_text(json.dumps({"p9a": {"order": ["t1", "t2"], "prompts": ["one", "two"]}}))
    monkeypatch.setattr(l, "check", lambda *a, **k: (True, ""))
    log: list = []
    out = l.run_session("p9a", tmp_path, tmp_path, tmp_path, {}, l.Ledger(tmp_path / "led.jsonl"), "claude", run=fake_run(log, ok=False))
    assert len(log) == 1 and out["ok"] is False and out["continues"] == {"t1": 0}


def test_transcript_of_finds_the_file_by_session_id(tmp_path):
    d = tmp_path / ".claude" / "projects" / "some-dir"
    d.mkdir(parents=True)
    (d / "abc.jsonl").write_text("{}\n")
    assert l.transcript_of(tmp_path, "abc") == str(d / "abc.jsonl") and l.transcript_of(tmp_path, "zzz") is None


# --- the stages --------------------------------------------------------------------------------------------------
def prepared(tmp_path, monkeypatch):
    names = sorted(l.tasks())
    (tmp_path / "prompts.json").write_text(json.dumps({f"{t}-{rep}": {"prompt": f"P-{t}-{rep}"} for t in names for rep in l.SOLO_REPS}))
    (tmp_path / "sessions.json").write_text(json.dumps({lab: {"order": o, "prompts": [f"{lab}-{i}" for i in range(6)]} for lab, o in l.partitions().items()}))
    monkeypatch.setattr(l, "check", lambda *a, **k: (True, ""))


def test_stage_0_warms_up_then_runs_the_registered_first_solo_run(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    log: list = []
    led = l.Ledger(tmp_path / "led.jsonl")
    out = l.execute("0", tmp_path, tmp_path, tmp_path, {}, led, "claude", tmp_path / "runmap.json", run=fake_run(log))
    assert [c[2] for c, _ in log] == [l.WARMUP_PROMPT, "P-networkx_generic_a-f1"] and out["runs"] == 1 and out["sessions"] == 0 and out["stopped"] == []
    runmap = json.loads((tmp_path / "runmap.json").read_text())
    assert [r["task"] for r in runmap["fresh"]] == ["networkx_generic_a"] and runmap["fresh"][0]["label"] == "f1"


def test_stage_1_runs_the_other_47_solo_runs_and_accumulates_the_run_map(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    (tmp_path / "runmap.json").write_text(json.dumps({"fresh": [{"task": "networkx_generic_a", "label": "f1", "transcript": None, "continues": 0}], "sessions": {}}))
    log: list = []
    out = l.execute("1", tmp_path, tmp_path, tmp_path, {}, l.Ledger(tmp_path / "led.jsonl"), "claude", tmp_path / "runmap.json", run=fake_run(log))
    assert len(log) == 47 and out["runs"] == 48
    fresh = json.loads((tmp_path / "runmap.json").read_text())["fresh"]
    assert sorted((r["task"], r["label"]) for r in fresh) == sorted((t, rep) for t in l.tasks() for rep in ("f1", "f2"))
    assert sorted(c[2] for c, _ in log) == sorted(f"P-{t}-{rep}" for t in l.tasks() for rep in ("f1", "f2") if (t, rep) != ("networkx_generic_a", "f1"))


def test_stage_2_runs_the_twelve_sessions_and_does_not_start_above_the_stage_1_cost(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    led = l.Ledger(tmp_path / "led.jsonl")
    led.add("x", 1, 6.01)
    with pytest.raises(l.StopRun):
        l.execute("2", tmp_path, tmp_path, tmp_path, {}, led, "claude", tmp_path / "runmap.json", run=fake_run([]))
    led2 = l.Ledger(tmp_path / "led2.jsonl")
    led2.add("x", 1, 6.0)                                       # exactly the limit: allowed
    log: list = []
    out = l.execute("2", tmp_path, tmp_path, tmp_path, {}, led2, "claude", tmp_path / "runmap.json", run=fake_run(log, cost=0.1))
    assert out["sessions"] == 12 and len(log) == 72 and out["stopped"] == []


def test_a_cap_stop_in_one_job_is_reported_and_the_other_results_are_kept(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    led = l.Ledger(tmp_path / "led.jsonl", cap=1.0)             # one invocation fits (reserve 1.5 > 1.0: none fits)
    out = l.execute("1", tmp_path, tmp_path, tmp_path, {}, led, "claude", tmp_path / "runmap.json", run=fake_run([]))
    assert out["runs"] == 0 and len(out["stopped"]) == 47 and all("cap" in s for s in out["stopped"])


def test_an_unexpected_error_in_a_job_is_reported_by_type_only(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)

    def boom(cmd, **kw):
        raise RuntimeError("PROMPT TEXT IN THE MESSAGE")
    led = l.Ledger(tmp_path / "led.jsonl")
    with pytest.raises(RuntimeError):                           # the warm-up is not a job: its failure stops stage 0 at once
        l.execute("0", tmp_path, tmp_path, tmp_path, {}, led, "claude", tmp_path / "runmap.json", run=boom)
    out = l.execute("1", tmp_path, tmp_path, tmp_path, {}, led, "claude", tmp_path / "runmap2.json", run=boom)
    assert out["stopped"] == ["RuntimeError"] * 47 and "PROMPT" not in json.dumps(out)


@needs_pkgs
def test_prepare_builds_the_solo_and_session_folders_with_neutral_names(tmp_path, monkeypatch):
    part = l.partitions()
    monkeypatch.setattr(l, "partitions", lambda fixture=l.FIXTURE: {k: part[k] for k in ("p2a", "p2b")})      # two sessions keep the copy small
    solo = l.setup_solo(tmp_path)
    plan = l.setup_sessions(tmp_path)
    assert len(solo) == 48 and len(plan) == 2 and (tmp_path / "run_tests.py").is_file()
    assert set(solo) == {f"{t}-{rep}" for t in l.tasks() for rep in ("f1", "f2")}
    for label, p in plan.items():
        assert len(p["order"]) == 6
        for t, text in zip(p["order"], p["prompts"]):
            d = tmp_path / lp.folder(t, label)
            assert d.is_dir() and str(d) in text and (d / "TESTFILE").is_file()
            assert label not in text.replace(lp.folder(t, label), "") and "f1" not in text.replace(lp.folder(t, label), "")
    folders = {lp.folder(t, lab) for lab, p in plan.items() for t in p["order"]} | {lp.folder(t, rep) for t in l.tasks() for rep in ("f1", "f2")}
    assert len(folders) == 12 + 48
    ok, line = l.check(tmp_path, "jeepney_low_level_a", "f1")
    assert ok is False and "failed" in line


# --- closing the gaps found by the injected-fault check ----------------------------------------------------------------
def test_later_orders_are_the_first_shuffles_whose_first_task_is_new(monkeypatch):
    import random
    names = [f"einops_m_{c}" for c in "abcdef"]
    spec = {n: {"package": "einops"} for n in names}
    monkeypatch.setattr(l, "tasks", lambda fixture=l.FIXTURE: spec)

    def shuffled(seed):
        out = list(names)
        random.Random(seed).shuffle(out)
        return out
    for base in range(1, 3000):                                 # a base seed where the first search step collides with the first order
        if shuffled(base + 1000)[0] == shuffled(base)[0]:
            break
    monkeypatch.setattr(l, "SEED_FIRST", base)
    out = l.partitions()
    expected = [shuffled(base)]
    for k in (1, 2):
        seed = base + 1000 * k
        while shuffled(seed)[0] in {o[0] for o in expected}:
            seed += 1
        expected.append(shuffled(seed))
    assert [out["p1a"], out["p1b"], out["p1c"]] == expected and shuffled(base + 1000)[0] == out["p1a"][0]
    assert len({o[0] for o in expected}) == 3


def fake_running_total(log, totals):
    """A CLI whose total_cost_usd is the conversation's running total (what round 30's sessions showed)."""
    it = iter(totals)

    def run(cmd, **kw):
        log.append(cmd)
        return SimpleNamespace(stdout=result_line(total_cost_usd=next(it)), returncode=0)
    return run


def test_a_resumed_conversation_is_charged_its_increase_not_its_running_total(tmp_path):
    led = l.Ledger(tmp_path / "led.jsonl", cap=20.0)
    log: list = []
    run = fake_running_total(log, [0.10, 0.25, 0.45, 0.05])
    incs = [l.invoke("claude", "P", "s1", False, tmp_path, {}, led, "p9a", 1, run=run)["cost_increment"],
            l.invoke("claude", "P", "s1", True, tmp_path, {}, led, "p9a", 2, run=run)["cost_increment"],
            l.invoke("claude", "P", "s1", True, tmp_path, {}, led, "p9a", 3, run=run)["cost_increment"],
            l.invoke("claude", "P", "s2", False, tmp_path, {}, led, "f1", 1, run=run)["cost_increment"]]
    assert incs == pytest.approx([0.10, 0.15, 0.20, 0.05])
    assert led.spent() == pytest.approx(0.50)                   # not 0.10 + 0.25 + 0.45 + 0.05 = 0.85
    lines = [json.loads(x) for x in (tmp_path / "led.jsonl").read_text().splitlines()]
    assert [x["reported"] for x in lines] == pytest.approx([0.10, 0.25, 0.45, 0.05]) and "s1" not in (tmp_path / "led.jsonl").read_text()


def test_a_failed_resumed_call_does_not_reset_the_running_total(tmp_path):
    led = l.Ledger(tmp_path / "led.jsonl", cap=20.0)
    assert led.charge("k", "a", 1, 0.30, False) == pytest.approx(0.30)
    assert led.charge("k", "a", 2, 0.0, True) == 0.0            # no result event: cost 0, nothing charged, the total stays 0.30
    assert led.charge("k", "a", 3, 0.42, True) == pytest.approx(0.12)
    assert led.charge("k", "a", 4, 0.40, False) == pytest.approx(0.40)   # a new conversation (not resumed) starts from zero
    assert led.charge("j", "b", 1, 0.07, True) == pytest.approx(0.07)    # an unknown conversation resumed: its first figure is its cost
    assert led.spent() == pytest.approx(0.89)
    lines = [json.loads(x) for x in (tmp_path / "led.jsonl").read_text().splitlines()]
    assert [x["reported"] for x in lines] == pytest.approx([0.30, 0.0, 0.42, 0.40, 0.07])    # a zero figure is still written


def test_the_ledger_cap_is_exact_without_slack(tmp_path):
    led = l.Ledger(tmp_path / "led.jsonl", cap=2.0)
    led.add("a", 1, 0.5)
    led.reserve(1.5)                                            # 0.5 + 1.5 = 2.0 = the cap: allowed
    led.add("a", 2, 1e-9)
    with pytest.raises(l.StopRun):
        led.reserve(1.5)


def test_parse_result_takes_the_last_result_event():
    out = l.parse_result(result_line(total_cost_usd=0.1) + "\n" + result_line(total_cost_usd=0.7, num_turns=9) + "\n")
    assert out["cost"] == 0.7 and out["num_turns"] == 9


def test_a_turn_is_not_ok_when_its_continue_fails():
    outs = iter([{"ok": True}, {"ok": False}])
    out = l.run_task_turn("einops_einops_a", "f1", 1, "first", "sid", False, Path("."), l.FIXTURE, lambda p, r, t: next(outs), lambda t, a: (False, ""))
    assert out == {"continues": 1, "ok": False}


def test_a_solo_run_starts_a_session_id_and_continues_with_resume(tmp_path, monkeypatch):
    names = sorted(l.tasks())
    (tmp_path / "prompts.json").write_text(json.dumps({f"{t}-f1": {"prompt": f"P-{t}"} for t in names}))
    monkeypatch.setattr(l, "check", lambda *a, **k: (False, ""))
    log: list = []
    out = l.run_solo("einops_einops_a", tmp_path, tmp_path / "home", tmp_path, {}, l.Ledger(tmp_path / "led.jsonl"), "claude", run=fake_run(log))
    cmds = [c for c, _ in log]
    assert "--session-id" in cmds[0] and cmds[0][2] == "P-einops_einops_a" and "--resume" in cmds[1] and len(cmds) == 2
    assert out["task"] == "einops_einops_a" and out["label"] == "f1" and out["continues"] == 1 and out["ok"] is True


@needs_pkgs
def test_the_session_setup_alone_copies_the_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(l, "partitions", lambda fixture=l.FIXTURE: {"p2a": ["jeepney_low_level_a"]})
    l.setup_sessions(tmp_path)
    assert (tmp_path / "run_tests.py").is_file() and (tmp_path / "sessions.json").is_file()


# --- re-running sessions that failed the launch check (registered 2026-12-12, after scoring run 1 returned INVALID) ------------------------
@needs_pkgs
def test_setup_reruns_adds_new_labels_with_fresh_folders_and_keeps_the_first_plan(tmp_path, monkeypatch):
    part = l.partitions()
    monkeypatch.setattr(l, "partitions", lambda fixture=l.FIXTURE: {k: part[k] for k in ("p2a", "p2b", "p2c")})
    first = l.setup_sessions(tmp_path)
    old_plan = (tmp_path / "sessions.json").read_text()
    marker = tmp_path / lp.folder(part["p2a"][0], "p2a") / "marker.txt"
    marker.write_text("first batch")
    new = l.setup_reruns(tmp_path, ["p2a", "p2c"])
    assert l.RERUN_SUFFIX == "r" and sorted(new) == ["p2ar", "p2cr"]
    plan = json.loads((tmp_path / "sessions.json").read_text())
    assert set(plan) == {"p2a", "p2b", "p2c", "p2ar", "p2cr"} and all(plan[k] == json.loads(json.dumps(first[k])) for k in first)
    assert plan["p2ar"]["order"] == part["p2a"] and plan["p2cr"]["order"] == part["p2c"]
    assert marker.read_text() == "first batch"                  # the first batch's folders are untouched
    for name in ("p2ar", "p2cr"):
        for t, text in zip(plan[name]["order"], plan[name]["prompts"]):
            d = tmp_path / lp.folder(t, name)
            assert d.is_dir() and (d / "TESTFILE").is_file() and str(d) in text
            assert lp.folder(t, name) != lp.folder(t, name[:-1])
    assert json.loads(old_plan)["p2a"] == plan["p2a"]


@needs_pkgs
def test_a_rerun_label_is_never_reused_and_unknown_sessions_are_refused(tmp_path, monkeypatch):
    part = l.partitions()
    monkeypatch.setattr(l, "partitions", lambda fixture=l.FIXTURE: {k: part[k] for k in ("p2a", "p2b")})
    l.setup_sessions(tmp_path)
    l.setup_reruns(tmp_path, ["p2a"])
    with pytest.raises(ValueError, match="already used"):
        l.setup_reruns(tmp_path, ["p2a"])
    with pytest.raises(ValueError, match="unknown"):
        l.setup_reruns(tmp_path, ["p9z"])
    assert set(json.loads((tmp_path / "sessions.json").read_text())) == {"p2a", "p2b", "p2ar"}


def test_the_rerun_stage_runs_only_the_named_sessions_under_their_new_labels(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    plan = json.loads((tmp_path / "sessions.json").read_text())
    for lab in ("p1a", "p2c"):
        plan[lab + "r"] = {"order": plan[lab]["order"], "prompts": [f"{lab}r-{i}" for i in range(6)]}
    (tmp_path / "sessions.json").write_text(json.dumps(plan))
    (tmp_path / "runmap.json").write_text(json.dumps({"fresh": [], "sessions": {"p1a": {"label": "p1a"}}}))
    log: list = []
    out = l.execute("rerun", tmp_path, tmp_path, tmp_path, {}, l.Ledger(tmp_path / "led.jsonl"), "claude", tmp_path / "runmap.json", run=fake_run(log, cost=0.1),
                    reruns=("p1a", "p2c"))
    assert len(log) == 12 and out["sessions"] == 3 and out["stopped"] == []
    assert sorted(c[2] for c, _ in log) == sorted(f"{lab}r-{i}" for lab in ("p1a", "p2c") for i in range(6))
    runmap = json.loads((tmp_path / "runmap.json").read_text())["sessions"]
    assert set(runmap) == {"p1a", "p1ar", "p2cr"} and runmap["p1ar"]["order"] == plan["p1a"]["order"] and runmap["p2cr"]["label"] == "p2cr"
    with pytest.raises(ValueError):
        l.execute("rerun", tmp_path, tmp_path, tmp_path, {}, l.Ledger(tmp_path / "led2.jsonl"), "claude", tmp_path / "runmap.json", run=fake_run([]))


def test_the_rerun_stage_obeys_a_lower_cap_for_the_step(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    plan = json.loads((tmp_path / "sessions.json").read_text())
    plan["p1ar"] = {"order": plan["p1a"]["order"], "prompts": [f"x{i}" for i in range(6)]}
    (tmp_path / "sessions.json").write_text(json.dumps(plan))
    led = l.Ledger(tmp_path / "led.jsonl", cap=12.0, start=10.6)       # 10.6 + 1.5 > 12.0
    out = l.execute("rerun", tmp_path, tmp_path, tmp_path, {}, led, "claude", tmp_path / "runmap.json", run=fake_run([]), reruns=("p1a",))
    assert out["sessions"] == 0 and len(out["stopped"]) == 1 and "cap" in out["stopped"][0]


@needs_pkgs
def test_a_second_attempt_uses_the_suffix_s_and_leaves_the_aborted_first_attempt_alone(tmp_path, monkeypatch):
    part = l.partitions()
    monkeypatch.setattr(l, "partitions", lambda fixture=l.FIXTURE: {k: part[k] for k in ("p2a", "p2b")})
    l.setup_sessions(tmp_path)
    l.setup_reruns(tmp_path, ["p2a"])
    marker = tmp_path / lp.folder(part["p2a"][0], "p2ar") / "marker.txt"
    marker.write_text("aborted attempt")
    new = l.setup_reruns(tmp_path, ["p2a"], suffix="s")
    assert l.RERUN_SUFFIXES == ("r", "s") and l.RERUN_SUFFIX == "r" and sorted(new) == ["p2as"]
    assert set(json.loads((tmp_path / "sessions.json").read_text())) == {"p2a", "p2b", "p2ar", "p2as"} and marker.read_text() == "aborted attempt"
    with pytest.raises(ValueError, match="already used"):
        l.setup_reruns(tmp_path, ["p2a"], suffix="s")
    with pytest.raises(ValueError, match="suffix"):
        l.setup_reruns(tmp_path, ["p2b"], suffix="x")


def test_the_rerun_stage_runs_the_second_attempt_under_its_own_labels(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    plan = json.loads((tmp_path / "sessions.json").read_text())
    plan["p1as"] = {"order": plan["p1a"]["order"], "prompts": [f"s-{i}" for i in range(6)]}
    plan["p1ar"] = {"order": plan["p1a"]["order"], "prompts": [f"r-{i}" for i in range(6)]}
    (tmp_path / "sessions.json").write_text(json.dumps(plan))
    log: list = []
    out = l.execute("rerun", tmp_path, tmp_path, tmp_path, {}, l.Ledger(tmp_path / "led.jsonl"), "claude", tmp_path / "runmap.json", run=fake_run(log, cost=0.1),
                    reruns=("p1a",), suffix="s")
    assert sorted(c[2] for c, _ in log) == [f"s-{i}" for i in range(6)] and out["sessions"] == 1
    assert set(json.loads((tmp_path / "runmap.json").read_text())["sessions"]) == {"p1as"}
    with pytest.raises(ValueError):
        l.execute("rerun", tmp_path, tmp_path, tmp_path, {}, l.Ledger(tmp_path / "led2.jsonl"), "claude", tmp_path / "runmap.json", run=fake_run([]), reruns=("p1a",), suffix="x")
