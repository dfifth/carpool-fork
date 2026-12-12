"""Tests for the round-33 workspace and runner (`live_r33`): the registered sessions and constants, the fixture, the stages, the stage-2 rule
measured from this round's own spend, the re-run rule, and round 33's three changes: absolute folder paths in every prompt, one solo run per
task, and a per-invocation budget and cap guard of USD 0.5."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.optimizer_lab import live_pilot as lp
from bench.optimizer_lab import live_r30 as l30
from bench.optimizer_lab import live_r33 as l


def _packages_installed() -> bool:
    man = json.loads((l.FIXTURE / "manifest.json").read_text())
    return all(importlib.util.find_spec(p) is not None for p in man["packages"])


needs_pkgs = pytest.mark.skipif(not _packages_installed(), reason="the fixture's packages are not installed (pip install -e \".[study]\")")

PACKAGES = ("parsimonious", "pyflakes", "transaction", "zict")


def test_constants_are_the_registered_ones():
    assert (l.MODEL, l.CAP_USD, l.LOOP_SPENT_BEFORE, l.STAGE1_MAX_USD, l.SEED_FIRST, l.SOLO_FIRST) == (
        "claude-sonnet-5-5", 20.0, 15.6564, 2.5, 32001, "zict_lru_a")
    assert l.SOLO_REPS == ("f1",) and l.CALL_BUDGET_USD == 0.5 and l.RERUN_SUFFIX == "r" and l.PARALLEL == 3


def test_sessions_are_two_disjoint_halves_of_each_packages_twelve_tasks():
    p = l.partitions()
    assert list(p) == [f"q{i}{x}" for i in range(1, 5) for x in "ab"]
    tasks = l.tasks()
    for i, pkg in enumerate(PACKAGES, 1):
        names = sorted(t for t, s in tasks.items() if s["package"] == pkg)
        a, b = p[f"q{i}a"], p[f"q{i}b"]
        assert len(names) == 12 and len(a) == len(b) == 6 and not set(a) & set(b) and sorted(a + b) == names
    assert [t.split("_", 1)[1] for t in p["q1a"]] == ["nodes_c", "nodes_d", "grammar_d", "grammar_a", "expressions_d", "grammar_c"]
    assert [t.split("_", 1)[1] for t in p["q4b"]] == ["file_c", "file_b", "buffer_b", "buffer_c", "cache_a", "sieve_a"]


def test_the_fixture_is_four_new_packages_with_twelve_tasks_each():
    tasks = l.tasks()
    assert len(tasks) == 48 and {s["package"] for s in tasks.values()} == set(PACKAGES)
    man = json.loads((l.FIXTURE / "manifest.json").read_text())
    assert set(man["packages"]) == set(PACKAGES)
    assert sum(s["variant"] == "fix2" for s in man["tasks"].values()) == 9
    for name, spec in man["tasks"].items():
        assert len(spec["changes"]) == (2 if spec["variant"] == "fix2" else 1) and spec["failing_at_start"] >= 1
        assert (l.FIXTURE / name / spec["module"]).is_file()
    used_before = {"joblib", "jsonschema", "mpmath", "einops", "jeepney", "networkx", "referencing", "glom", "pint", "simplejson", "toolz"}
    assert not used_before & set(PACKAGES)
    assert "EINOPS" not in (l.FIXTURE / "run_tests.py").read_text()


@needs_pkgs
def test_the_fixture_matches_the_installed_packages():
    from bench.optimizer_lab.fixtures import make_pkgs25 as mp
    man = json.loads((l.FIXTURE / "manifest.json").read_text())
    for pkg, info in man["packages"].items():
        assert mp.tree_hash(mp.pkg_root(pkg)) == info["tree_hash"]


def fake_run(log, cost=0.05, ok=True):
    def run(cmd, **kw):
        log.append((cmd, kw))
        line = json.dumps({"type": "result", "subtype": "success" if ok else "error", "is_error": not ok, "total_cost_usd": cost, "num_turns": 3,
                           "session_id": "s"})
        return SimpleNamespace(stdout=line + "\n", returncode=0 if ok else 1)
    return run


def prepared(tmp_path, monkeypatch):
    names = sorted(l.tasks())
    (tmp_path / "prompts.json").write_text(json.dumps({f"{t}-{rep}": {"prompt": f"P-{t}-{rep}"} for t in names for rep in l.SOLO_REPS}))
    (tmp_path / "sessions.json").write_text(json.dumps({lab: {"order": o, "prompts": [f"{lab}-{i}" for i in range(6)]} for lab, o in l.partitions().items()}))
    monkeypatch.setattr(l30, "check", lambda *a, **k: (True, ""))


def test_stage_0_warms_up_then_runs_the_registered_first_solo_run(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    log: list = []
    out = l.execute("0", tmp_path, tmp_path, tmp_path, {}, l.Ledger(tmp_path / "led.jsonl"), "claude", tmp_path / "runmap.json", run=fake_run(log))
    assert [c[2] for c, _ in log] == [l30.WARMUP_PROMPT, "P-zict_lru_a-f1"] and out["runs"] == 1


def test_stage_1_runs_the_other_47_solo_runs(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    (tmp_path / "runmap.json").write_text(json.dumps({"fresh": [{"task": "zict_lru_a", "label": "f1", "transcript": None}], "sessions": {}}))
    log: list = []
    out = l.execute("1", tmp_path, tmp_path, tmp_path, {}, l.Ledger(tmp_path / "led.jsonl"), "claude", tmp_path / "runmap.json", run=fake_run(log))
    assert len(log) == 47 and out["runs"] == 48
    fresh = json.loads((tmp_path / "runmap.json").read_text())["fresh"]
    assert sorted((r["task"], r["label"]) for r in fresh) == sorted((t, rep) for t in l.tasks() for rep in ("f1",))


def test_stage_2_counts_only_this_rounds_spend_against_its_limit(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    led = l.Ledger(tmp_path / "led.jsonl", start=0.0)           # start 0 keeps the sum exact at the boundary
    led.add("x", 1, 2.5)                                        # exactly the limit for stages 0 and 1: allowed
    log: list = []
    out = l.execute("2", tmp_path, tmp_path, tmp_path, {}, led, "claude", tmp_path / "runmap.json", run=fake_run(log, cost=0.01))
    assert out["sessions"] == 8 and len(log) == 48 and out["stopped"] == []
    led_before = l.Ledger(tmp_path / "led_before.jsonl", start=l.LOOP_SPENT_BEFORE)
    led_before.add("x", 1, 1.0)                                 # 1.0 this round, 16.66 in all: only this round's spend counts
    out = l.execute("2", tmp_path, tmp_path, tmp_path, {}, led_before, "claude", tmp_path / "runmap_b.json", run=fake_run([], cost=0.01))
    assert out["sessions"] == 8 and out["stopped"] == []
    led2 = l.Ledger(tmp_path / "led2.jsonl", start=l.LOOP_SPENT_BEFORE)
    led2.add("x", 1, 2.51)
    with pytest.raises(l.StopRun):
        l.execute("2", tmp_path, tmp_path, tmp_path, {}, led2, "claude", tmp_path / "runmap2.json", run=fake_run([]))


def test_the_loop_cap_includes_the_spend_before_this_round(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    led = l.Ledger(tmp_path / "led.jsonl", start=l.LOOP_SPENT_BEFORE)
    led.add("x", 1, 20.0 - l.LOOP_SPENT_BEFORE - 0.4)           # 19.6 spent: one more call would reserve 0.5 and pass 20
    out = l.execute("1", tmp_path, tmp_path, tmp_path, {}, led, "claude", tmp_path / "runmap.json", run=fake_run([]))
    assert out["runs"] == 0 and len(out["stopped"]) == 47 and all("cap" in s for s in out["stopped"])
    ok = l.Ledger(tmp_path / "led3.jsonl", start=l.LOOP_SPENT_BEFORE)
    ok.add("x", 1, 20.0 - l.LOOP_SPENT_BEFORE - 0.6)            # 19.4 spent: a call reserves 0.5, not round 30's 1.5, so it runs
    log: list = []
    out = l.execute("1", tmp_path, tmp_path, tmp_path, {}, ok, "claude", tmp_path / "runmap3.json", run=fake_run(log, cost=0.0))
    assert out["stopped"] == [] and len(log) == 47


@needs_pkgs
def test_session_rerun_gets_a_fresh_label_once_and_runs_alone(tmp_path, monkeypatch):
    part = l.partitions()
    monkeypatch.setattr(l, "partitions", lambda fixture=l.FIXTURE: {k: part[k] for k in ("q2a",)})
    l.setup_sessions(tmp_path)
    assert l.setup_rerun_session(tmp_path, "q2a") == "q2ar"
    plan = json.loads((tmp_path / "sessions.json").read_text())
    assert plan["q2ar"]["order"] == plan["q2a"]["order"] and all((tmp_path / lp.folder(t, "q2ar")).is_dir() for t in part["q2a"])
    with pytest.raises(ValueError):
        l.setup_rerun_session(tmp_path, "q2a")
    with pytest.raises(ValueError):
        l.setup_rerun_session(tmp_path, "q9z")
    monkeypatch.setattr(l30, "check", lambda *a, **k: (True, ""))
    log: list = []
    out = l.execute("rerun-session", tmp_path, tmp_path, tmp_path, {}, l.Ledger(tmp_path / "led.jsonl"), "claude", tmp_path / "rm.json",
                    run=fake_run(log), reruns=("q2a",))
    assert out["sessions"] == 1 and len(log) == 6 and "q2ar" in json.loads((tmp_path / "rm.json").read_text())["sessions"]


@needs_pkgs
def test_solo_rerun_gets_a_fresh_label_once(tmp_path, monkeypatch):
    names = sorted(l.tasks())
    (tmp_path / "prompts.json").write_text(json.dumps({f"{t}-{rep}": {"prompt": "x"} for t in names for rep in l.SOLO_REPS}))
    assert l.setup_rerun_solo(tmp_path, "pyflakes_api_a", "f1") == "f1r"
    runs = json.loads((tmp_path / "prompts.json").read_text())
    assert "pyflakes_api_a-f1r" in runs and (tmp_path / lp.folder("pyflakes_api_a", "f1r")).is_dir()
    with pytest.raises(ValueError):
        l.setup_rerun_solo(tmp_path, "pyflakes_api_a", "f1")
    with pytest.raises(ValueError):
        l.setup_rerun_solo(tmp_path, "pyflakes_api_a", "f2")
    monkeypatch.setattr(l30, "check", lambda *a, **k: (True, ""))
    log: list = []
    out = l.execute("rerun-solo", tmp_path, tmp_path, tmp_path, {}, l.Ledger(tmp_path / "led.jsonl"), "claude", tmp_path / "rm.json",
                    run=fake_run(log), reruns=(("pyflakes_api_a", "f1"),))
    assert out["runs"] == 1 and json.loads((tmp_path / "rm.json").read_text())["fresh"][0]["label"] == "f1r"
    with pytest.raises(ValueError):
        l.execute("rerun-solo", tmp_path, tmp_path, tmp_path, {}, l.Ledger(tmp_path / "led.jsonl"), "claude", tmp_path / "rm.json", run=fake_run([]))


@needs_pkgs
def test_prepare_builds_neutral_folders_and_the_check_sees_the_fault(tmp_path, monkeypatch):
    part = l.partitions()
    monkeypatch.setattr(l, "partitions", lambda fixture=l.FIXTURE: {k: part[k] for k in ("q4a",)})
    solo = l.setup_solo(tmp_path)
    plan = l.setup_sessions(tmp_path)
    assert len(solo) == 48 and list(plan) == ["q4a"] and (tmp_path / "run_tests.py").is_file()
    for t, text in zip(plan["q4a"]["order"], plan["q4a"]["prompts"]):
        d = tmp_path / lp.folder(t, "q4a")
        assert d.is_dir() and str(d) in text and "q4a" not in text.replace(lp.folder(t, "q4a"), "")
    ok, line = l.check(tmp_path, "zict_buffer_a", "f1")
    assert ok is False and "failed" in line


def test_every_invocation_carries_the_budget_of_half_a_dollar(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    log: list = []
    l.execute("0", tmp_path, tmp_path, tmp_path, {}, l.Ledger(tmp_path / "led.jsonl"), "claude", tmp_path / "runmap.json", run=fake_run(log))
    for cmd, _ in log:
        i = cmd.index("--max-budget-usd")
        assert cmd[i + 1] == "0.5" and cmd.count("--max-budget-usd") == 1
    assert l.capped(lambda cmd, **kw: cmd)(["x", "--max-budget-usd", "1.5", "y"]) == ["x", "--max-budget-usd", "0.5", "y"]


def test_only_this_rounds_ledger_may_run(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    with pytest.raises(TypeError):
        l.execute("0", tmp_path, tmp_path, tmp_path, {}, l30.Ledger(tmp_path / "led.jsonl"), "claude", tmp_path / "runmap.json", run=fake_run([]))


@needs_pkgs
def test_a_relative_root_still_gives_prompts_with_absolute_existing_folders(tmp_path, monkeypatch):
    part = l.partitions()
    monkeypatch.setattr(l, "partitions", lambda fixture=l.FIXTURE: {k: part[k] for k in ("q1a",)})
    monkeypatch.chdir(tmp_path)
    l.setup_solo(Path("ws"))
    l.setup_sessions(Path("ws"))
    runs = json.loads((tmp_path / "ws" / "prompts.json").read_text())
    plan = json.loads((tmp_path / "ws" / "sessions.json").read_text())
    texts = [v["prompt"] for v in runs.values()] + plan["q1a"]["prompts"]
    assert len(texts) == 54
    for text in texts:
        folder = text.split("The project in ", 1)[1].split()[0]
        assert Path(folder).is_absolute() and Path(folder).is_dir() and "../" not in text
    out_root = tmp_path / "ws"
    assert all(str(out_root.resolve()) in t for t in texts)
