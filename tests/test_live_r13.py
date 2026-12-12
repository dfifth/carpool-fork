"""Tests for the round 13 workspace helper (addendum N)."""
from __future__ import annotations

import json
from pathlib import Path

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import live_pilot as lp
from bench.optimizer_lab import live_r13 as lr


def test_sessions_are_the_registered_partition():
    s = lr.sessions()
    assert list(s) == ["s1", "s2", "s3", "s4"] and all(len(v) == 6 for v in s.values())
    tasks = sorted(lp.tasks(lr.FIXTURE))
    assert len(tasks) == 24 and sorted(x for v in s.values() for x in v) == tasks
    assert list(s.values()) == r13.partition(tasks)


def test_setup_copies_each_task_once_and_writes_neutral_prompts(tmp_path):
    plan = lr.setup(tmp_path / "ws")
    root = tmp_path / "ws"
    assert (root / "run_tests.py").exists() and (root / "sessions.json").exists()
    assert json.loads((root / "sessions.json").read_text()) == plan
    for label, p in plan.items():
        assert len(p["order"]) == len(p["prompts"]) == 6
        for task, text in zip(p["order"], p["prompts"]):
            d = root / lp.folder(task, label)
            assert d.is_dir() and (d / "solution.py").exists() and (d / "test_solution.py").exists()
            assert str(d) in text and str(root / "run_tests.py") in text
            assert lp.tasks(lr.FIXTURE)[task]["issue"] in text
            assert "baseline" not in text and "grouped" not in text and "session" not in text.lower()
    # every task has a distinct folder across sessions
    folders = {lp.folder(t, label) for label, p in plan.items() for t in p["order"]}
    assert len(folders) == 24
    # running setup again resets a task a subagent changed
    label = "s1"
    task = plan[label]["order"][0]
    sol = root / lp.folder(task, label) / "solution.py"
    original = sol.read_text()
    sol.write_text("# changed\n")
    lr.setup(root)
    assert sol.read_text() == original


def test_check_reports_a_failing_task_before_any_fix(tmp_path):
    plan = lr.setup(tmp_path / "ws")
    label = "s2"
    task = plan[label]["order"][0]
    ok, line = lp.check(tmp_path / "ws", task, label, lr.FIXTURE)
    assert not ok and line
