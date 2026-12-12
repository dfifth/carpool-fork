"""Tests for the round 15 workspace helper (addendum P): batch B."""
from __future__ import annotations

import json

from bench.optimizer_lab import baseline_estimate_r15 as r15
from bench.optimizer_lab import live_pilot as lp
from bench.optimizer_lab import live_r13 as lr13
from bench.optimizer_lab import live_r15 as lr


def test_sessions_are_the_registered_new_partition():
    s = lr.sessions()
    assert list(s) == ["b1", "b2", "b3", "b4"] and all(len(v) == 6 for v in s.values())
    tasks = sorted(lp.tasks(lr.FIXTURE))
    assert len(tasks) == 24 and sorted(x for v in s.values() for x in v) == tasks
    assert s == r15.partition_b(tasks)
    a = lr13.sessions()
    assert all(a[x] != s[y] for x in a for y in s)
    assert max(len(set(a[x]) & set(s[y])) for x in a for y in s) == 3


def test_setup_copies_each_task_once_and_writes_neutral_prompts(tmp_path):
    root = tmp_path / "ws"
    plan = lr.setup(root)
    assert (root / "run_tests.py").exists() and json.loads((root / "sessions.json").read_text()) == plan
    for label, p in plan.items():
        assert len(p["order"]) == len(p["prompts"]) == 6
        for task, text in zip(p["order"], p["prompts"]):
            d = root / lp.folder(task, label)
            assert d.is_dir() and (d / "solution.py").exists() and (d / "test_solution.py").exists()
            assert str(d) in text and str(root / "run_tests.py") in text
            assert lp.tasks(lr.FIXTURE)[task]["issue"] in text
            assert "baseline" not in text and "grouped" not in text and "session" not in text.lower()
    assert len({lp.folder(t, label) for label, p in plan.items() for t in p["order"]}) == 24
    # a task folder never doubles as a batch-A folder name (the label is part of the hash)
    assert not ({lp.folder(t, label) for label, p in plan.items() for t in p["order"]}
                & {lp.folder(t, label) for label, p in lr13.sessions().items() for t in p})
    label = "b1"
    sol = root / lp.folder(plan[label]["order"][0], label) / "solution.py"
    original = sol.read_text()
    sol.write_text("# changed\n")
    lr.setup(root)
    assert sol.read_text() == original


def test_check_reports_a_failing_task_before_any_fix(tmp_path):
    plan = lr.setup(tmp_path / "ws")
    task = plan["b3"]["order"][0]
    ok, line = lp.check(tmp_path / "ws", task, "b3", lr.FIXTURE)
    assert not ok and line


def test_a_suffix_renames_the_sessions_and_changes_every_folder_and_prompt(tmp_path):
    plain, renamed = lr.sessions(), lr.sessions(suffix="r")
    assert list(renamed) == ["b1r", "b2r", "b3r", "b4r"] and list(renamed.values()) == list(plain.values())
    root = tmp_path / "ws"
    a = lr.setup(root)
    b = lr.setup(root, suffix="r")
    assert list(b) == list(renamed) and json.loads((root / "sessions.json").read_text()) == b
    for x, y in zip(a, b):
        assert a[x]["order"] == b[y]["order"]
        for t, pa, pb in zip(a[x]["order"], a[x]["prompts"], b[y]["prompts"]):
            assert lp.folder(t, x) != lp.folder(t, y) and pa != pb and str(root / lp.folder(t, y)) in pb
            assert (root / lp.folder(t, y) / "solution.py").exists()
