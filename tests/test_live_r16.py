"""Tests for the round 16 workspace helper (addendum Q): batch C."""
from __future__ import annotations

import json

from bench.optimizer_lab import baseline_estimate_r16 as r16
from bench.optimizer_lab import live_pilot as lp
from bench.optimizer_lab import live_r13 as lr13
from bench.optimizer_lab import live_r15 as lr15
from bench.optimizer_lab import live_r16 as lr


def test_sessions_are_the_registered_third_partition():
    s = lr.sessions()
    assert list(s) == ["c1", "c2", "c3", "c4"] and all(len(v) == 6 for v in s.values())
    tasks = sorted(lp.tasks(lr.FIXTURE))
    assert len(tasks) == 24 and sorted(x for v in s.values() for x in v) == tasks
    assert s == r16.partition_c(tasks) and r16.find_seed(tasks) == 20264277
    for earlier in (lr13.sessions(), lr15.sessions()):
        assert all(earlier[x] != s[y] for x in earlier for y in s)
        assert max(len(set(earlier[x]) & set(s[y])) for x in earlier for y in s) <= 3
    pos = lambda d: {t: p for v in d.values() for p, t in enumerate(v)}
    assert all(pos(s)[t] != pos(lr13.sessions())[t] and pos(s)[t] != pos(lr15.sessions())[t] for t in tasks)


def test_a_suffix_renames_a_re_run_and_changes_every_folder(tmp_path):
    a, r = lr.sessions(), lr.sessions(suffix="r")
    assert list(r) == ["c1r", "c2r", "c3r", "c4r"] and [r[k + "r"] for k in a] == list(a.values())
    plan, plan_r = lr.setup(tmp_path / "ws"), lr.setup(tmp_path / "ws", suffix="r")
    folders = {lp.folder(t, label) for label, p in {**plan, **plan_r}.items() for t in p["order"]}
    assert len(folders) == 48                                             # no folder (and so no prompt) is shared with the first attempt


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
            assert "baseline" not in text and "grouped" not in text and "session" not in text.lower()
    names = {lp.folder(t, label) for label, p in plan.items() for t in p["order"]}
    assert len(names) == 24
    assert not names & {lp.folder(t, label) for sess in (lr13.sessions(), lr15.sessions(), lr15.sessions(suffix="r")) for label, p in sess.items() for t in p}


def test_check_reports_a_failing_task_before_any_fix(tmp_path):
    plan = lr.setup(tmp_path / "ws")
    task = plan["c3"]["order"][0]
    ok, line = lp.check(tmp_path / "ws", task, "c3", lr.FIXTURE)
    assert ok is False
