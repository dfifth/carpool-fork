"""Tests for the round-24 workspace helper (`live_r24`): the registered long sessions, the prompts and folders, the re-run suffix and the acceptance
check, on the committed fixture."""
from __future__ import annotations

import json
import sys

from bench.optimizer_lab import baseline_estimate_r24 as r24
from bench.optimizer_lab import live_pilot as lp
from bench.optimizer_lab import live_r24 as live


def test_sessions_follow_the_registered_partitions_and_the_suffix_names_a_rerun():
    s = live.sessions()
    assert list(s) == list(r24.LABELS) and s == r24.partitions()
    r = live.sessions("r")
    assert list(r) == [f"{x}r" for x in r24.LABELS] and list(r.values()) == list(s.values())


def test_setup_builds_one_folder_per_task_and_hashes_task_and_label(tmp_path):
    plan = live.setup(tmp_path)
    assert (tmp_path / "run_tests.py").read_text() == (r24.CONFIRM3 / "run_tests.py").read_text()
    assert json.loads((tmp_path / "sessions.json").read_text()).keys() == plan.keys()
    for label, p in plan.items():
        assert len(p["order"]) == 12 == len(p["prompts"])
        for t, prompt in zip(p["order"], p["prompts"]):
            d = tmp_path / lp.folder(t, label)
            assert d.is_dir() and str(d) in prompt
            assert label not in prompt.replace(lp.folder(t, label), "")        # no session label in the prompt text
    folders = {lp.folder(t, label) for label, p in plan.items() for t in p["order"]}
    assert len(folders) == 72
    again = live.setup(tmp_path / "rerun", "r")
    first = {lp.folder(t, label) for label, p in plan.items() for t in p["order"]}
    assert {lp.folder(t, label) for label, p in again.items() for t in p["order"]}.isdisjoint(first)


def test_check_runs_the_tests_on_a_fresh_copy(tmp_path):
    plan = live.setup(tmp_path)
    label, p = next(iter(plan.items()))
    ok, line = lp.check(tmp_path, p["order"][0], label, r24.CONFIRM3)
    assert ok is False and isinstance(line, str)        # the unsolved task fails its tests


def test_setup_repair_builds_four_one_task_runs_with_new_hashes(tmp_path):
    plan = live.setup_repair(tmp_path)
    assert sorted(plan) == sorted(f"{r24.REPAIR_TASK}-{arm}" for arm in r24.REPAIR_ARMS) and len(plan) == 4
    folders = set()
    for v in plan.values():
        d = tmp_path / lp.folder(r24.REPAIR_TASK, v["arm"])
        assert v["task"] == r24.REPAIR_TASK and d.is_dir() and str(d) in v["prompt"] and v["arm"] not in v["prompt"].replace(lp.folder(r24.REPAIR_TASK, v["arm"]), "")
        folders.add(d.name)
    assert len(folders) == 4 and (tmp_path / "run_tests.py").exists() and (tmp_path / "prompts.json").exists()
    session_folders = {lp.folder(t, label) for label, order in live.sessions().items() for t in order}
    assert folders.isdisjoint(session_folders)          # a new prompt, so the first call is not a copy of an earlier one


def test_setup_repair_command_prints_the_four_runs(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["x", "setup-repair", "--root", str(tmp_path)])
    live.main()
    assert capsys.readouterr().out.strip() == str(sorted(f"{r24.REPAIR_TASK}-{arm}" for arm in r24.REPAIR_ARMS))
    assert sum(1 for d in tmp_path.iterdir() if d.is_dir()) == 4
