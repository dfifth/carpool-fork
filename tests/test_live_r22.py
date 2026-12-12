"""Tests for the round-22 workspace helper (`live_r22`): the registered sessions of E1, E2 and F, the prompts and folders, the re-run suffix and
the acceptance check, on the committed fixtures."""
from __future__ import annotations

import json
from pathlib import Path

from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import live_pilot as lp
from bench.optimizer_lab import live_r22 as live


def test_sessions_follow_the_registered_partitions_and_the_suffix_names_a_rerun():
    for b in r22.BATCHES:
        s = live.sessions(b)
        assert list(s) == list(r22.LABELS[b]) and s == r22.expected_partitions()[b]
        r = live.sessions(b, "r")
        assert list(r) == [f"{x}r" for x in r22.LABELS[b]] and list(r.values()) == list(s.values())


def test_setup_builds_one_folder_per_task_and_hashes_task_and_label(tmp_path):
    for b in r22.BATCHES:
        root = tmp_path / b
        plan = live.setup(root, b)
        assert (root / "run_tests.py").exists() and json.loads((root / "sessions.json").read_text()).keys() == plan.keys()
        for label, p in plan.items():
            assert len(p["order"]) == 6 == len(p["prompts"])
            for t, prompt in zip(p["order"], p["prompts"]):
                d = root / lp.folder(t, label)
                assert d.is_dir() and str(d) in prompt
                assert label not in prompt.replace(lp.folder(t, label), "")        # no arm or session label in the prompt text
        folders = {lp.folder(t, label) for label, p in plan.items() for t in p["order"]}
        assert len(folders) == 24
    again = live.setup(tmp_path / "rerun", "E1", "r")
    assert {lp.folder(t, l) for l, p in again.items() for t in p["order"]}.isdisjoint({lp.folder(t, l) for l, p in live.setup(tmp_path / "x", "E1").items() for t in p["order"]})


def test_the_fixture_of_each_batch_and_the_test_runner(tmp_path):
    assert live.fixture_of("E1") == live.fixture_of("E2") == r22.CONFIRM3 and live.fixture_of("F") == r22.SPREAD20
    live.setup(tmp_path / "f", "F")
    assert (tmp_path / "f" / "run_tests.py").read_text() == (r22.SPREAD20 / "run_tests.py").read_text()
    live.setup(tmp_path / "e", "E2")
    assert (tmp_path / "e" / "run_tests.py").read_text() == (r22.CONFIRM3 / "run_tests.py").read_text()


def test_check_runs_the_tests_on_a_fresh_copy(tmp_path):
    plan = live.setup(tmp_path, "E1")
    label, order = next(iter(plan.items()))[0], next(iter(plan.values()))["order"]
    ok, line = lp.check(tmp_path, order[0], label, live.fixture_of("E1"))
    assert ok is False and isinstance(line, str)        # the unsolved task fails its tests
