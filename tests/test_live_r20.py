"""Tests for the round-20 workspace helper (`live_r20`): the registered sessions, the prompts and folders, the fail-fast command in the
prompts, the acceptance check and the probe set-up, on the committed fixture and on a small built fixture."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r20 as r20
from bench.optimizer_lab import live_pilot as lp
from bench.optimizer_lab import live_r20 as live

HERE = Path("bench/optimizer_lab/fixtures")
spec = importlib.util.spec_from_file_location("make_spread20_for_live", HERE / "make_spread20.py")
g = importlib.util.module_from_spec(spec)
sys.modules["make_spread20_for_live"] = g
spec.loader.exec_module(g)
needs_fixture = pytest.mark.skipif(not (r20.FIXTURE / "manifest.json").exists(), reason="fixture not generated yet")
needs_py313 = pytest.mark.skipif(sys.version_info[:2] != (3, 13), reason="the tasks are built from the sources of CPython 3.13")


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    out = tmp_path_factory.mktemp("small") / "f"
    g.build(out, {"colorsys": ["fix1", "fix2", "fix4"]}, 99)
    return out


@needs_fixture
def test_sessions_follow_the_registered_partition_and_suffix_names_a_rerun():
    s = live.sessions()
    assert list(s) == ["d1", "d2", "d3", "d4"] and s == r20.partition_d(r20.fixture_info())
    assert list(live.sessions(suffix="r")) == ["d1r", "d2r", "d3r", "d4r"] and list(live.sessions(suffix="r").values()) == list(s.values())


@needs_fixture
def test_fresh_prepares_one_folder_per_task_and_label_with_the_fail_fast_command(tmp_path):
    runs = live.fresh(tmp_path, ["u1", "u2"])
    assert len(runs) == 48 and len(list(tmp_path.glob("*-*"))) == 48
    assert (tmp_path / "run_tests.py").read_text() == (r20.FIXTURE / "run_tests.py").read_text()
    one = next(r for r in runs.values() if r["task"] == "ipaddress_d" and r["arm"] == "u1")
    assert str(tmp_path / "run_tests.py") in one["prompt"] and "stopped at the first failure" not in one["prompt"]
    assert "ipaddress module (solution.py, 2445 lines)" in one["prompt"] and "fix8" not in one["prompt"] and "8 faults" not in one["prompt"]
    assert "u1" not in one["prompt"] and Path(one["dir"]).name.startswith("ipaddress_d-")
    assert len({r["dir"] for r in runs.values()}) == 48                       # a label is never reused: every folder differs


@needs_fixture
def test_session_prompts_use_each_tasks_own_folder_and_registered_order(tmp_path):
    plan = live.setup_sessions(tmp_path)
    assert sorted(plan) == ["d1", "d2", "d3", "d4"] and all(len(v["order"]) == 6 and len(v["prompts"]) == 6 for v in plan.values())
    for label, v in plan.items():
        for task, prompt in zip(v["order"], v["prompts"]):
            assert str(tmp_path / lp.folder(task, label)) in prompt
            assert (tmp_path / lp.folder(task, label) / "solution.py").exists()
    assert json.loads((tmp_path / "sessions.json").read_text()) == plan


def test_check_accepts_a_repaired_solution_and_rejects_an_unrepaired_one(tmp_path, small):
    runs = lp.setup(tmp_path, ("p1",), small)
    task = "colorsys_a"
    d = Path(runs[f"{task}-p1"]["dir"])
    ok, line = lp.check(tmp_path, task, "p1", small)
    assert not ok and "stopped at the first failure" in line
    (d / "solution.py").write_bytes(g.mk.load_source("colorsys"))
    ok, line = lp.check(tmp_path, task, "p1", small)
    assert ok and line.strip("= ").endswith("passed")


def test_check_ignores_an_agent_edit_of_the_test_file(tmp_path, small):
    runs = lp.setup(tmp_path, ("p1",), small)
    task = "colorsys_b"
    d = Path(runs[f"{task}-p1"]["dir"])
    (d / "test_solution.py").write_text("def test_nothing():\n    assert True\n")
    ok, _ = lp.check(tmp_path, task, "p1", small)
    assert not ok                                              # the registered tests are copied back before the run


@needs_py313
def test_probe_command_prepares_the_six_probe_runs(tmp_path):
    probe = tmp_path / "probe_fixture"
    g.build(probe, g.PROBE_PLAN, g.PROBE_SEED_BASE)
    root = tmp_path / "ws"
    done = subprocess.run([sys.executable, "-m", "bench.optimizer_lab.live_r20", "probe", "--root", str(root), "--fixture", str(probe), "--rep", "p1"],
                          capture_output=True, text=True, env={"PYTHONPATH": ".", "PATH": "/usr/bin:/usr/local/bin:/bin"}, timeout=120)
    assert done.returncode == 0 and "6 probe runs prepared" in done.stdout
    prompts = json.loads((root / "prompts.json").read_text())
    assert sorted(v["task"] for v in prompts.values()) == sorted(f"{m}_{s}" for m in ("ipaddress", "statistics") for s in "abc")
    manifest = json.loads((probe / "manifest.json").read_text())["tasks"]
    assert sorted(v["variant"] for v in manifest.values()) == ["fix1", "fix1", "fix4", "fix4", "fix8", "fix8"]
    assert manifest["ipaddress_a"]["faults"] == 1 and manifest["statistics_c"]["faults"] == 8
    batch = json.loads((r20.FIXTURE / "manifest.json").read_text())["tasks"] if (r20.FIXTURE / "manifest.json").exists() else {}
    if batch:
        for t in manifest:
            assert (probe / t / "solution.py").read_bytes() != (r20.FIXTURE / t / "solution.py").read_bytes()    # other mutants than the batch's


def test_reads_original_is_the_round_19_floor_count():
    from bench.optimizer_lab import live_r19
    assert live.reads_original is live_r19.reads_original
