"""Tests for the round-19 workspace helper (`live_r19.py`): fresh folders per replicate label, the registered sessions, prompts
without an arm label, the implement wording, and the acceptance check on a copy of the unmodified module."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys

import pytest

from bench.optimizer_lab import baseline_estimate_r19 as r19
from bench.optimizer_lab import live_pilot as lp
from bench.optimizer_lab import live_r19 as live

_spec = importlib.util.spec_from_file_location("make_mixed19_live", r19.FIXTURE.parent / "make_mixed19.py")
gen = importlib.util.module_from_spec(_spec)
sys.modules["make_mixed19_live"] = gen
_spec.loader.exec_module(gen)

pytestmark = pytest.mark.skipif(not (r19.FIXTURE / "manifest.json").exists(), reason="fixture not generated yet")


def test_sessions_are_the_registered_partition_with_the_optional_suffix():
    parts = r19.partition_d(r19.fixture_info())
    assert live.sessions() == parts and list(parts) == ["d1", "d2", "d3", "d4"]
    suffixed = live.sessions(suffix="r")
    assert list(suffixed) == ["d1r", "d2r", "d3r", "d4r"] and list(suffixed.values()) == list(parts.values())


def test_fresh_prepares_one_folder_and_prompt_per_task_and_replicate(tmp_path):
    runs = live.fresh(tmp_path, ["r1", "r2"])
    assert len(runs) == 48 and (tmp_path / "run_tests.py").exists() and (tmp_path / "prompts.json").exists()
    prompts = json.loads((tmp_path / "prompts.json").read_text())
    assert set(prompts) == set(runs)
    for key, run in runs.items():
        d = tmp_path / lp.folder(run["task"], run["arm"])
        assert d.is_dir() and (d / "solution.py").exists() and (d / "test_solution.py").exists()
        assert str(d) in run["prompt"] and str(tmp_path / "run_tests.py") in run["prompt"]
    folders = {lp.folder(r["task"], r["arm"]) for r in runs.values()}
    assert len(folders) == 48                                                    # a new folder per task and label


def test_replicate_labels_give_different_folders_and_prompts_for_one_task(tmp_path):
    runs = live.fresh(tmp_path, ["r1", "r2"])
    task = sorted({r["task"] for r in runs.values()})[0]
    a, b = runs[f"{task}-r1"], runs[f"{task}-r2"]
    assert a["dir"] != b["dir"] and a["prompt"] != b["prompt"]


def test_sessions_setup_writes_orders_and_prompts_for_every_task(tmp_path):
    plan = live.setup_sessions(tmp_path)
    assert set(plan) == {"d1", "d2", "d3", "d4"} and all(len(v["order"]) == 6 and len(v["prompts"]) == 6 for v in plan.values())
    stored = json.loads((tmp_path / "sessions.json").read_text())
    assert stored == plan
    for label, v in plan.items():
        for task, prompt in zip(v["order"], v["prompts"]):
            assert str(tmp_path / lp.folder(task, label)) in prompt and (tmp_path / lp.folder(task, label) / "solution.py").exists()
    assert sorted(t for v in plan.values() for t in v["order"]) == sorted(r19.fixture_info())
    again = live.setup_sessions(tmp_path / "other", suffix="r")
    assert set(again) == {"d1r", "d2r", "d3r", "d4r"}
    assert plan["d1"]["prompts"][0] != again["d1r"]["prompts"][0]


def test_implement_tasks_are_worded_as_tasks_and_fix_tasks_as_bug_reports(tmp_path):
    runs = live.fresh(tmp_path, ["r1"])
    kinds = {t: v["kind"] for t, v in json.loads((r19.FIXTURE / "tasks.json").read_text()).items()}
    for run in runs.values():
        if kinds[run["task"]] == "implement":
            assert run["prompt"].startswith("Task: ") and "Complete solution.py so that" in run["prompt"]
        else:
            assert run["prompt"].startswith("Bug report: ") and "Fix solution.py so that" in run["prompt"]
    assert sum(k == "implement" for k in kinds.values()) == 4


def test_prompts_do_not_reveal_the_fault_location_or_the_arm(tmp_path):
    runs = live.fresh(tmp_path, ["r1"])
    manifest = json.loads((r19.FIXTURE / "manifest.json").read_text())["tasks"]
    for run in runs.values():
        info = manifest[run["task"]]
        if info["variant"] != "implement":
            for c in info["changes"]:
                assert c["function"].split(".")[-1] not in run["prompt"]
        assert "fresh" not in run["prompt"].lower() and "grouped" not in run["prompt"].lower() and "carpool" not in run["prompt"].lower()


def test_check_rejects_the_fixture_task_and_accepts_the_unmodified_module(tmp_path):
    live.fresh(tmp_path, ["r1"])
    task = "colorsys_a"
    ok, line = lp.check(tmp_path, task, "r1", live.FIXTURE)
    assert ok is False and "failed" in line
    if sys.version_info[:2] == (3, 13):
        d = tmp_path / lp.folder(task, "r1")
        (d / "solution.py").write_bytes(gen.load_source("colorsys"))
        ok, line = lp.check(tmp_path, task, "r1", live.FIXTURE)
        assert ok is True and "passed" in line


def test_check_runs_the_tasks_own_tests_even_if_the_agent_edited_them(tmp_path):
    live.fresh(tmp_path, ["r1"])
    d = tmp_path / lp.folder("colorsys_a", "r1")
    (d / "test_solution.py").write_text("def test_nothing():\n    assert True\n")
    ok, _ = lp.check(tmp_path, "colorsys_a", "r1", live.FIXTURE)
    assert ok is False                                                          # the original test file is copied back before the run
    shutil.rmtree(d)


def test_main_check_prints_accepted_or_failing(tmp_path, capsys, monkeypatch):
    live.fresh(tmp_path, ["r1"])
    monkeypatch.setattr(sys, "argv", ["live_r19", "check", "--root", str(tmp_path), "--label", "r1", "--task", "colorsys_a"])
    live.main()
    assert capsys.readouterr().out.startswith("failing")


def _transcript(tmp_path, blocks, name="t.jsonl"):
    path = tmp_path / name
    lines = ["not json at all"]
    for kind, payload in blocks:
        if kind == "tool":
            lines.append(json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": payload}]}}))
        else:
            lines.append(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": payload}]}}))
    path.write_text("\n".join(lines) + "\n")
    return path


def test_reads_original_flags_library_paths_and_file_attributes_in_tool_calls_only(tmp_path):
    lib = "/usr/local/lib/python3.13/difflib.py"
    assert live.reads_original(_transcript(tmp_path, [("tool", {"file_path": lib})]), "difflib")
    assert live.reads_original(_transcript(tmp_path, [("tool", {"command": "cat /opt/x/lib/python3.12/site-packages/difflib.py"})], "u.jsonl"), "difflib")
    assert live.reads_original(_transcript(tmp_path, [("tool", {"command": "python3 -c 'import ntpath; print(ntpath.__file__)'"})], "v.jsonl"), "ntpath")


def test_reads_original_ignores_replies_other_modules_the_workdir_and_unreadable_lines(tmp_path):
    lib = "/usr/local/lib/python3.13/difflib.py"
    assert not live.reads_original(_transcript(tmp_path, [("text", f"I looked at {lib}")]), "difflib")           # a reply, not a call
    assert not live.reads_original(_transcript(tmp_path, [("tool", {"file_path": lib})], "o.jsonl"), "ntpath")  # another module
    assert not live.reads_original(_transcript(tmp_path, [("tool", {"file_path": "/work/ntpath_a-0f3a/solution.py"})], "w.jsonl"), "ntpath")
    assert not live.reads_original(_transcript(tmp_path, [("tool", {"command": "ls /usr/local/lib/python3.13/difflib2.py.bak"})], "n.jsonl"), "difflib")
    assert not live.reads_original(_transcript(tmp_path, [("tool", {"command": "python3 -c 'import string; print(string.ascii_letters)'"})], "s.jsonl"), "string")


def test_reads_original_needs_the_library_folder_and_a_whole_module_name(tmp_path):
    assert not live.reads_original(_transcript(tmp_path, [("tool", {"file_path": "/work/python3/difflib.py"})]), "difflib")     # not the library folder
    assert not live.reads_original(_transcript(tmp_path, [("tool", {"command": "print(xntpath.__file__)"})], "x.jsonl"), "ntpath")  # part of a longer name


def test_reads_original_does_not_count_a_tool_result_that_lists_the_path(tmp_path):
    path = tmp_path / "r.jsonl"
    result = {"type": "user", "message": {"content": [{"type": "tool_result", "content": "/usr/local/lib/python3.13/difflib.py"}]}}
    path.write_text(json.dumps(result) + "\n")
    assert not live.reads_original(path, "difflib")
