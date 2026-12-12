"""Round 25 (plan addendum Z): the `pkgs25` fixture and its workspace helper. Offline, no model call."""
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bench.optimizer_lab import live_pilot as lp
from bench.optimizer_lab import live_r25 as l25

mp = l25.mp
FIX = l25.FIXTURE
MAN = json.loads((FIX / "manifest.json").read_text())


def _installed_ok() -> bool:
    try:
        return all(mp.tree_hash(mp.pkg_root(p)) == i["tree_hash"] for p, i in MAN["packages"].items())
    except Exception:  # noqa: BLE001  (a package missing)
        return False


needs_pkgs = pytest.mark.skipif(not _installed_ok(), reason="the installed packages differ from the fixture's recorded trees")


def test_task_list_and_variants():
    tasks = json.loads((FIX / "tasks.json").read_text())
    assert sorted(tasks) == sorted(mp.task_names()) and len(tasks) == 18
    for name, (pkg, module, testfile, kind) in mp.task_names().items():
        spec, man = tasks[name], MAN["tasks"][name]
        assert spec["package"] == man["package"] == pkg and spec["module"] == man["module"] == module
        assert spec["testfile"] == man["testfile"] == testfile and spec["variant"] == man["variant"] == kind
        assert len(man["changes"]) == mp.NUM_FAULTS[kind]
        assert all(c["tests_killed_alone"] >= 1 for c in man["changes"])
        assert man["failing_at_start"] >= 1 and man["tests"] >= 8
        assert (FIX / name / module).is_file()
    assert {t["package"] for t in tasks.values()} == {"joblib", "jsonschema", "mpmath"}
    assert sum(1 for m in MAN["tasks"].values() if m["variant"] == "fix2") == 6


def test_fixture_is_small_and_has_no_package_copy():
    files = [p for p in FIX.rglob("*") if p.is_file()]
    assert sum(p.stat().st_size for p in files) < 1_500_000
    # one mutated module per task, plus runner, tasks.json and manifest
    assert len(files) == 18 + 3


def test_fixture_runner_is_the_source_runner():
    assert (FIX / "run_tests.py").read_bytes() == mp.RUNNER.read_bytes()


def test_privacy_of_fixture_files():
    bad = re.compile(r"/home/|/tmp/|/root/|@[A-Za-z0-9.-]+\.(com|org)|session_[0-9A-Za-z]{6}")
    for name in ("tasks.json", "manifest.json", "run_tests.py"):
        assert not bad.search((FIX / name).read_text()), name


@needs_pkgs
def test_offline_check_passes():
    res = mp.check(FIX)
    assert len(res) == 18 and all("failed" in v for v in res.values())


@needs_pkgs
def test_materialize_rebuilds_folder_and_refuses_changed_package(tmp_path, monkeypatch):
    d = mp.materialize(FIX, "joblib_hashing_a", tmp_path / "w")
    assert (d / "TESTFILE").read_text().strip() == "joblib/test/test_hashing.py"
    assert (d / "joblib" / "hashing.py").read_bytes() == (FIX / "joblib_hashing_a" / "joblib" / "hashing.py").read_bytes()
    assert (d / "joblib" / "func_inspect.py").read_bytes() == (mp.pkg_root("joblib") / "func_inspect.py").read_bytes()
    assert not list(d.rglob("__pycache__"))
    bad = json.loads((FIX / "manifest.json").read_text())
    bad["packages"]["joblib"]["tree_hash"] = "0" * 64
    alt = tmp_path / "alt"
    shutil.copytree(FIX, alt)
    (alt / "manifest.json").write_text(json.dumps(bad))
    with pytest.raises(RuntimeError):
        mp.materialize(alt, "joblib_hashing_a", tmp_path / "w2")


def test_partitions_registered_rule():
    p = l25.partitions()
    assert list(p) == list(l25.SESSION_LABELS)
    for i in (1, 2, 3):
        a, b = p[f"p{i}a"], p[f"p{i}b"]
        assert sorted(a) == sorted(b) and len(a) == 6 and a[0] != b[0] and a != b
        assert len({n.split("_")[0] for n in a}) == 1
    assert {n.split("_")[0] for k in ("p1a", "p2a", "p3a") for n in p[k]} == {"joblib", "jsonschema", "mpmath"}
    import random
    names = sorted(n for n in json.loads((FIX / "tasks.json").read_text()) if n.startswith("joblib"))
    first = list(names)
    random.Random(25001).shuffle(first)
    assert p["p1a"] == first


@needs_pkgs
def test_setup_fresh_and_sessions(tmp_path):
    runs = l25.setup_fresh(tmp_path, ["f1", "f2"])
    assert len(runs) == 36
    for key, r in runs.items():
        assert Path(r["dir"]).is_dir() and (Path(r["dir"]) / "TESTFILE").is_file()
        assert "f1" not in r["prompt"] and "f2" not in r["prompt"]  # the arm label is hashed into the folder
        assert r["task"] in key and "run_tests.py" in r["prompt"] and json.loads((FIX / "tasks.json").read_text())[r["task"]]["testfile"] in r["prompt"]
    assert len({r["dir"] for r in runs.values()}) == 36
    assert (tmp_path / "run_tests.py").read_bytes() == (FIX / "run_tests.py").read_bytes()
    plan = l25.setup_sessions(tmp_path / "s")
    assert sorted(plan) == sorted(l25.SESSION_LABELS) and all(len(v["prompts"]) == 6 for v in plan.values())


@needs_pkgs
def test_check_rejects_the_fault_and_accepts_the_original_module(tmp_path):
    runs = l25.setup_fresh(tmp_path, ["f1"])
    task = "mpmath_linalg_a"
    ok, line = l25.check(tmp_path, task, "f1")
    assert not ok and "failed" in line
    spec = json.loads((FIX / "tasks.json").read_text())[task]
    d = tmp_path / lp.folder(task, "f1")
    shutil.copy(mp.pkg_root("mpmath").parent / spec["module"], d / spec["module"])
    ok, line = l25.check(tmp_path, task, "f1")
    assert ok and "passed" in line and not re.search(r"\d\.\d+s", line)
    # an edited test file is put back: a run that weakens the tests does not pass the faulty module
    shutil.copy(FIX / task / spec["module"], d / spec["module"])
    (d / spec["testfile"]).write_text("def test_x():\n    pass\n")
    ok, _ = l25.check(tmp_path, task, "f1")
    assert not ok


@needs_pkgs
def test_runner_output_has_no_timing_and_failfast(tmp_path):
    l25.setup_fresh(tmp_path, ["f1"])
    d = tmp_path / lp.folder("joblib_hashing_b", "f1")
    out1 = subprocess.run([sys.executable, str(tmp_path / "run_tests.py"), str(d)], capture_output=True, text=True)
    out2 = subprocess.run([sys.executable, str(tmp_path / "run_tests.py"), str(d)], capture_output=True, text=True)
    assert out1.returncode == 1 and out1.stdout == out2.stdout
    assert re.search(r"1 failed", out1.stdout) and not re.search(r"in \d+\.\d+s", out1.stdout)
    assert not list(d.rglob("__pycache__"))
