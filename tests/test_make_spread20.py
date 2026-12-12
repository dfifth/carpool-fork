"""Tests for the round-20 fixture generator (`fixtures/make_spread20.py`), the fail-fast test runner, and the committed fixture
`fixtures/spread20`: the runner's stopping rule and exit codes, the plan (fault counts, modules, seeds), the per-task faults, and the
offline validity of every task. The mutation engine itself is `make_mixed19`'s and is tested in `test_make_mixed19.py`."""
from __future__ import annotations

import collections
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path("bench/optimizer_lab/fixtures")
spec = importlib.util.spec_from_file_location("make_spread20", HERE / "make_spread20.py")
g = importlib.util.module_from_spec(spec)
sys.modules["make_spread20"] = g
spec.loader.exec_module(g)
FIXTURE = HERE / "spread20"
needs_fixture = pytest.mark.skipif(not (FIXTURE / "manifest.json").exists(), reason="fixture not generated yet")
needs_py313 = pytest.mark.skipif(sys.version_info[:2] != (3, 13), reason="the committed sources are those of CPython 3.13")


def project(tmp_path: Path, tests: str, solution: str = "VALUE = 1\n") -> Path:
    d = tmp_path / "p"
    d.mkdir()
    (d / "solution.py").write_text(solution)
    (d / "test_solution.py").write_text(tests)
    return d


def run(d: Path, runner: Path = g.FAILFAST):
    done = subprocess.run([sys.executable, str(runner), str(d)], capture_output=True, text=True, timeout=30)
    return done.returncode, done.stdout


TESTS = (
    "import solution as m\n"
    "def test_a():\n    assert m.VALUE == 1\n"
    "def test_b():\n    assert m.VALUE == 2\n"
    "def test_c():\n    assert m.VALUE == 3\n"
    "def test_d():\n    assert m.VALUE == 1\n"
)


def test_failfast_runner_stops_at_the_first_failure_and_reports_it_once(tmp_path):
    code, out = run(project(tmp_path, TESTS))
    assert code == 1
    assert out.count(" FAILED ") == 1 and out.count(" PASSED ") == 1
    assert "test_solution.py::test_a PASSED" in out and "test_solution.py::test_b FAILED" in out
    assert "test_c" not in out.replace("::test_b", "") or "test_solution.py::test_c" not in out      # never reached
    assert "test_solution.py::test_d" not in out
    assert "collected 4 items" in out and "FAILURES" in out and "AssertionError" in out
    assert out.strip().splitlines()[-1].strip("= ").endswith("1 failed, 1 passed; stopped at the first failure")


def test_failfast_runner_exits_zero_only_when_every_test_passes(tmp_path):
    code, out = run(project(tmp_path, TESTS, "VALUE = 1\n").parent / "p", g.FAILFAST) if False else (None, None)
    d = tmp_path / "q"
    d.mkdir()
    (d / "solution.py").write_text("VALUE = 1\n")
    (d / "test_solution.py").write_text("import solution as m\ndef test_a():\n    assert m.VALUE == 1\ndef test_b():\n    assert m.VALUE > 0\n")
    code, out = run(d)
    assert code == 0 and out.count(" PASSED ") == 2 and " FAILED " not in out
    assert out.strip().splitlines()[-1].strip("= ") == "2 passed"


def test_failfast_runner_reports_an_import_error_like_the_ordinary_runner(tmp_path):
    d = project(tmp_path, TESTS, "def broken(:\n")
    code, out = run(d)
    ordinary_code, ordinary_out = run(d, Path("bench/optimizer_lab/fixtures/confirm3/run_tests.py"))
    assert code == 1 and ordinary_code == 1
    assert "collected 0 items / 1 error" in out and out.strip().splitlines()[-1].strip("= ") == "1 error"
    assert out == ordinary_out


def test_failfast_runner_agrees_with_the_ordinary_runner_on_the_first_failure(tmp_path):
    d = project(tmp_path, TESTS)
    _, fast = run(d)
    _, full = run(d, Path("bench/optimizer_lab/fixtures/confirm3/run_tests.py"))
    assert full.count(" FAILED ") == 2 and fast.count(" FAILED ") == 1
    first = next(line for line in full.splitlines() if line.startswith("FAILED test_solution.py::"))
    assert first in fast


def test_failfast_helper_counts_the_exit_code_and_the_lines(tmp_path):
    assert g.failfast(project(tmp_path, TESTS)) == (1, 1, 1)


def test_changed_lines_counts_differing_lines_and_requires_the_same_length():
    assert g.changed_lines(b"a\nb\nc\n", b"a\nB\nc\n") == 1
    assert g.changed_lines(b"a\nb\nc\n", b"a\nb\nc\n") == 0
    assert g.changed_lines(b"a\nb\nc\n", b"x\ny\nc\n") == 2
    with pytest.raises(AssertionError):
        g.changed_lines(b"a\nb\n", b"a\nb\nc\n")


def test_task_names_follow_the_plan_order():
    names = g.task_names({"m1": ["fix1", "fix8"], "m2": ["fix2"]})
    assert names == {"m1_a": ("m1", "fix1"), "m1_b": ("m1", "fix8"), "m2_a": ("m2", "fix2")}


def test_plan_has_the_registered_composition():
    names = g.task_names(g.PLAN)
    kinds = collections.Counter(k for _, k in names.values())
    assert len(names) == 24 and kinds == {"fix1": 12, "fix2": 4, "fix4": 4, "fix8": 4}
    assert set(g.PLAN) == {"ipaddress", "statistics", "calendar", "difflib", "fractions", "ntpath"}
    assert all(len(v) == 4 for v in g.PLAN.values())
    assert sum(g.NUM_FAULTS[k] for _, k in names.values()) == 68
    assert g.NUM_FAULTS == {"fix1": 1, "fix2": 2, "fix4": 4, "fix8": 8}
    assert all(g.PLAN[m].count("fix8") == 1 for m in ("ipaddress", "statistics", "calendar", "difflib"))
    assert (g.SEED_BASE, g.PROBE_SEED_BASE) == (20265101, 20265001)


def test_probe_plan_is_other_tasks_than_the_batch():
    assert g.PROBE_PLAN == {"ipaddress": ["fix1", "fix4", "fix8"], "statistics": ["fix1", "fix4", "fix8"]}
    batch = range(g.SEED_BASE + 1, g.SEED_BASE + 25)
    probe = range(g.PROBE_SEED_BASE + 1, g.PROBE_SEED_BASE + 7)
    assert not set(batch) & set(probe)


def test_every_module_of_the_plan_has_enough_usable_functions_for_its_faults():
    # counted offline by `--count` (addendum U): functions with a mutant killed alone by one to three tests
    qualifying = {"ipaddress": 34, "statistics": 25, "calendar": 24, "difflib": 19, "fractions": 19, "ntpath": 12}
    for module, kinds in g.PLAN.items():
        assert qualifying[module] >= max(g.NUM_FAULTS[k] for k in kinds)
        assert qualifying[module] >= 12


def test_build_makes_valid_tasks_for_a_small_plan(tmp_path):
    out = tmp_path / "f"
    manifest = g.build(out, {"colorsys": ["fix1", "fix2", "fix4"]}, 777)
    assert sorted(manifest) == ["colorsys_a", "colorsys_b", "colorsys_c"]
    assert [manifest[t]["faults"] for t in sorted(manifest)] == [1, 2, 4]
    assert (out / "run_tests.py").read_text() == g.FAILFAST.read_text()
    res = g.check(out)
    assert all(v["ordinary"][0] >= 1 for v in res.values())
    tasks = json.loads((out / "tasks.json").read_text())
    assert tasks["colorsys_a"]["variant"] == "fix1" and tasks["colorsys_c"]["kind"] == "fix"
    assert "114 lines" in tasks["colorsys_a"]["issue"] or "lines" in tasks["colorsys_a"]["issue"]
    assert json.loads((out / "manifest.json").read_text())["seed_base"] == 777


def test_check_rejects_a_task_whose_faults_do_not_match_the_manifest(tmp_path):
    out = tmp_path / "f"
    g.build(out, {"colorsys": ["fix2"]}, 5)
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["tasks"]["colorsys_a"]["faults"] = 3
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(AssertionError):
        g.check(out)


def test_check_rejects_a_solution_that_passes_every_test(tmp_path):
    out = tmp_path / "f"
    g.build(out, {"colorsys": ["fix1"]}, 5)
    (out / "colorsys_a" / "solution.py").write_bytes(g.mk.load_source("colorsys"))
    with pytest.raises(AssertionError):
        g.check(out)


# --- the committed fixture ---------------------------------------------------------------------------------------
@needs_fixture
def test_committed_fixture_has_the_registered_composition():
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    tasks = manifest["tasks"]
    assert manifest["seed_base"] == g.SEED_BASE and len(tasks) == 24
    assert collections.Counter(t["variant"] for t in tasks.values()) == {"fix1": 12, "fix2": 4, "fix4": 4, "fix8": 4}
    assert collections.Counter(t["module"] for t in tasks.values()) == {m: 4 for m in g.PLAN}
    assert sum(t["faults"] for t in tasks.values()) == 68
    assert {k: (t["module"], t["variant"]) for k, t in tasks.items()} == g.task_names(g.PLAN)
    assert sorted(json.loads((FIXTURE / "tasks.json").read_text())) == sorted(tasks)
    assert (FIXTURE / "run_tests.py").read_text() == g.FAILFAST.read_text()


@needs_fixture
@needs_py313
def test_committed_fixture_faults_are_in_different_functions_and_lines_and_each_task_fails():
    tasks = json.loads((FIXTURE / "manifest.json").read_text())["tasks"]
    lines_by_module = collections.defaultdict(list)
    for name, t in tasks.items():
        assert len(t["changes"]) == t["faults"] and len({c["function"] for c in t["changes"]}) == t["faults"]
        assert all(1 <= c["tests_killed_alone"] <= 3 for c in t["changes"])
        assert t["failing_at_start"] >= 1 and t["tests"] >= 8
        src = (FIXTURE / name / "solution.py").read_text().splitlines()
        orig = g.mk.load_source(t["module"]).decode().splitlines()
        lines_by_module[t["module"]].append({i for i, (a, b) in enumerate(zip(orig, src)) if a != b})
    for module, sets in lines_by_module.items():
        assert not any(a & b for i, a in enumerate(sets) for b in sets[i + 1:]), module     # no fault position shared by two tasks


@needs_fixture
@needs_py313
def test_committed_fixture_passes_the_offline_checks():
    res = g.check(FIXTURE)
    assert len(res) == 24
    assert all(v["ordinary"][0] >= 1 for v in res.values())


@needs_fixture
def test_committed_fixture_has_no_path_or_account_in_its_records():
    text = (FIXTURE / "manifest.json").read_text() + (FIXTURE / "tasks.json").read_text()
    assert not re.search(r"/home|/tmp|/root|@|\\\\Users", text)


# --- the generator reproduces the record; `check` rejects each kind of broken task ---------------------------------------
@needs_fixture
@needs_py313
@pytest.mark.parametrize("module", ["fractions", "ntpath"])
def test_regenerating_a_module_reproduces_its_committed_tasks_byte_for_byte(tmp_path, module):
    idx = list(g.PLAN).index(module)
    out = tmp_path / "f"
    g.build(out, {module: g.PLAN[module]}, g.SEED_BASE + 4 * idx)          # the seeds of the module's four tasks in the full build
    committed = json.loads((FIXTURE / "manifest.json").read_text())["tasks"]
    committed_tasks = json.loads((FIXTURE / "tasks.json").read_text())
    new = json.loads((out / "manifest.json").read_text())["tasks"]
    assert sorted(new) == sorted(t for t in committed if t.startswith(module + "_")) and len(new) == 4
    for name in new:
        assert new[name] == committed[name]
        assert (out / name / "solution.py").read_bytes() == (FIXTURE / name / "solution.py").read_bytes()
        assert (out / name / "test_solution.py").read_text() == (FIXTURE / name / "test_solution.py").read_text()
        assert json.loads((out / "tasks.json").read_text())[name] == committed_tasks[name]


@pytest.fixture()
def built(tmp_path):
    out = tmp_path / "f"
    g.build(out, {"colorsys": ["fix1", "fix2"]}, 11)
    return out


def edit_manifest(out, fn):
    path = out / "manifest.json"
    data = json.loads(path.read_text())
    fn(data["tasks"])
    path.write_text(json.dumps(data))


def test_check_rejects_a_solution_with_an_extra_changed_line(built):
    assert g.check(built)
    sol = built / "colorsys_a" / "solution.py"
    lines = sol.read_text().split("\n")
    lines[0] += " "                                  # a harmless extra difference: the tests still fail the same way
    sol.write_text("\n".join(lines))
    with pytest.raises(AssertionError, match=r"^colorsys_a$"):
        g.check(built)


def test_check_rejects_two_faults_recorded_in_one_function(built):
    edit_manifest(built, lambda t: t["colorsys_b"]["changes"][1].update(function=t["colorsys_b"]["changes"][0]["function"]))
    with pytest.raises(AssertionError, match=r"^colorsys_b$"):
        g.check(built)


def test_check_rejects_a_wrong_failing_count_and_a_task_that_passes_all_tests(built):
    edit_manifest(built, lambda t: t["colorsys_a"].update(failing_at_start=t["colorsys_a"]["failing_at_start"] + 1))
    with pytest.raises(AssertionError, match=r"colorsys_a', \(\d+, \d+\)\)"):
        g.check(built)
    edit_manifest(built, lambda t: t["colorsys_a"].update(failing_at_start=0))
    sol = built / "colorsys_a" / "solution.py"
    original = g.mk.load_source("colorsys").decode().split("\n")
    original[0] += " "                              # one differing line (so the fault count matches) that no test notices
    sol.write_text("\n".join(original))
    with pytest.raises(AssertionError, match=r"colorsys_a', \(0, \d+\)\)"):
        g.check(built)


@needs_py313
def test_count_qualifying_counts_functions_with_a_mutant_killed_by_one_to_three_tests(monkeypatch):
    monkeypatch.setattr(g.mk, "SPECS", {"colorsys": g.mk.SPECS["colorsys"]})
    assert g.count_qualifying() == {"colorsys": {"candidates": 114, "qualifying_functions": 7, "mutants": 85}}
