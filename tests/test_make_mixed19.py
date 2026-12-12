"""Tests for the round-19 fixture generator (`fixtures/make_mixed19.py`) and the committed fixture `fixtures/mixed19`: the mutation
engine on small sources, the golden test files, the stubs of the implement tasks, and the offline validity of every task."""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path("bench/optimizer_lab/fixtures")
spec = importlib.util.spec_from_file_location("make_mixed19", HERE / "make_mixed19.py")
g = importlib.util.module_from_spec(spec)
sys.modules["make_mixed19"] = g
spec.loader.exec_module(g)
FIXTURE = HERE / "mixed19"
needs_fixture = pytest.mark.skipif(not (FIXTURE / "manifest.json").exists(), reason="fixture not generated yet")
needs_py313 = pytest.mark.skipif(sys.version_info[:2] != (3, 13), reason="the committed sources are those of CPython 3.13")

SRC = b'''def f(a, b):
    """doc 1"""
    if a < b and b != 3:
        return a + b - 2
    return a * 4 // 2


class K:
    def m(self, x):
        """doc 2"""
        y = x % 5
        return y or 7
'''


def kinds(cands):
    return sorted((c["func"], c["label"], bytes(SRC[c["start"]:c["end"]]), c["new"]) for c in cands)


def test_candidates_cover_each_operator_class_with_exact_replacements():
    cands = g.candidates(SRC)
    got = kinds(cands)
    expect = sorted([
        ("f", "comparison", b"<", b"<="), ("f", "comparison", b"!=", b"=="), ("f", "boolean", b"and", b"or"),
        ("f", "arithmetic", b"+", b"-"), ("f", "arithmetic", b"-", b"+"), ("f", "arithmetic", b"*", b"//"), ("f", "arithmetic", b"//", b"%"),
        ("f", "constant", b"3", b"2"), ("f", "constant", b"2", b"3"), ("f", "constant", b"4", b"3"), ("f", "constant", b"2", b"3"),
        ("K.m", "arithmetic", b"%", b"//"), ("K.m", "constant", b"5", b"4"), ("K.m", "boolean", b"or", b"and"), ("K.m", "constant", b"7", b"6"),
    ])
    # the constants' direction depends on the byte offset (deterministic); compare operators exactly and constants by class
    ops = [x for x in got if x[1] != "constant"]
    assert ops == [x for x in expect if x[1] != "constant"]
    assert sorted(x[2] for x in got if x[1] == "constant") == sorted(x[2] for x in expect if x[1] == "constant")
    assert {c["func"] for c in cands} == {"f", "K.m"}                 # nothing at module or class level, nothing in docstrings


def test_every_candidate_applies_to_valid_python_that_differs_in_one_place():
    for c in g.candidates(SRC):
        out = g.apply(SRC, [c])
        ast.parse(out)
        assert out != SRC and len(out.splitlines()) == len(SRC.splitlines())
        assert out[:c["start"]] == SRC[:c["start"]] and out[c["start"] + len(c["new"]):] == SRC[c["end"]:]


def test_apply_edits_from_the_end_so_offsets_stay_valid_and_roundtrips_with_no_edits():
    cands = g.candidates(SRC)
    two = [next(c for c in cands if c["label"] == "comparison"), next(c for c in cands if c["func"] == "K.m" and c["label"] == "boolean")]
    out = g.apply(SRC, two)
    assert b"a <= b" in out and b"y and 7" in out and out.count(b"\n") == SRC.count(b"\n")
    assert g.apply(SRC, []) == SRC


def test_candidates_skip_ambiguous_segments_and_comments():
    src = b"def f(a, b):\n    return (a + b) + (a - b)  # a + b\n"
    labels = [(c["label"], src[c["start"]:c["end"]]) for c in g.candidates(src)]
    assert (("arithmetic", b"+") in labels) and (("arithmetic", b"-") in labels)
    src2 = b"def f(a, b):\n    return (a  # c\n            + b)\n"
    assert all(c["label"] != "arithmetic" for c in g.candidates(src2))       # a comment inside the segment: skipped
    src3 = b"def f(a):\n    return a < 1 <= 2\n"
    assert sorted(src3[c["start"]:c["end"]] for c in g.candidates(src3) if c["label"] == "comparison") == [b"<", b"<="]


def test_stub_keeps_signature_and_docstring_and_replaces_the_rest():
    out = g.stub(SRC, "K.m").decode()
    assert out.endswith('    def m(self, x):\n        """doc 2"""\n        raise NotImplementedError') or out.rstrip().endswith("raise NotImplementedError")
    assert '"""doc 2"""' in out and "y = x % 5" not in out and "def f(a, b):" in out and "return a * 4 // 2" in out
    out2 = g.stub(SRC, "f").decode()
    assert '"""doc 1"""' in out2 and "raise NotImplementedError" in out2 and "a + b - 2" not in out2 and "class K:" in out2 and "y = x % 5" in out2
    ast.parse(out2)


def test_stub_of_a_function_without_a_docstring_removes_the_whole_body():
    src = b"def f(x):\n    y = x + 1\n    return y\n\n\ndef g():\n    return 1\n"
    out = g.stub(src, "f").decode()
    assert out.startswith("def f(x):\n    raise NotImplementedError") and "def g():" in out


def test_tests_text_has_one_golden_test_per_call_and_is_valid_python():
    spec_ = {"calls": ["m.f(1, 2)", "_raises(lambda: m.f(0, 0))"], "helpers": None}
    text = g.tests_text("demo", spec_, [3, "ZeroDivisionError"])
    ast.parse(text)
    assert text.count("def test_demo_") == 2 and "eq(_plain(m.f(1, 2)), 3," in text and "'ZeroDivisionError'" in text
    assert "import solution as m" in text and "def _raises" in text and "def _plain" in text


def test_compute_goldens_runs_the_unmodified_source_and_accepts_only_literals():
    spec_ = {"calls": ["m.f(3, 4)", "m.f(1, 9)"], "helpers": None}
    gold = g.compute_goldens("demo", spec_, SRC)
    assert gold == [5, 8]                                          # f(3, 4) = 3 + 4 - 2, f(1, 9) = 1 + 9 - 2
    with pytest.raises(AssertionError):
        g.compute_goldens("demo", {"calls": ["m.K()"], "helpers": None}, SRC)


def test_trial_counts_failures_and_rejects_hangs_and_syntax_errors(tmp_path):
    spec_ = {"calls": ["m.f(3, 4)", "m.f(1, 9)", "m.f(5, 1)"], "helpers": None}
    gold = g.compute_goldens("demo", spec_, SRC)
    text = g.tests_text("demo", spec_, gold)
    assert g.trial(SRC, text) == (0, 3)
    bad = SRC.replace(b"a + b - 2", b"a + b - 1")
    assert g.trial(bad, text) == (2, 1)
    assert g.trial(b"def f(:\n", text) is None
    hang = SRC.replace(b"    if a < b", b"    while True:\n        pass\n    if a < b")
    assert g.trial(hang, text) is None


def test_pick_faults_is_deterministic_distinct_in_function_and_bounded_in_kills():
    spec_ = {"calls": ["m.f(3, 4)", "m.f(1, 9)", "m.f(5, 1)", "m.f(2, 2)", "m.f(0, 7)", "m.K().m(12)", "m.K().m(10)", "m.K().m(3)"], "helpers": None}
    gold = g.compute_goldens("demo", spec_, SRC)
    text = g.tests_text("demo", spec_, gold)
    one = g.pick_faults(SRC, text, 2, 123, set(), set())
    two = g.pick_faults(SRC, text, 2, 123, set(), set())
    assert [(c["start"], c["end"], c["new"]) for c in one] == [(c["start"], c["end"], c["new"]) for c in two]
    assert len({c["func"] for c in one}) == 2 and all(1 <= c["killed"] <= g.MAX_KILL for c in one)
    avoided = g.pick_faults(SRC, text, 1, 123, {"f"}, set())
    assert avoided[0]["func"] == "K.m"                                            # the avoided function is the fallback only
    with pytest.raises(RuntimeError):
        g.pick_faults(SRC, text, 3, 5, set(), set())                              # only two functions can carry a fault


def test_pick_faults_avoids_positions_already_used():
    spec_ = {"calls": ["m.f(3, 4)", "m.f(1, 9)", "m.f(5, 1)", "m.f(2, 2)", "m.f(0, 7)"], "helpers": None}
    text = g.tests_text("demo", spec_, g.compute_goldens("demo", spec_, SRC))
    first = g.pick_faults(SRC, text, 1, 9, set(), set())[0]
    again = g.pick_faults(SRC, text, 1, 9, set(), {first["start"]})[0]
    assert again["start"] != first["start"]


def test_load_source_removes_only_the_c_accelerator_imports():
    bis = g.load_source("bisect").decode()
    assert "_bisect" not in bis and "def bisect_right" in bis and "bisect = bisect_right" in bis
    stat = g.load_source("statistics").decode()
    assert "from _statistics import" not in stat and "def _normal_dist_inv_cdf" in stat
    assert "from _statistics" not in g.load_source("fractions").decode()


def test_specs_are_the_registered_composition():
    assert len(g.SPECS) == 12 and all(len(v["tasks"]) == 2 for v in g.SPECS.values())
    flat = [k for v in g.SPECS.values() for _, k in v["tasks"]]
    assert {k: flat.count(k) for k in ("fix1", "fix2", "fix3", "implement")} == {"fix1": 8, "fix2": 8, "fix3": 4, "implement": 4}
    assert g.NUM_FAULTS == {"fix1": 1, "fix2": 2, "fix3": 3, "implement": 0} and g.SEED_BASE == 20264321 and g.MAX_KILL == 3
    assert all(len(v["calls"]) >= 8 for v in g.SPECS.values())
    for mod, v in g.SPECS.items():
        for suffix, kind in v["tasks"]:
            assert (kind == "implement") == (suffix in v.get("implement", {}))


# --- the committed fixture ----------------------------------------------------------------------------------------------
@needs_fixture
@needs_py313
def test_every_committed_task_fails_at_least_one_test_and_nothing_hangs():
    res = g.check(FIXTURE)
    assert len(res) == 24 and all(r[0] >= 1 for r in res.values())


@needs_fixture
@needs_py313
def test_the_unmodified_module_passes_every_golden_test_of_every_task(tmp_path):
    manifest = json.loads((FIXTURE / "manifest.json").read_text())["tasks"]
    for name, info in sorted(manifest.items()):
        d = tmp_path / name
        d.mkdir()
        (d / "solution.py").write_bytes(g.load_source(info["module"]))
        shutil.copy(FIXTURE / name / "test_solution.py", d / "test_solution.py")
        res = g.run_dir(d)
        assert res == (0, info["tests"]), (name, res)


@needs_fixture
def test_manifest_matches_the_task_files_and_the_registered_kinds():
    data = json.loads((FIXTURE / "manifest.json").read_text())
    tasks = json.loads((FIXTURE / "tasks.json").read_text())
    assert set(data["tasks"]) == set(tasks) and len(tasks) == 24 and data["python"].startswith("3.13") and data["seed_base"] == g.SEED_BASE
    for name, info in data["tasks"].items():
        n_changes = {"fix1": 1, "fix2": 2, "fix3": 3, "implement": 1}[info["variant"]]
        assert len(info["changes"]) == n_changes
        assert (tasks[name]["kind"] == "implement") == (info["variant"] == "implement")
        text = (FIXTURE / name / "solution.py").read_text()
        assert text.count("\n") + 1 == info["lines"] or info["variant"] == "implement"
        assert len(re.findall(r"^def test_", (FIXTURE / name / "test_solution.py").read_text(), flags=re.M)) == info["tests"] >= 8
        if info["variant"] == "implement":
            assert "raise NotImplementedError" in text
        else:
            assert 1 <= info["failing_at_start"] <= 9
            assert all(1 <= c["tests_killed_alone"] <= g.MAX_KILL for c in info["changes"])
            assert len({c["function"] for c in info["changes"]}) == n_changes                  # different functions within a task


@needs_fixture
def test_issue_texts_name_no_function_for_fix_tasks_and_are_one_line():
    manifest = json.loads((FIXTURE / "manifest.json").read_text())["tasks"]
    tasks = json.loads((FIXTURE / "tasks.json").read_text())
    for name, spec_ in tasks.items():
        assert "\n" not in spec_["issue"] and manifest[name]["module"] in spec_["issue"]
        if spec_["kind"] == "fix":
            for c in manifest[name]["changes"]:
                assert c["function"].split(".")[-1] not in spec_["issue"].replace("module", "")
        else:
            assert manifest[name]["changes"][0]["function"] in spec_["issue"] and "docstring" in spec_["issue"]


@needs_fixture
def test_no_accelerator_import_and_no_personal_path_in_the_fixture():
    for p in FIXTURE.glob("*/solution.py"):
        text = p.read_text()
        assert "from _bisect import" not in text and "from _statistics import" not in text
        assert "/home" not in text and "/tmp" not in text and "claude" not in text.lower()
    for p in FIXTURE.glob("*.json"):
        assert "/home" not in p.read_text() and "/tmp" not in p.read_text()
