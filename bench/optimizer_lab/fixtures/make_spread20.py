"""Build the round-20 fixture (`fixtures/spread20/`): 24 tasks from six standard-library modules whose fault count varies from 1 to 8.

Plan addendum U. The engine is that of `make_mixed19` (the module as `solution.py`, golden tests recorded from the unmodified module,
seeded text mutations each killed alone by one to three tests, faults of one task in different functions). What differs: the fault
counts (fix1 12 tasks, fix2 4, fix4 4, fix8 4) and the project's test command, a fail-fast runner (`run_tests_failfast.py`, copied as
`run_tests.py`): it stops at the first failing test, so an agent that does not write its own loop needs about one run and one edit per
fault. Offline checks, no model call: the original passes every test; every task fails at least one test under the ordinary runner;
under the fail-fast runner every task shows exactly one failure; a task's solution differs from the original in exactly its faults.

    python bench/optimizer_lab/fixtures/make_spread20.py                         # writes fixtures/spread20/ and checks every task
    python bench/optimizer_lab/fixtures/make_spread20.py --check                 # only re-checks the committed fixture
    python bench/optimizer_lab/fixtures/make_spread20.py --probe --out DIR       # the six development-probe tasks (not committed)
    python bench/optimizer_lab/fixtures/make_spread20.py --count                 # modules and functions with a usable mutant

The committed fixture is the record (CPython 3.13.18 sources). Public code under the PSF licence; no prompt, reply or path is written.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import difflib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("make_mixed19", HERE / "make_mixed19.py")
mk = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("make_mixed19", mk)
_spec.loader.exec_module(mk)

OUT = HERE / "spread20"
FAILFAST = HERE / "run_tests_failfast.py"
SEED_BASE = 20265101
PROBE_SEED_BASE = 20265001
NUM_FAULTS = {"fix1": 1, "fix2": 2, "fix4": 4, "fix8": 8}
PLAN = {
    "ipaddress": ["fix1", "fix1", "fix2", "fix8"],
    "statistics": ["fix1", "fix1", "fix4", "fix8"],
    "calendar": ["fix1", "fix1", "fix2", "fix8"],
    "difflib": ["fix1", "fix1", "fix4", "fix8"],
    "fractions": ["fix1", "fix1", "fix2", "fix4"],
    "ntpath": ["fix1", "fix1", "fix2", "fix4"],
}
PROBE_PLAN = {"ipaddress": ["fix1", "fix4", "fix8"], "statistics": ["fix1", "fix4", "fix8"]}
SUFFIXES = "abcd"


def task_names(plan: dict[str, list[str]]) -> dict[str, tuple[str, str]]:
    """task id -> (module, kind), ids `<module>_a`, `_b`, ... in plan order."""
    return {f"{m}_{SUFFIXES[i]}": (m, kind) for m, kinds in plan.items() for i, kind in enumerate(kinds)}


def build(out: Path, plan: dict[str, list[str]] = PLAN, seed_base: int = SEED_BASE) -> dict:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy(FAILFAST, out / "run_tests.py")
    tasks, manifest = {}, {}
    task_seed = seed_base
    for module, kinds in plan.items():
        src = mk.load_source(module)
        lines = src.count(b"\n") + 1
        goldens = mk.compute_goldens(module, mk.SPECS[module], src)
        test_text = mk.tests_text(module, mk.SPECS[module], goldens)
        ok = mk.trial(src, test_text)
        assert ok and ok[0] == 0 and ok[1] == len(goldens) and len(goldens) >= 8, (module, ok)
        used: set = set()
        used_starts: set = set()
        for i, kind in enumerate(kinds):
            name = f"{module}_{SUFFIXES[i]}"
            task_seed += 1
            faults = mk.pick_faults(src, test_text, NUM_FAULTS[kind], task_seed, used, used_starts)
            mutated = mk.apply(src, faults)
            res = mk.trial(mutated, test_text)
            assert res and res[0] >= 1, (name, res)
            used |= {f["func"] for f in faults}
            used_starts |= {f["start"] for f in faults}
            d = out / name
            d.mkdir()
            (d / "solution.py").write_bytes(mutated)
            (d / "test_solution.py").write_text(test_text)
            issue = f"The {module} module (solution.py, {lines} lines) returns wrong results for some inputs, and tests fail."
            tasks[name] = {"issue": issue, "function": module, "kind": "fix", "variant": kind}
            manifest[name] = {"module": module, "variant": kind, "faults": NUM_FAULTS[kind], "lines": lines, "tests": len(goldens),
                              "failing_at_start": res[0],
                              "changes": [{"function": f["func"], "kind": f["label"], "tests_killed_alone": f["killed"]} for f in faults]}
    (out / "tasks.json").write_text(json.dumps(tasks, indent=1) + "\n")
    (out / "manifest.json").write_text(json.dumps({"python": sys.version.split()[0], "seed_base": seed_base, "tasks": manifest}, indent=1) + "\n")
    return manifest


def changed_lines(original: bytes, edited: bytes) -> int:
    """Number of lines of `edited` that differ from `original` (the faults are one-line text mutations, so this equals their count)."""
    a, b = original.decode().splitlines(), edited.decode().splitlines()
    assert len(a) == len(b)
    return sum(1 for x, y in zip(a, b) if x != y)


def failfast(d: Path, timeout: int = 20) -> tuple[int, int, int]:
    """(exit code, FAILED lines, PASSED lines) of the fail-fast runner on a task directory."""
    done = subprocess.run([sys.executable, str(FAILFAST), str(d)], capture_output=True, text=True, timeout=timeout)
    return done.returncode, done.stdout.count(" FAILED "), done.stdout.count(" PASSED ")


def check(out: Path) -> dict:
    """Offline validity of a built fixture: faults match the manifest, the original passes, every task fails at least one test under the
    ordinary runner and shows exactly one failure under the fail-fast runner."""
    manifest = json.loads((out / "manifest.json").read_text())["tasks"]
    res = {}
    for name in sorted(manifest):
        m = manifest[name]
        src = mk.load_source(m["module"])
        edited = (out / name / "solution.py").read_bytes()
        assert changed_lines(src, edited) == m["faults"] == len(m["changes"]), name
        assert len({c["function"] for c in m["changes"]}) == m["faults"], name
        ordinary = mk.run_dir(out / name)
        assert ordinary is not None and ordinary[0] == m["failing_at_start"] >= 1, (name, ordinary)
        code, failed, passed = failfast(out / name)
        assert code == 1 and failed == 1, (name, code, failed)
        res[name] = {"ordinary": ordinary, "failfast_passed_before_first_failure": passed}
    return res


def count_qualifying() -> dict[str, dict]:
    """Per module: candidates, functions with at least one mutant killed alone by one to three tests, and those mutants."""
    out = {}
    for module, sp in mk.SPECS.items():
        src = mk.load_source(module)
        test_text = mk.tests_text(module, sp, mk.compute_goldens(module, sp, src))
        cs = mk.candidates(src)
        with cf.ThreadPoolExecutor(4) as ex:
            res = list(ex.map(lambda c: mk.trial(mk.apply(src, [c]), test_text), cs))
        q = collections.Counter(c["func"] for c, r in zip(cs, res) if r is not None and 1 <= r[0] <= mk.MAX_KILL)
        out[module] = {"candidates": len(cs), "qualifying_functions": len(q), "mutants": sum(q.values())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.count:
        print(json.dumps(count_qualifying(), indent=1))
        return
    out = Path(a.out)
    if not a.check:
        if a.probe:
            build(out, PROBE_PLAN, PROBE_SEED_BASE)
        else:
            build(out)
    print(json.dumps(check(out), indent=0))


if __name__ == "__main__":
    main()
