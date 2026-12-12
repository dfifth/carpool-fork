"""Build the round-32 fixture (`fixtures/pkgs32/`): 48 bug-fix tasks in four whole real packages that no earlier round used as task material.

Round 32, confirmation of candidate F (dollars) and candidate C (calls). The builder of round 25 (`make_pkgs25`) with another plan: four
packages, twelve tasks each, in modules whose own upstream test file kills the injected faults: pyflakes (`checker.py` against
`test/test_other.py`, `api.py` (four tasks) and `reporter.py` (two one-fault tasks: the builder's search finds no task with two faults) against
`test/test_api.py`), zict (`lru.py`, `buffer.py`, `file.py` three tasks each, all one-fault but one in `lru.py`, `sieve.py` two and `cache.py` one
one-fault task: the builder's search finds too few catchable faults for more, against their test files), parsimonious (`expressions.py`, `grammar.py`, `nodes.py`), transaction (`_transaction.py`, `_manager.py`, six tasks each: the
builder's search finds no killable fault in `weakset.py`). Tasks per
module are set in `MODULE_KINDS` (one injected fault, or two for fix2), up to six per module (suffixes a to f). Same checks as rounds 25, 30
and 31: every unmodified module passes its test file under the runner (`run_tests_pkg32.py`), every task fails under it, a task's module
differs from the original in exactly its faults, the folder's copy of the package is the one imported. New here: a chosen fault set
must also finish three more runs of its test file without a timeout (`stable_pick`).

    python bench/optimizer_lab/fixtures/make_pkgs32.py            # builds fixtures/pkgs32/ and checks every task
    python bench/optimizer_lab/fixtures/make_pkgs32.py --check    # only re-checks the committed fixture against the installed packages

Public code under the packages' own licences; no prompt, reply or path is written.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("make_pkgs25", HERE / "make_pkgs25.py")
base = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("make_pkgs25", base)
_spec.loader.exec_module(base)

OUT = HERE / "pkgs32"
RUNNER = HERE / "run_tests_pkg32.py"
SEED_BASE = 32000100
PLAN = {
    "parsimonious": [("parsimonious/expressions.py", "parsimonious/tests/test_expressions.py"),
                     ("parsimonious/grammar.py", "parsimonious/tests/test_grammar.py"),
                     ("parsimonious/nodes.py", "parsimonious/tests/test_nodes.py")],
    "pyflakes": [("pyflakes/checker.py", "pyflakes/test/test_other.py"), ("pyflakes/api.py", "pyflakes/test/test_api.py"),
                 ("pyflakes/reporter.py", "pyflakes/test/test_api.py")],
    "transaction": [("transaction/_transaction.py", "transaction/tests/test__transaction.py"),
                    ("transaction/_manager.py", "transaction/tests/test__manager.py")],
    "zict": [("zict/lru.py", "zict/tests/test_lru.py"), ("zict/buffer.py", "zict/tests/test_buffer.py"),
             ("zict/file.py", "zict/tests/test_file.py"), ("zict/sieve.py", "zict/tests/test_sieve.py"),
             ("zict/cache.py", "zict/tests/test_cache.py")],
}
MODULE_KINDS = {"parsimonious/expressions.py": ("fix1", "fix1", "fix2", "fix1"),
                "parsimonious/grammar.py": ("fix1", "fix1", "fix2", "fix1"),
                "parsimonious/nodes.py": ("fix1", "fix1", "fix2", "fix1"),
                "pyflakes/checker.py": ("fix1", "fix1", "fix2", "fix1", "fix1", "fix2"),
                "pyflakes/api.py": ("fix1", "fix1", "fix2", "fix1"),
                "pyflakes/reporter.py": ("fix1", "fix1"),             # the builder finds no task with two faults
                "transaction/_transaction.py": ("fix1", "fix1", "fix2", "fix1", "fix1", "fix1"),
                "transaction/_manager.py": ("fix1", "fix1", "fix2", "fix1", "fix1", "fix1"),   # weakset.py: no killable fault
                "zict/buffer.py": ("fix1", "fix1", "fix1"),   # only one catchable fault for a two-fault task
                "zict/file.py": ("fix1", "fix1", "fix1"),   # likewise, and only three catchable faults in all
                "zict/sieve.py": ("fix1", "fix1"),   # only two catchable faults in all
                "zict/cache.py": ("fix1",)}   # the twelfth zict task, last in the plan so no other task's seed moves
SUFFIXES = "abcdef"
MIN_TESTS = 4
STABLE_RUNS = 3      # a chosen fault set must also finish (no timeout) this many more runs of its test file
TEST_ENV: dict = {}


def run_tests(tree: Path, testfile: str):
    """(failed, passed) of the whole test file in `tree` (no fail-fast), None on timeout or collection error."""
    cmd = [sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider", "-p", "no:warnings", testfile]
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "PATH": "/usr/bin:/bin:/usr/local/bin"} | TEST_ENV
    try:
        return base._counts(subprocess.run(cmd, cwd=tree, env=env, capture_output=True, text=True, timeout=base.TRIAL_TIMEOUT))
    except subprocess.TimeoutExpired:
        return None


_pick = base.pick_faults


def stable_pick(pkg, module, testfile, src, n, seed, avoid_funcs, avoid_starts, n_tests, workers=4):
    """The round-25 search, then STABLE_RUNS more runs of the test file on the chosen faults: if one times out (a fault that hangs some
    of the time, as one in zict's `Buffer.__len__` does), their sites are excluded, their functions go to the back, and the search runs again."""
    funcs, starts = set(avoid_funcs), set(avoid_starts)
    while True:
        faults = _pick(pkg, module, testfile, src, n, seed, funcs, starts, n_tests, workers)
        with tempfile.TemporaryDirectory() as tmp:
            d = base.copy_pkg(pkg, Path(tmp)).parent
            (d / module).write_bytes(base.mk.apply(src, faults))
            if all(run_tests(d, testfile) is not None for _ in range(STABLE_RUNS)):
                return faults
        funcs |= {f["func"] for f in faults}
        starts |= {f["start"] for f in faults}


def configure() -> None:
    base.OUT, base.RUNNER, base.SEED_BASE, base.PLAN, base.run_tests, base.MIN_TESTS = OUT, RUNNER, SEED_BASE, PLAN, run_tests, MIN_TESTS
    base.MODULE_KINDS, base.SUFFIXES, base.pick_faults = MODULE_KINDS, SUFFIXES, stable_pick


def tasks_file() -> Path:
    return OUT / "tasks.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    configure()
    if not a.check:
        print(len(base.build(OUT)), "tasks built")
    res = base.check(OUT)
    print(len(res), "tasks checked")
    for k, v in res.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
