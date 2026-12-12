"""Build the round-31 fixture (`fixtures/pkgs31/`): 48 bug-fix tasks in four whole real packages that no earlier round used as task material.

Round 31, confirmation of candidate C on calls. The builder of round 25 (`make_pkgs25`) with another plan: four packages, twelve tasks each, in
modules whose own upstream test file kills the injected faults: glom (`matching.py`, `mutation.py`, `streaming.py`, `reduction.py` against their
test files in `glom/test/`), pint (`util.py`, `pint_eval.py`, `facets/system/objects.py` against `test_systems.py`, `facets/plain/definitions.py`
against `test_definitions.py`, in `pint/testsuite/`), simplejson (`encoder.py` and `__init__.py` against `tests/test_dump.py`, `errors.py`,
`tool.py`, `decoder.py`), toolz (`itertoolz.py`, `dicttoolz.py`, `functoolz.py`, `_signatures.py` against `tests/test_inspect_args.py`). Per module
three tasks (two with one injected fault, one with two) unless its mutable sites do not allow it (`MODULE_KINDS`, found by the builder's own
search before any run: glom's streaming takes three one-fault tasks; simplejson's `tool.py` two and `decoder.py` one, because the compiled
speed-ups of simplejson bypass most of its pure-Python decoder). Same checks as rounds 25 and 30: every unmodified module passes its test file
under the runner (`run_tests_pkg31.py`), every task fails under it, a task's module differs from the original in exactly its faults, the
folder's copy of the package is the one imported.

    python bench/optimizer_lab/fixtures/make_pkgs31.py            # builds fixtures/pkgs31/ and checks every task
    python bench/optimizer_lab/fixtures/make_pkgs31.py --check    # only re-checks the committed fixture against the installed packages

Public code under the packages' own licences; no prompt, reply or path is written.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("make_pkgs25", HERE / "make_pkgs25.py")
base = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("make_pkgs25", base)
_spec.loader.exec_module(base)

OUT = HERE / "pkgs31"
RUNNER = HERE / "run_tests_pkg31.py"
SEED_BASE = 31000100
PLAN = {
    "glom": [("glom/matching.py", "glom/test/test_match.py"), ("glom/mutation.py", "glom/test/test_mutation.py"),
             ("glom/streaming.py", "glom/test/test_streaming.py"), ("glom/reduction.py", "glom/test/test_reduction.py")],
    "pint": [("pint/util.py", "pint/testsuite/test_util.py"), ("pint/pint_eval.py", "pint/testsuite/test_pint_eval.py"),
             ("pint/facets/system/objects.py", "pint/testsuite/test_systems.py"),
             ("pint/facets/plain/definitions.py", "pint/testsuite/test_definitions.py")],
    "simplejson": [("simplejson/encoder.py", "simplejson/tests/test_dump.py"), ("simplejson/__init__.py", "simplejson/tests/test_dump.py"),
                   ("simplejson/errors.py", "simplejson/tests/test_errors.py"), ("simplejson/tool.py", "simplejson/tests/test_tool.py"),
                   ("simplejson/decoder.py", "simplejson/tests/test_decode.py")],
    "toolz": [("toolz/itertoolz.py", "toolz/tests/test_itertoolz.py"), ("toolz/dicttoolz.py", "toolz/tests/test_dicttoolz.py"),
              ("toolz/functoolz.py", "toolz/tests/test_functoolz.py"), ("toolz/_signatures.py", "toolz/tests/test_inspect_args.py")],
}
MODULE_KINDS = {"glom/streaming.py": ("fix1", "fix1", "fix1"),       # the builder's search finds no task with two faults
                "simplejson/tool.py": ("fix1", "fix1"),             # two killable functions only
                "simplejson/decoder.py": ("fix1",)}                 # the compiled speed-ups bypass most of the pure-Python decoder
MIN_TESTS = 4
TEST_ENV: dict = {}


def run_tests(tree: Path, testfile: str):
    """(failed, passed) of the whole test file in `tree` (no fail-fast), None on timeout or collection error."""
    cmd = [sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider", "-p", "no:warnings", testfile]
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "PATH": "/usr/bin:/bin:/usr/local/bin"} | TEST_ENV
    try:
        return base._counts(subprocess.run(cmd, cwd=tree, env=env, capture_output=True, text=True, timeout=base.TRIAL_TIMEOUT))
    except subprocess.TimeoutExpired:
        return None


def configure() -> None:
    base.OUT, base.RUNNER, base.SEED_BASE, base.PLAN, base.run_tests, base.MIN_TESTS = OUT, RUNNER, SEED_BASE, PLAN, run_tests, MIN_TESTS
    base.MODULE_KINDS = MODULE_KINDS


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
