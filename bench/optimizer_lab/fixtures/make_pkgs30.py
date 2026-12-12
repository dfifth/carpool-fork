"""Build the round-30 fixture (`fixtures/pkgs30/`): 24 bug-fix tasks in four whole real packages that no earlier round used as task material.

Round 30, confirmation of candidate B. The builder of round 25 (`make_pkgs25`) with another plan: four packages, two modules each (einops:
`einops/einops.py` against `einops/tests/test_ops.py` and `einops/parsing.py` against `einops/tests/test_parsing.py`; jeepney: `jeepney/low_level.py` and `jeepney/bus_messages.py`;
networkx: `networkx/algorithms/shortest_paths/generic.py` and `networkx/algorithms/dag.py`; referencing: `referencing/_core.py` and
`referencing/jsonschema.py`), and three tasks per module (two with one injected fault, one with two; the referencing `jsonschema.py` module has three with one fault, its mutable sites not allowing two): six tasks per package. The bus_messages test file
of jeepney has five tests and the parsing test file of einops four, so the builder's minimum is lowered to four. Same checks as
round 25: every unmodified module passes its test file under the runner (`run_tests_pkg30.py`), every task fails under it, a task's
module differs from the original in exactly its faults, the folder's copy of the package is the one imported. The einops test files need
`EINOPS_TEST_BACKENDS=numpy` to be collected; the runner and the builder's trials set it.

    python bench/optimizer_lab/fixtures/make_pkgs30.py            # builds fixtures/pkgs30/ and checks every task
    python bench/optimizer_lab/fixtures/make_pkgs30.py --check    # only re-checks the committed fixture against the installed packages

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

OUT = HERE / "pkgs30"
RUNNER = HERE / "run_tests_pkg30.py"
SEED_BASE = 30000100
PLAN = {
    "einops": [("einops/einops.py", "einops/tests/test_ops.py"), ("einops/parsing.py", "einops/tests/test_parsing.py")],
    "jeepney": [("jeepney/low_level.py", "jeepney/tests/test_low_level.py"), ("jeepney/bus_messages.py", "jeepney/tests/test_bus_messages.py")],
    "networkx": [("networkx/algorithms/shortest_paths/generic.py", "networkx/algorithms/shortest_paths/tests/test_generic.py"),
                 ("networkx/algorithms/dag.py", "networkx/algorithms/tests/test_dag.py")],
    "referencing": [("referencing/_core.py", "referencing/tests/test_core.py"), ("referencing/jsonschema.py", "referencing/tests/test_jsonschema.py")],
}
MODULE_KINDS = {"referencing/jsonschema.py": ("fix1", "fix1", "fix1")}     # its 16 mutable sites do not allow a task with two faults
MIN_TESTS = 4
TEST_ENV = {"EINOPS_TEST_BACKENDS": "numpy"}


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
