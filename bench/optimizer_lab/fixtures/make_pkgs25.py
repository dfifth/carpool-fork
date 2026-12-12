"""Build the round-25 fixture (`fixtures/pkgs25/`): 18 bug-fix tasks in three whole real packages that no earlier round used.

Plan addendum Z. Packages (installed in the container, taken whole into each run's folder at setup time, never copied into the repository):
joblib (`hashing.py`, `func_inspect.py`), jsonschema (`validators.py`, `cli.py`), mpmath (`matrices/linalg.py`, `functions/functions.py`).
Per module three tasks: two with one injected fault, one with two faults in two functions (seeded text mutants of the engine of
`make_mixed19`: comparison, arithmetic, boolean or integer-constant changes), each fault killed alone by at least one test of the module's
own upstream test file, which stays unchanged. The fixture keeps only what differs from the installed package: the mutated module of each
task (`<task>/<path of the module in the package>`), `tasks.json` (the issue line of each task), and `manifest.json` (package versions, a hash
of each package tree, the faults, the test file and its counts). `materialize` rebuilds a task's folder: the whole package from the
installed copy (its tree hash must equal the manifest's), the mutated module over it, and `TESTFILE`.

    python bench/optimizer_lab/fixtures/make_pkgs25.py            # builds fixtures/pkgs25/ and checks every task
    python bench/optimizer_lab/fixtures/make_pkgs25.py --check    # only re-checks the committed fixture against the installed packages

Offline checks, no model call: every unmodified module passes its test file under the runner (`run_tests_pkg.py`); every task fails
under the runner; a task's module differs from the original in exactly its faults; the folder's copy of the package is the one imported.
Public code under the packages' own licences; no prompt, reply or path is written.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import importlib.metadata as md
import importlib.util
import json
import queue
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("make_mixed19", HERE / "make_mixed19.py")
mk = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("make_mixed19", mk)
_spec.loader.exec_module(mk)

OUT = HERE / "pkgs25"
RUNNER = HERE / "run_tests_pkg.py"
SEED_BASE = 25000100
PLAN = {
    "joblib": [("joblib/hashing.py", "joblib/test/test_hashing.py"), ("joblib/func_inspect.py", "joblib/test/test_func_inspect.py")],
    "jsonschema": [("jsonschema/validators.py", "jsonschema/tests/test_validators.py"), ("jsonschema/cli.py", "jsonschema/tests/test_cli.py")],
    "mpmath": [("mpmath/matrices/linalg.py", "mpmath/tests/test_linalg.py"), ("mpmath/functions/functions.py", "mpmath/tests/test_functions.py")],
}
KINDS = ("fix1", "fix1", "fix2")
NUM_FAULTS = {"fix1": 1, "fix2": 2}
SUFFIXES = "abc"
TRIAL_TIMEOUT = 90
MAX_KILL_SHARE = 0.5          # a fault may not fail more than half of the file's tests
MODULE_KINDS: dict = {}       # module path -> its own tuple of kinds (round 30; round 25 leaves it empty)
MIN_TESTS = 8                 # a module's test file must have at least this many tests (round 30 lowers it for a small package)


def pkg_root(pkg: str) -> Path:
    return Path(importlib.util.find_spec(pkg).submodule_search_locations[0])


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(str(p.relative_to(root)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def copy_pkg(pkg: str, dest: Path) -> Path:
    shutil.copytree(pkg_root(pkg), dest / pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return dest / pkg


def module_name(path: str) -> str:
    return path[:-3].replace("/", ".")


def task_names() -> dict[str, tuple[str, str, str, str]]:
    """task id -> (package, module path, test file, kind); ids `<pkg>_<module>_<a|b|c>`."""
    out = {}
    for pkg, pairs in PLAN.items():
        for module, testfile in pairs:
            short = Path(module).stem
            for i, kind in enumerate(MODULE_KINDS.get(module, KINDS)):
                out[f"{pkg}_{short}_{SUFFIXES[i]}"] = (pkg, module, testfile, kind)
    return out


def _counts(done: subprocess.CompletedProcess) -> tuple[int, int] | None:
    last = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""
    if "error" in last or "no tests ran" in last:
        return None
    failed = re.search(r"(\d+) failed", last)
    passed = re.search(r"(\d+) passed", last)
    if not (failed or passed):
        return None
    return (int(failed.group(1)) if failed else 0, int(passed.group(1)) if passed else 0)


def run_tests(tree: Path, testfile: str) -> tuple[int, int] | None:
    """(failed, passed) of the whole test file in `tree` (no fail-fast), None on timeout or collection error."""
    cmd = [sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider", "-p", "no:warnings", testfile]
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "PATH": "/usr/bin:/bin:/usr/local/bin"}
    try:
        return _counts(subprocess.run(cmd, cwd=tree, env=env, capture_output=True, text=True, timeout=TRIAL_TIMEOUT))
    except subprocess.TimeoutExpired:
        return None


def pick_faults(pkg: str, module: str, testfile: str, src: bytes, n: int, seed: int, avoid_funcs: set, avoid_starts: set,
                n_tests: int, workers: int = 4) -> list[dict]:
    rng = random.Random(seed)
    cands = [c for c in mk.candidates(src) if c["start"] not in avoid_starts]
    rng.shuffle(cands)
    sample = [c for c in cands if c["func"] not in avoid_funcs] + [c for c in cands if c["func"] in avoid_funcs]
    chosen: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        trees: queue.Queue = queue.Queue()
        for i in range(workers):
            d = Path(tmp) / f"t{i}"
            d.mkdir()
            copy_pkg(pkg, d)
            trees.put(d)

        def trial(c):
            d = trees.get()
            try:
                target = d / module
                target.write_bytes(mk.apply(src, [c]))
                try:
                    import ast
                    ast.parse(target.read_bytes())
                except SyntaxError:
                    return None
                return run_tests(d, testfile)
            finally:
                (d / module).write_bytes(src)
                trees.put(d)

        pos = 0
        with cf.ThreadPoolExecutor(workers) as ex:
            while pos < len(sample) and len(chosen) < n:
                chunk = sample[pos:pos + mk.CAND_SAMPLE]
                pos += mk.CAND_SAMPLE
                for c, res in zip(chunk, ex.map(trial, chunk)):
                    if res is None or not 1 <= res[0] <= MAX_KILL_SHARE * n_tests:
                        continue
                    if any(c["func"] == x["func"] for x in chosen):
                        continue
                    chosen.append(c | {"killed": res[0]})
                    if len(chosen) == n:
                        break
    if len(chosen) < n:
        raise RuntimeError(f"only {len(chosen)} of {n} faults found in {module}")
    return chosen


def materialize(fixture: Path, task: str, dest: Path) -> Path:
    """The folder of one run: the whole installed package, the task's mutated module over it, and TESTFILE. dest must not exist."""
    man = json.loads((fixture / "manifest.json").read_text())
    spec = man["tasks"][task]
    pkg = spec["package"]
    if tree_hash(pkg_root(pkg)) != man["packages"][pkg]["tree_hash"]:
        raise RuntimeError(f"the installed {pkg} differs from the one the fixture was built on")
    dest.mkdir(parents=True)
    copy_pkg(pkg, dest)
    shutil.copy(fixture / task / spec["module"], dest / spec["module"])
    (dest / "TESTFILE").write_text(spec["testfile"] + "\n")
    return dest


def build(out: Path) -> dict:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy(RUNNER, out / "run_tests.py")
    names = task_names()
    tasks, manifest = {}, {}
    packages = {pkg: {"version": md.version(pkg), "tree_hash": tree_hash(pkg_root(pkg))} for pkg in PLAN}
    seed = SEED_BASE
    for pkg, pairs in PLAN.items():
        for module, testfile in pairs:
            src = (pkg_root(pkg).parent / module).read_bytes()
            with tempfile.TemporaryDirectory() as tmp:
                copy_pkg(pkg, Path(tmp))
                base = run_tests(Path(tmp), testfile)
            assert base and base[0] == 0 and base[1] >= MIN_TESTS, (module, base)
            used: set = set()
            used_starts: set = set()
            for suffix, kind in zip(SUFFIXES, MODULE_KINDS.get(module, KINDS)):
                name = f"{pkg}_{Path(module).stem}_{suffix}"
                seed += 1
                faults = pick_faults(pkg, module, testfile, src, NUM_FAULTS[kind], seed, used, used_starts, base[1])
                mutated = mk.apply(src, faults)
                with tempfile.TemporaryDirectory() as tmp:
                    d = copy_pkg(pkg, Path(tmp)).parent
                    (d / module).write_bytes(mutated)
                    res = run_tests(d, testfile)
                assert res and res[0] >= 1, (name, res)
                used |= {f["func"] for f in faults}
                used_starts |= {f["start"] for f in faults}
                lines = src.count(b"\n") + 1
                tasks[name] = {"issue": f"The {module_name(module)} module of the {pkg} package ({lines} lines) returns wrong results for "
                                        f"some inputs, and its tests fail.", "package": pkg, "module": module, "testfile": testfile,
                               "kind": "fix", "variant": kind}
                manifest[name] = {"package": pkg, "module": module, "testfile": testfile, "variant": kind, "lines": lines,
                                  "tests": base[1], "failing_at_start": res[0], "module_sha256": hashlib.sha256(src).hexdigest(),
                                  "changes": [{"function": f["func"], "kind": f["label"], "tests_killed_alone": f["killed"]} for f in faults]}
                (out / name / Path(module).parent).mkdir(parents=True)
                (out / name / module).write_bytes(mutated)
    (out / "tasks.json").write_text(json.dumps(tasks, indent=1) + "\n")
    (out / "manifest.json").write_text(json.dumps({"python": sys.version.split()[0], "seed_base": SEED_BASE, "packages": packages,
                                                    "tasks": manifest}, indent=1) + "\n")
    assert set(tasks) == set(names)
    return manifest


def check(out: Path) -> dict:
    """Offline validity of the committed fixture against the installed packages."""
    man = json.loads((out / "manifest.json").read_text())
    res = {}
    for pkg, info in man["packages"].items():
        assert tree_hash(pkg_root(pkg)) == info["tree_hash"], pkg
        assert md.version(pkg) == info["version"], pkg
    originals: dict[str, tuple] = {}
    for name, spec in sorted(man["tasks"].items()):
        key = spec["module"]
        if key not in originals:
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp) / "p"
                copy_pkg(spec["package"], d)
                (d).mkdir(exist_ok=True)
                (d / "TESTFILE").write_text(spec["testfile"] + "\n")
                done = subprocess.run([sys.executable, str(out / "run_tests.py"), str(d)], capture_output=True, text=True)
                assert done.returncode == 0, (key, done.stdout[-300:])
            originals[key] = (spec["module_sha256"],)
        with tempfile.TemporaryDirectory() as tmp:
            d = materialize(out, name, Path(tmp) / "p")
            original = (pkg_root(spec["package"]).parent / spec["module"]).read_bytes()
            assert hashlib.sha256(original).hexdigest() == spec["module_sha256"], name
            mutated = (d / spec["module"]).read_bytes()
            assert mutated != original, name
            n_changes = sum(1 for a, b in zip(original.split(b"\n"), mutated.split(b"\n")) if a != b)
            assert 1 <= n_changes <= len(spec["changes"]) * 2, (name, n_changes)
            assert len(original.split(b"\n")) == len(mutated.split(b"\n")), name
            where = subprocess.run([sys.executable, "-c", f"import {spec['package']} as m; print(m.__file__)"], cwd=d, capture_output=True,
                                   text=True, env={"PATH": "/usr/bin:/bin:/usr/local/bin", "PYTHONDONTWRITEBYTECODE": "1"})
            assert where.stdout.strip().startswith(str(d)), (name, where.stdout, where.stderr[-200:])
            done = subprocess.run([sys.executable, str(out / "run_tests.py"), str(d)], capture_output=True, text=True)
            assert done.returncode == 1 and "failed" in done.stdout, (name, done.stdout[-300:])
            res[name] = done.stdout.strip().splitlines()[-1]
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not a.check:
        m = build(OUT)
        print(len(m), "tasks built")
    res = check(OUT)
    print(len(res), "tasks checked")
    for k, v in res.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
