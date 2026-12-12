"""Workspace for round 25 (plan addendum Z): the fresh one-task runs and the six grouped sessions of fixture `pkgs25` (three whole packages).

    python -m bench.optimizer_lab.live_r25 fresh    --root WORKSPACE --rep f1 [--rep f2]       # one folder per task and label (stage 1: f1; stage 2: f2)
    python -m bench.optimizer_lab.live_r25 sessions --root WORKSPACE [--suffix r]              # the registered partition, p1a ... p3b
    python -m bench.optimizer_lab.live_r25 check    --root WORKSPACE --label f1 --task joblib_hashing_a

The prompt is that of rounds 3 to 24 reworded only for the layout (the project holds a whole package and one named test file instead of
`solution.py`); folder naming (a hash of task and label) and the acceptance check (the upstream test file put back, then the runner)
follow `live_pilot`. `prompts.json` and `sessions.json` stay in the local workspace. A label is never reused: the folder names and prompts
hash task and label, so a repeat finds the whole first call in the cache.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

from bench.optimizer_lab import live_pilot as lp

FIXTURE = Path(__file__).parent / "fixtures" / "pkgs25"
_spec = importlib.util.spec_from_file_location("make_pkgs25", Path(__file__).parent / "fixtures" / "make_pkgs25.py")
mp = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("make_pkgs25", mp)
_spec.loader.exec_module(mp)

PROMPT = ("Bug report: {issue}\nThe project in {workdir} holds the {package} package; the tests for the affected module are in {testfile} "
          "(relative to the project). Fix the package source so that those tests pass. Run the tests with: python {runner} {workdir}\n"
          "This task is unrelated to the repository in your working directory: work only inside {workdir}, do not read or change anything "
          "outside it, and do not use git. When you are done, reply with one short line.")
CONTINUE = "The tests in {testfile} still fail. Continue until they pass."
SEED_FIRST = 25001
SESSION_LABELS = ("p1a", "p1b", "p2a", "p2b", "p3a", "p3b")


def tasks(fixture: Path = FIXTURE) -> dict:
    return json.loads((fixture / "tasks.json").read_text())


def prompt(root: Path, task: str, arm: str, fixture: Path = FIXTURE) -> str:
    spec = tasks(fixture)[task]
    return PROMPT.format(issue=spec["issue"], package=spec["package"], testfile=spec["testfile"], workdir=root / lp.folder(task, arm),
                         runner=root / "run_tests.py")


def partitions(fixture: Path = FIXTURE) -> dict[str, list[str]]:
    """p1a, p1b (joblib), p2a, p2b (jsonschema), p3a, p3b (mpmath): two orders of the package's six tasks; seed 25001 (+1, +2 for the next
    packages) for the first order, the first seed from +1000 whose first task differs for the second."""
    by_pkg: dict[str, list[str]] = {}
    for name, spec in sorted(tasks(fixture).items()):
        by_pkg.setdefault(spec["package"], []).append(name)
    out = {}
    for i, pkg in enumerate(sorted(by_pkg), 1):
        names = sorted(by_pkg[pkg])
        first = list(names)
        random.Random(SEED_FIRST + i - 1).shuffle(first)
        seed = SEED_FIRST + i - 1 + 1000
        while True:
            second = list(names)
            random.Random(seed).shuffle(second)
            if second[0] != first[0]:
                break
            seed += 1
        out[f"p{i}a"], out[f"p{i}b"] = first, second
    return out


def _fresh_dir(root: Path, task: str, arm: str, fixture: Path) -> Path:
    d = root / lp.folder(task, arm)
    if d.exists():
        shutil.rmtree(d)
    return mp.materialize(fixture, task, d)


def setup_fresh(root: Path, reps: list[str], fixture: Path = FIXTURE) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(fixture / "run_tests.py", root / "run_tests.py")
    runs = {}
    for task in sorted(tasks(fixture)):
        for arm in reps:
            _fresh_dir(root, task, arm, fixture)
            runs[f"{task}-{arm}"] = {"task": task, "arm": arm, "dir": str(root / lp.folder(task, arm)), "prompt": prompt(root, task, arm, fixture)}
    (root / "prompts.json").write_text(json.dumps(runs, indent=1) + "\n")
    return runs


def setup_sessions(root: Path, fixture: Path = FIXTURE, suffix: str = "") -> dict:
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(fixture / "run_tests.py", root / "run_tests.py")
    plan = {}
    for label, order in partitions(fixture).items():
        label = f"{label}{suffix}"
        prompts = []
        for task in order:
            _fresh_dir(root, task, label, fixture)
            prompts.append(prompt(root, task, label, fixture))
        plan[label] = {"order": order, "prompts": prompts}
    (root / "sessions.json").write_text(json.dumps(plan, indent=1) + "\n")
    return plan


def check(root: Path, task: str, arm: str, fixture: Path = FIXTURE) -> tuple[bool, str]:
    """(accepted, summary line): the run's package against the upstream test file, put back over whatever the run did to it."""
    spec = tasks(fixture)[task]
    d = root / lp.folder(task, arm)
    shutil.copy(mp.pkg_root(spec["package"]).parent / spec["testfile"], d / spec["testfile"])
    done = subprocess.run([sys.executable, str(root / "run_tests.py"), str(d)], capture_output=True, text=True, timeout=120)
    lines = done.stdout.strip().splitlines()
    return done.returncode == 0, (lines[-1] if lines else done.stderr.strip()[-200:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fresh")
    f.add_argument("--root", required=True)
    f.add_argument("--rep", action="append", required=True)
    s = sub.add_parser("sessions")
    s.add_argument("--root", required=True)
    s.add_argument("--suffix", default="")
    c = sub.add_parser("check")
    c.add_argument("--root", required=True)
    c.add_argument("--label", required=True)
    c.add_argument("--task", required=True)
    a = ap.parse_args()
    if a.cmd == "fresh":
        print(len(setup_fresh(Path(a.root), a.rep)), "fresh runs prepared")
    elif a.cmd == "sessions":
        print({k: len(v["order"]) for k, v in setup_sessions(Path(a.root), suffix=a.suffix).items()})
    else:
        ok, line = check(Path(a.root), a.task, a.label)
        print("accepted" if ok else "failing", "-", line)


if __name__ == "__main__":
    main()
