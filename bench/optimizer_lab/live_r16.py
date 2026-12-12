"""Workspace for round 16 (plan addendum Q): batch C, four sessions of six confirm3 tasks in the registered third partition.

    python -m bench.optimizer_lab.live_r16 setup --root WORKSPACE [--suffix r]   # copies the tasks, writes WORKSPACE/sessions.json
    python -m bench.optimizer_lab.live_r16 check --root WORKSPACE --label c1 --task digit_sum_r3

Same prompts, folder naming (a hash of task and label) and acceptance check as round 13 (`live_r13`); only the partition
(`baseline_estimate_r16.partition_c`) and the labels (c1..c4) differ. `sessions.json` stays in the local workspace. A label is
never reused: the folder names and prompts hash task and label, so a repeat finds the whole first call in the cache.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from bench.optimizer_lab import baseline_estimate_r16 as r16
from bench.optimizer_lab import live_pilot as lp

FIXTURE = Path(__file__).parent / "fixtures" / "confirm3"


def sessions(fixture: Path = FIXTURE, suffix: str = "") -> dict[str, list[str]]:
    return {f"{label}{suffix}": order for label, order in r16.partition_c(sorted(lp.tasks(fixture))).items()}


def setup(root: Path, fixture: Path = FIXTURE, suffix: str = "") -> dict:
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(fixture / "run_tests.py", root / "run_tests.py")
    plan = {}
    for label, order in sessions(fixture, suffix).items():
        prompts = []
        for task in order:
            d = root / lp.folder(task, label)
            if d.exists():
                shutil.rmtree(d)
            shutil.copytree(fixture / task, d)
            prompts.append(lp.prompt(root, task, label, fixture))
        plan[label] = {"order": order, "prompts": prompts}
    (root / "sessions.json").write_text(json.dumps(plan, indent=1) + "\n")
    return plan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--root", required=True)
    s.add_argument("--suffix", default="")
    c = sub.add_parser("check")
    c.add_argument("--root", required=True)
    c.add_argument("--label", required=True)
    c.add_argument("--task", required=True)
    a = ap.parse_args()
    if a.cmd == "setup":
        plan = setup(Path(a.root), suffix=a.suffix)
        print({k: len(v["order"]) for k, v in plan.items()})
    else:
        ok, line = lp.check(Path(a.root), a.task, a.label, FIXTURE)
        print("accepted" if ok else "failing", "-", line)


if __name__ == "__main__":
    main()
