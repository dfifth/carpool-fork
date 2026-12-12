"""Workspace for round 15 (plan addendum P): batch B, four sessions of six confirm3 tasks in the registered new partition.

    python -m bench.optimizer_lab.live_r15 setup --root WORKSPACE [--suffix r]   # copies the tasks, writes WORKSPACE/sessions.json
    python -m bench.optimizer_lab.live_r15 check --root WORKSPACE --label b1 --task digit_sum_r3

Same prompts, folder naming (a hash of task and label) and acceptance check as round 13 (`live_r13`); only the partition
(seed 20261235) and the labels (b1..b4) differ. `sessions.json` stays in the local workspace.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from bench.optimizer_lab import baseline_estimate_r15 as r15
from bench.optimizer_lab import live_pilot as lp

FIXTURE = Path(__file__).parent / "fixtures" / "confirm3"


def sessions(fixture: Path = FIXTURE, suffix: str = "") -> dict[str, list[str]]:
    """Label -> order. `suffix` renames a re-run (b1 -> b1r): the label is part of the folder name and the prompt, so a
    re-run under the same label would find the whole first call in the cache of the run it replaces."""
    return {f"{label}{suffix}": order for label, order in r15.partition_b(sorted(lp.tasks(fixture))).items()}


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
