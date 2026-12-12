"""Workspace for round 24 (plan addendum Y): the six long grouped sessions (twelve confirm3 tasks each) of batch L.

    python -m bench.optimizer_lab.live_r24 setup --root WORKSPACE [--suffix r]     # l1a, l1b, l2a, l2b, l3a, l3b
    python -m bench.optimizer_lab.live_r24 setup-repair --root WORKSPACE                 # Deviation 1: four one-task runs of to_binary_r3
    python -m bench.optimizer_lab.live_r24 check --root WORKSPACE --label l1a --task lcm_r3

Prompts, folder naming (a hash of task and label) and the acceptance check are those of `live_pilot` (the prompt of rounds 3 to 23). `sessions.json`
stays in the local workspace. A label is never reused: the folder names and prompts hash task and label, so a repeat finds the whole first call
in the cache (a re-run takes the suffix `r`).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from bench.optimizer_lab import baseline_estimate_r24 as r24
from bench.optimizer_lab import live_pilot as lp


def sessions(suffix: str = "") -> dict[str, list[str]]:
    return {f"{label}{suffix}": order for label, order in r24.partitions().items()}


def setup(root: Path, suffix: str = "") -> dict:
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(r24.CONFIRM3 / "run_tests.py", root / "run_tests.py")
    plan = {}
    for label, order in sessions(suffix).items():
        prompts = []
        for task in order:
            d = root / lp.folder(task, label)
            if d.exists():
                shutil.rmtree(d)
            shutil.copytree(r24.CONFIRM3 / task, d)
            prompts.append(lp.prompt(root, task, label, r24.CONFIRM3))
        plan[label] = {"order": order, "prompts": prompts}
    (root / "sessions.json").write_text(json.dumps(plan, indent=1) + "\n")
    return plan


def setup_repair(root: Path) -> dict:
    """Deviation 1: four one-task runs (arms rfix0 to rfix3) of the task whose batch A reference started on a cold cache; `live_pilot`'s setup."""
    return lp.setup(root, r24.REPAIR_ARMS, r24.CONFIRM3, only=[r24.REPAIR_TASK])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--root", required=True)
    s.add_argument("--suffix", default="")
    r = sub.add_parser("setup-repair")
    r.add_argument("--root", required=True)
    c = sub.add_parser("check")
    c.add_argument("--root", required=True)
    c.add_argument("--label", required=True)
    c.add_argument("--task", required=True)
    a = ap.parse_args()
    if a.cmd == "setup":
        plan = setup(Path(a.root), a.suffix)
        print({k: len(v["order"]) for k, v in plan.items()})
    elif a.cmd == "setup-repair":
        print(sorted(setup_repair(Path(a.root))))
    else:
        ok, line = lp.check(Path(a.root), a.task, a.label, r24.CONFIRM3)
        print("accepted" if ok else "failing", "-", line)


if __name__ == "__main__":
    main()
