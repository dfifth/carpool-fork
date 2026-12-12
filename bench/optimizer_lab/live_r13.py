"""Workspace for round 13 (plan addendum N): four sessions of six confirm3 tasks, in the registered order.

    python -m bench.optimizer_lab.live_r13 setup --root WORKSPACE      # copies the tasks, writes WORKSPACE/sessions.json
    python -m bench.optimizer_lab.live_r13 check --root WORKSPACE --label s1 --task digit_sum_r3

`sessions.json` (local, in the workspace) holds, per session label, the order of the six tasks and the prompt of each: the
prompt of `live_pilot.py` unchanged, with the task's own folder (named from a hash of task and label, so no arm text).
`check` re-runs the task's tests on a fresh copy of the test file (acceptance), as the earlier live rounds did.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import live_pilot as lp

FIXTURE = Path(__file__).parent / "fixtures" / "confirm3"


def sessions(fixture: Path = FIXTURE) -> dict[str, list[str]]:
    parts = r13.partition(sorted(lp.tasks(fixture)))
    return {f"s{i + 1}": p for i, p in enumerate(parts)}


def setup(root: Path, fixture: Path = FIXTURE) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(fixture / "run_tests.py", root / "run_tests.py")
    plan = {}
    for label, order in sessions(fixture).items():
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
    c = sub.add_parser("check")
    c.add_argument("--root", required=True)
    c.add_argument("--label", required=True)
    c.add_argument("--task", required=True)
    a = ap.parse_args()
    if a.cmd == "setup":
        plan = setup(Path(a.root))
        print({k: len(v["order"]) for k, v in plan.items()})
    else:
        ok, line = lp.check(Path(a.root), a.task, a.label, FIXTURE)
        print("accepted" if ok else "failing", "-", line)


if __name__ == "__main__":
    main()
