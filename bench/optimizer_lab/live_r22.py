"""Workspace for round 22 (plan addendum W): the grouped sessions of batches E1, E2 (confirm3) and F (spread20, two modules per session).

    python -m bench.optimizer_lab.live_r22 setup --root WORKSPACE --batch E1 [--suffix r]     # e1a..e1d (E2: e2a..e2d, F: f1..f4)
    python -m bench.optimizer_lab.live_r22 check --root WORKSPACE --batch E1 --label e1a --task lcm_r3

Prompts, folder naming (a hash of task and label) and the acceptance check are those of `live_pilot` (the prompt of rounds 3 to 21); the
test command of F is the spread20 fixture's fail-fast `run_tests.py`. `sessions.json` stays in the local workspace. A label is never reused:
the folder names and prompts hash task and label, so a repeat finds the whole first call in the cache (a re-run takes the suffix `r`).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import live_pilot as lp


def fixture_of(batch: str) -> Path:
    return r22.CONFIRM3 if r22.FIXTURE_OF[batch] == "confirm3" else r22.SPREAD20


def sessions(batch: str, suffix: str = "") -> dict[str, list[str]]:
    return {f"{label}{suffix}": order for label, order in r22.expected_partitions()[batch].items()}


def setup(root: Path, batch: str, suffix: str = "") -> dict:
    fixture = fixture_of(batch)
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(fixture / "run_tests.py", root / "run_tests.py")
    plan = {}
    for label, order in sessions(batch, suffix).items():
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
    s.add_argument("--batch", required=True, choices=r22.BATCHES)
    s.add_argument("--suffix", default="")
    c = sub.add_parser("check")
    c.add_argument("--root", required=True)
    c.add_argument("--batch", required=True, choices=r22.BATCHES)
    c.add_argument("--label", required=True)
    c.add_argument("--task", required=True)
    a = ap.parse_args()
    if a.cmd == "setup":
        plan = setup(Path(a.root), a.batch, a.suffix)
        print({k: len(v["order"]) for k, v in plan.items()})
    else:
        ok, line = lp.check(Path(a.root), a.task, a.label, fixture_of(a.batch))
        print("accepted" if ok else "failing", "-", line)


if __name__ == "__main__":
    main()
