"""Workspace for round 23 (plan addendum X): the grouped sessions of batches G1, G2 (confirm3) and H (spread20: three sessions that share modules, one that shares none).

    python -m bench.optimizer_lab.live_r23 setup --root WORKSPACE --batch G1 [--suffix r]     # g1a..g1d (G2: g2a..g2d, H: h1..h4)
    python -m bench.optimizer_lab.live_r23 check --root WORKSPACE --batch G1 --label g1a --task lcm_r3

Prompts, folder naming (a hash of task and label) and the acceptance check are those of `live_pilot` (the prompt of rounds 3 to 22); the
test command of F is the spread20 fixture's fail-fast `run_tests.py`. `sessions.json` stays in the local workspace. A label is never reused:
the folder names and prompts hash task and label, so a repeat finds the whole first call in the cache (a re-run takes the suffix `r`).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from bench.optimizer_lab import baseline_estimate_r23 as r23
from bench.optimizer_lab import live_pilot as lp


def fixture_of(batch: str) -> Path:
    return r23.CONFIRM3 if r23.FIXTURE_OF[batch] == "confirm3" else r23.SPREAD20


def sessions(batch: str, suffix: str = "") -> dict[str, list[str]]:
    return {f"{label}{suffix}": order for label, order in r23.expected_partitions()[batch].items()}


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
    s.add_argument("--batch", required=True, choices=r23.BATCHES)
    s.add_argument("--suffix", default="")
    c = sub.add_parser("check")
    c.add_argument("--root", required=True)
    c.add_argument("--batch", required=True, choices=r23.BATCHES)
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
