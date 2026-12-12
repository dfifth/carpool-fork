"""Workspace for round 20 (plan addendum U): the development probe, fresh one-task runs and four six-task sessions of `spread20`.

    python -m bench.optimizer_lab.live_r20 probe    --root WORKSPACE --fixture PROBE_FIXTURE --rep p1      # the six unscored probe tasks
    python -m bench.optimizer_lab.live_r20 fresh    --root WORKSPACE --rep u1 [--rep u2]                    # one folder per task and label
    python -m bench.optimizer_lab.live_r20 sessions --root WORKSPACE [--suffix r]                            # the registered partition, d1..d4
    python -m bench.optimizer_lab.live_r20 check    --root WORKSPACE --label u1 --task ipaddress_a [--fixture DIR]

Prompts, folder naming (a hash of task and label) and the acceptance check are those of `live_pilot` (the prompt of rounds 3 to 19); the
project's test command is the fixture's fail-fast `run_tests.py`. `prompts.json` and `sessions.json` stay in the local workspace. A label is
never reused: the folder names and prompts hash task and label, so a repeat finds the whole first call in the cache.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from bench.optimizer_lab import baseline_estimate_r20 as r20
from bench.optimizer_lab import live_pilot as lp
from bench.optimizer_lab.live_r19 import reads_original  # noqa: F401  (the same floor count; re-exported)

FIXTURE = r20.FIXTURE


def sessions(fixture: Path = FIXTURE, suffix: str = "") -> dict[str, list[str]]:
    return {f"{label}{suffix}": order for label, order in r20.partition_d(r20.fixture_info(fixture)).items()}


def fresh(root: Path, reps: list[str], fixture: Path = FIXTURE) -> dict:
    """One fresh copy of every task per label, and the prompt of each (lp.setup writes prompts.json)."""
    return lp.setup(root, tuple(reps), fixture)


def setup_sessions(root: Path, fixture: Path = FIXTURE, suffix: str = "") -> dict:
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
    p = sub.add_parser("probe")
    p.add_argument("--root", required=True)
    p.add_argument("--fixture", required=True)
    p.add_argument("--rep", default="p1")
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
    c.add_argument("--fixture", default=str(FIXTURE))
    a = ap.parse_args()
    if a.cmd == "probe":
        runs = lp.setup(Path(a.root), (a.rep,), Path(a.fixture))
        print(len(runs), "probe runs prepared")
    elif a.cmd == "fresh":
        runs = fresh(Path(a.root), a.rep)
        print(len(runs), "fresh runs prepared")
    elif a.cmd == "sessions":
        plan = setup_sessions(Path(a.root), suffix=a.suffix)
        print({k: len(v["order"]) for k, v in plan.items()})
    else:
        ok, line = lp.check(Path(a.root), a.task, a.label, Path(a.fixture))
        print("accepted" if ok else "failing", "-", line)


if __name__ == "__main__":
    main()
