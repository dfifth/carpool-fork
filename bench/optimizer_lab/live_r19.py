"""Workspace for round 19 (plan addendum T): fresh one-task runs and four six-task sessions of the `mixed19` fixture.

    python -m bench.optimizer_lab.live_r19 fresh --root WORKSPACE --rep r1 [--rep r2]     # one folder per task and replicate label
    python -m bench.optimizer_lab.live_r19 sessions --root WORKSPACE [--suffix r]          # the registered partition, labels d1..d4
    python -m bench.optimizer_lab.live_r19 check --root WORKSPACE --label d1 --task colorsys_a

Prompts, folder naming (a hash of task and label) and the acceptance check are those of `live_pilot` (the same prompt as rounds 3
to 16; an "implement" task is worded as a task). `prompts.json` and `sessions.json` stay in the local workspace. A label is
never reused: the folder names and prompts hash task and label, so a repeat finds the whole first call in the cache.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from bench.optimizer_lab import baseline_estimate_r19 as r19
from bench.optimizer_lab import live_pilot as lp

FIXTURE = r19.FIXTURE


def reads_original(transcript: Path, module: str) -> bool:
    """True if a tool call of this run reached the installed, unmodified library module: a path of the interpreter's library
    folder ending in `<module>.py`, or `<module>.__file__`. Only tool-call inputs are read, never replies; the caller keeps the
    transcript private and reports counts. A heuristic that misses an import and a copy under another name, so a count is a floor."""
    pat = re.compile(rf"lib/python3[\d.]*/(?:[\w.-]+/)*{re.escape(module)}\.py|\b{re.escape(module)}\.__file__")
    for line in Path(transcript).read_text().splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        content = (entry.get("message") or {}).get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_use" and pat.search(json.dumps(block.get("input", {}))):
                return True
    return False


def sessions(fixture: Path = FIXTURE, suffix: str = "") -> dict[str, list[str]]:
    return {f"{label}{suffix}": order for label, order in r19.partition_d(r19.fixture_info(fixture)).items()}


def fresh(root: Path, reps: list[str], fixture: Path = FIXTURE) -> dict:
    """One fresh copy of every task per replicate label, and the prompt of each (lp.setup writes prompts.json)."""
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
        runs = fresh(Path(a.root), a.rep)
        print(len(runs), "fresh runs prepared")
    elif a.cmd == "sessions":
        plan = setup_sessions(Path(a.root), suffix=a.suffix)
        print({k: len(v["order"]) for k, v in plan.items()})
    else:
        ok, line = lp.check(Path(a.root), a.task, a.label, FIXTURE)
        print("accepted" if ok else "failing", "-", line)


if __name__ == "__main__":
    main()
