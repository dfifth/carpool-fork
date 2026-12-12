"""Workspace and runner for round 33, the corrected re-run of round 32 (fixture `pkgs32`: four whole packages, twelve tasks each).

    python -m bench.optimizer_lab.live_r33 prepare --root WORKSPACE        # 48 solo folders (label f1) and the 8 sessions' folders and prompts
    python -m bench.optimizer_lab.live_r33 check   --root WORKSPACE --label f1 --task zict_lru_a

Registered in the diary on 2026-12-12 (round 33 entry). Round 32's runner (`live_r32`) with three changes. (1) The workspace root is made absolute
(`absolute`) wherever it is used: the prompts name each folder by it, and the agent works from another directory (round 32 was prepared with a
relative root, so its prompts named folders that did not exist from there). (2) One solo run per task (label f1). (3) Every invocation's
--max-budget-usd and the cap guard are USD 0.5 (`capped`, `Ledger`); round 30's invocation passes 1.5. The children never hold the API key (see
`live_r30`). Stored: counts only (the ledger; the run map of labels to transcript paths stays local and is never committed).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import shutil
import subprocess
from pathlib import Path

from bench.optimizer_lab import live_r25 as l25
from bench.optimizer_lab import live_r30 as l30

FIXTURE = Path(__file__).parent / "fixtures" / "pkgs32"
MODEL = l30.MODEL
SEED_FIRST = 32001
CAP_USD = l30.CAP_USD                  # 20, the whole loop's cash cap
LOOP_SPENT_BEFORE = 15.6564            # the loop's cash before round 33 (after the invalid round 32)
STAGE1_MAX_USD = 2.5                   # stages 0 and 1 of this round; above it, stage 2 does not start
SOLO_REPS = ("f1",)
CALL_BUDGET_USD = 0.5                  # --max-budget-usd of every invocation and the cap guard
SOLO_FIRST = "zict_lru_a"              # stage 0
RERUN_SUFFIX = "r"
PARALLEL = l30.PARALLEL
StopRun = l30.StopRun


class Ledger(l30.Ledger):
    """Round 30's ledger; every invocation reserves CALL_BUDGET_USD, whatever budget it is handed (round 30's invocation hands 1.5)."""

    def reserve(self, budget: float = CALL_BUDGET_USD) -> None:
        super().reserve(CALL_BUDGET_USD)


def capped(run):
    """`run` with the --max-budget-usd of every command set to CALL_BUDGET_USD."""
    def inner(cmd, **kw):
        if "--max-budget-usd" in cmd:
            i = cmd.index("--max-budget-usd")
            cmd = cmd[:i + 1] + [str(CALL_BUDGET_USD)] + cmd[i + 2:]
        return run(cmd, **kw)
    return inner


def absolute(root: Path) -> Path:
    """The workspace root as an absolute path (the prompts name folders by it; the agent's working directory is elsewhere)."""
    return Path(root).resolve()


def tasks(fixture: Path = FIXTURE) -> dict:
    return l25.tasks(fixture)


def package_of(task: str, fixture: Path = FIXTURE) -> str:
    return tasks(fixture)[task]["package"]


def partitions(fixture: Path = FIXTURE) -> dict[str, list[str]]:
    """q1a, q1b ... q4a, q4b: per package (sorted), its tasks (sorted) shuffled with seed SEED_FIRST + index - 1; the first half is session a, the second b."""
    by_pkg: dict[str, list[str]] = {}
    for name, spec in sorted(tasks(fixture).items()):
        by_pkg.setdefault(spec["package"], []).append(name)
    out = {}
    for i, pkg in enumerate(sorted(by_pkg), 1):
        order = sorted(by_pkg[pkg])
        random.Random(SEED_FIRST + i - 1).shuffle(order)
        half = len(order) // 2
        out[f"q{i}a"], out[f"q{i}b"] = order[:half], order[half:]
    return out


def setup_solo(root: Path, fixture: Path = FIXTURE) -> dict:
    root = absolute(root)
    return l25.setup_fresh(root, list(SOLO_REPS), fixture)


def setup_sessions(root: Path, fixture: Path = FIXTURE) -> dict:
    root = absolute(root)
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(fixture / "run_tests.py", root / "run_tests.py")
    plan = {}
    for label, order in partitions(fixture).items():
        plan[label] = {"order": order, "prompts": [l25.prompt(root, t, label, fixture) for t in order]}
        for t in order:
            l25._fresh_dir(root, t, label, fixture)
    (root / "sessions.json").write_text(json.dumps(plan, indent=1) + "\n")
    return plan


def setup_rerun_session(root: Path, label: str, fixture: Path = FIXTURE) -> str:
    """A fresh plan entry for re-running session `label` under label + 'r' (same order); refuses a second re-run or an unknown label."""
    root = absolute(root)
    parts = partitions(fixture)
    if label not in parts:
        raise ValueError(f"unknown session {label}")
    plan = json.loads((root / "sessions.json").read_text())
    name = label + RERUN_SUFFIX
    if name in plan:
        raise ValueError(f"label {name} is already used")
    for t in parts[label]:
        l25._fresh_dir(root, t, name, fixture)
    plan[name] = {"order": parts[label], "prompts": [l25.prompt(root, t, name, fixture) for t in parts[label]]}
    (root / "sessions.json").write_text(json.dumps(plan, indent=1) + "\n")
    return name


def setup_rerun_solo(root: Path, task: str, label: str, fixture: Path = FIXTURE) -> str:
    """A fresh folder and prompt for re-running solo run (task, label) under label + 'r'; refuses a second re-run."""
    if label not in SOLO_REPS or task not in tasks(fixture):
        raise ValueError("unknown solo run")
    root = absolute(root)
    runs = json.loads((root / "prompts.json").read_text())
    name = label + RERUN_SUFFIX
    key = f"{task}-{name}"
    if key in runs:
        raise ValueError(f"{key} is already used")
    l25._fresh_dir(root, task, name, fixture)
    runs[key] = {"task": task, "arm": name, "dir": str(root / l30.lp.folder(task, name)), "prompt": l25.prompt(root, task, name, fixture)}
    (root / "prompts.json").write_text(json.dumps(runs, indent=1) + "\n")
    return name


def check(root: Path, task: str, arm: str, fixture: Path = FIXTURE) -> tuple[bool, str]:
    return l25.check(root, task, arm, fixture)


def execute(stage: str, root: Path, home: Path, cwd: Path, env: dict, ledger: Ledger, claude_bin: str, runmap_path: Path,
            fixture: Path = FIXTURE, parallel: int = PARALLEL, run=subprocess.run, reruns: tuple = ()) -> dict:
    """stage 0: warm-up and the first solo run; 1: the other 47 solo runs; 2: the 8 sessions; rerun-solo: the solo runs named in
    `reruns` as (task, label) pairs; rerun-session: the sessions named in `reruns`. Re-runs must be prepared first. The run map accumulates."""
    if not isinstance(ledger, Ledger):
        raise TypeError("round 33 runs only with its own ledger (guard of CALL_BUDGET_USD)")
    root, run = absolute(root), capped(run)
    runmap = json.loads(runmap_path.read_text()) if runmap_path.exists() else {"fresh": [], "sessions": {}}
    names = sorted(tasks(fixture))
    if stage == "0":
        l30.warm_up(claude_bin, cwd, env, ledger, run)
        jobs = [lambda: ("fresh", l30.run_solo(SOLO_FIRST, root, home, cwd, env, ledger, claude_bin, fixture, label=SOLO_REPS[0], run=run))]
    elif stage == "1":
        jobs = [(lambda t=t, rep=rep: ("fresh", l30.run_solo(t, root, home, cwd, env, ledger, claude_bin, fixture, label=rep, run=run)))
                for rep in SOLO_REPS for t in names if (t, rep) != (SOLO_FIRST, SOLO_REPS[0])]
    elif stage == "2":
        if ledger.spent() - ledger.start > STAGE1_MAX_USD:
            raise StopRun(f"stages 0 and 1 cost more than USD {STAGE1_MAX_USD}: stage 2 does not start")
        jobs = [(lambda lab=lab: ("session", l30.run_session(lab, root, home, cwd, env, ledger, claude_bin, fixture, run=run)))
                for lab in partitions(fixture)]
    elif stage == "rerun-solo":
        jobs = [(lambda t=t, lab=lab: ("fresh", l30.run_solo(t, root, home, cwd, env, ledger, claude_bin, fixture, label=lab + RERUN_SUFFIX, run=run)))
                for t, lab in reruns]
    elif stage == "rerun-session":
        jobs = [(lambda lab=lab: ("session", l30.run_session(lab + RERUN_SUFFIX, root, home, cwd, env, ledger, claude_bin, fixture, run=run)))
                for lab in reruns]
    else:
        raise ValueError(stage)
    if stage.startswith("rerun") and not reruns:
        raise ValueError("no run named for the re-run")
    errors = []
    with cf.ThreadPoolExecutor(parallel) as ex:
        futures = [ex.submit(j) for j in jobs]
        for fut in futures:
            try:
                kind, res = fut.result()
            except StopRun as e:
                errors.append(str(e))
                continue
            except Exception as e:                      # reported by type only (an error text could carry a prompt)
                errors.append(type(e).__name__)
                continue
            if kind == "fresh":
                runmap["fresh"].append(res)
            else:
                runmap["sessions"][res["label"]] = res
            runmap_path.write_text(json.dumps(runmap, indent=1) + "\n")
    return {"runs": len(runmap["fresh"]), "sessions": len(runmap["sessions"]), "stopped": errors, "spent": ledger.spent()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--root", required=True)
    c = sub.add_parser("check")
    c.add_argument("--root", required=True)
    c.add_argument("--label", required=True)
    c.add_argument("--task", required=True)
    a = ap.parse_args()
    if a.cmd == "prepare":
        root = absolute(Path(a.root))
        print(len(setup_solo(root)), "solo runs prepared;", {k: len(v["order"]) for k, v in setup_sessions(root).items()})
    else:
        ok, line = check(Path(a.root), a.task, a.label)
        print("accepted" if ok else "failing", "-", line)


if __name__ == "__main__":
    main()
