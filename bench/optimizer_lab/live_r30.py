"""Workspace and runner for round 30's confirmation of candidate B (fixture `pkgs30`: four whole packages, six tasks each).

    python -m bench.optimizer_lab.live_r30 prepare --root WORKSPACE        # 48 solo folders (labels f1, f2) and the 12 sessions' folders and prompts
    python -m bench.optimizer_lab.live_r30 check   --root WORKSPACE --label f1 --task networkx_generic_a

The prompt and the acceptance check are round 25's (`live_r25`), reworded only for the layout; folder names hash task and label, so a label is
never reused. `prompts.json` and `sessions.json` stay in the local workspace.

The runner (`execute`) calls Claude Code in print mode, one invocation per task-turn: a solo run is one conversation with a fresh session id, a
grouped session is one conversation (turn 1 with a fixed session id, later turns with `--resume` of that id). The children never hold the API
key: the caller passes the child environment (a placeholder key and the address of a local forwarder that adds the key), so this module needs
no secret. What it stores is counts: the ledger (label, turn, cost of each invocation) and the run map (labels to transcript paths, local only,
never committed). Rules registered before the run: at most `MAX_CONTINUES` continue message per task-turn, `--max-budget-usd` per invocation,
no invocation starts if the ledger plus that budget would pass `CAP_USD`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import shutil
import subprocess
import threading
import uuid
from pathlib import Path

from bench.optimizer_lab import live_pilot as lp
from bench.optimizer_lab import live_r25 as l25

FIXTURE = Path(__file__).parent / "fixtures" / "pkgs30"
MODEL = "claude-sonnet-5-5"
SEED_FIRST = 30001
CAP_USD = 20.0                     # the maintainer's cap on real cash for the whole loop
CALL_BUDGET_USD = 1.5              # --max-budget-usd of every invocation
STAGE1_MAX_USD = 6.0               # stage 0 plus stage 1 (the 48 solo runs); above it, stage 2 does not start
SOLO_REPS = ("f1", "f2")
MAX_CONTINUES = 1
PARALLEL = 3
SOLO_FIRST = "networkx_generic_a"  # stage 0
RERUN_SUFFIXES = ("r", "s")        # a re-run of session p1a is labelled p1ar; a second attempt, after the first was aborted, p1as (a label is never reused)
RERUN_SUFFIX = RERUN_SUFFIXES[0]
ALLOWED_TOOLS = "Bash,Read,Edit,Write,Glob,Grep"
DISALLOWED_TOOLS = "Agent,Task,WebFetch,WebSearch,NotebookEdit"
PERMISSION_MODE = "acceptEdits"
INVOCATION_TIMEOUT = 1500
WARMUP_PROMPT = "Reply with the single word ok."


def tasks(fixture: Path = FIXTURE) -> dict:
    return l25.tasks(fixture)


def partitions(fixture: Path = FIXTURE) -> dict[str, list[str]]:
    """p1a, p1b, p1c ... p4a, p4b, p4c: three orders of each package's six tasks (packages in sorted order). The first order is the shuffle with seed
    30001 (+ the package index); each later order is the first shuffle, from seed 31000 (+ index) and from 32000 (+ index) upwards, whose first task
    differs from the first tasks of the orders before it."""
    by_pkg: dict[str, list[str]] = {}
    for name, spec in sorted(tasks(fixture).items()):
        by_pkg.setdefault(spec["package"], []).append(name)
    out = {}
    for i, pkg in enumerate(sorted(by_pkg), 1):
        names = sorted(by_pkg[pkg])
        orders = [list(names)]
        random.Random(SEED_FIRST + i - 1).shuffle(orders[0])
        for k in (1, 2):
            seed = SEED_FIRST + i - 1 + 1000 * k
            while True:
                cand = list(names)
                random.Random(seed).shuffle(cand)
                if cand[0] not in {o[0] for o in orders}:
                    break
                seed += 1
            orders.append(cand)
        for letter, order in zip("abc", orders):
            out[f"p{i}{letter}"] = order
    return out


def session_labels(fixture: Path = FIXTURE) -> tuple[str, ...]:
    return tuple(partitions(fixture))


def prompt(root: Path, task: str, arm: str, fixture: Path = FIXTURE) -> str:
    return l25.prompt(root, task, arm, fixture)


def continue_prompt(task: str, fixture: Path = FIXTURE) -> str:
    return l25.CONTINUE.format(testfile=tasks(fixture)[task]["testfile"])


def setup_solo(root: Path, fixture: Path = FIXTURE) -> dict:
    return l25.setup_fresh(root, list(SOLO_REPS), fixture)


def setup_sessions(root: Path, fixture: Path = FIXTURE) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(fixture / "run_tests.py", root / "run_tests.py")
    plan = {}
    for label, order in partitions(fixture).items():
        prompts = []
        for task in order:
            l25._fresh_dir(root, task, label, fixture)
            prompts.append(prompt(root, task, label, fixture))
        plan[label] = {"order": order, "prompts": prompts}
    (root / "sessions.json").write_text(json.dumps(plan, indent=1) + "\n")
    return plan


def setup_reruns(root: Path, labels: list[str], fixture: Path = FIXTURE, suffix: str = RERUN_SUFFIX) -> dict:
    """Plan entries for re-running the named sessions under new labels (same task order, fresh workspace folders). The plan of the first batch stays."""
    if suffix not in RERUN_SUFFIXES:
        raise ValueError(f"unknown re-run suffix {suffix}")
    parts = partitions(fixture)
    plan = json.loads((root / "sessions.json").read_text())
    new = {}
    for label in labels:
        if label not in parts:
            raise ValueError(f"unknown session {label}")
        name = label + suffix
        if name in plan:
            raise ValueError(f"label {name} is already used")
        prompts = []
        for task in parts[label]:
            l25._fresh_dir(root, task, name, fixture)
            prompts.append(prompt(root, task, name, fixture))
        new[name] = {"order": parts[label], "prompts": prompts}
    plan.update(new)
    (root / "sessions.json").write_text(json.dumps(plan, indent=1) + "\n")
    return new


def check(root: Path, task: str, arm: str, fixture: Path = FIXTURE) -> tuple[bool, str]:
    return l25.check(root, task, arm, fixture)


# --- the ledger ------------------------------------------------------------------------------------------------
class StopRun(Exception):
    """The cap would be passed, or a stage rule stops the run."""


class Ledger:
    """Cost of every invocation (label, turn, cost); the file holds no content. Thread safe."""

    def __init__(self, path: Path, cap: float = CAP_USD, start: float = 0.0):
        self.path, self.cap, self.start = Path(path), cap, start
        self.lock = threading.Lock()
        self.last: dict[str, float] = {}       # in memory only: the CLI's running cost per conversation (the key is never written)

    def spent(self) -> float:
        total = self.start
        if self.path.exists():
            total += sum(json.loads(line)["cost"] for line in self.path.read_text().splitlines() if line.strip())
        return total

    def reserve(self, budget: float = CALL_BUDGET_USD) -> None:
        with self.lock:
            if self.spent() + budget > self.cap:
                raise StopRun(f"ledger {self.spent():.4f} + budget {budget} would pass the cap {self.cap}")

    def add(self, label: str, turn: int, cost: float, reported: float | None = None) -> None:
        line = {"label": label, "turn": turn, "cost": float(cost)}
        if reported is not None:
            line["reported"] = float(reported)
        with self.lock:
            with self.path.open("a") as fh:
                fh.write(json.dumps(line) + "\n")

    def charge(self, key: str, label: str, turn: int, reported: float, resume: bool) -> float:
        """Record one invocation's own cost. The CLI's `total_cost_usd` for a resumed conversation is the running total of the whole
        conversation (checked on round 30's sessions: every turn's figure equals the sum of the turns so far), so a resumed call costs the
        increase over the conversation's last figure. Fixed 2026-12-12: round 30's ledger summed the running totals and over-counted."""
        with self.lock:
            prev = self.last.get(key, 0.0) if resume else 0.0
            inc = max(0.0, float(reported) - prev)
            self.last[key] = max(prev, float(reported))
        self.add(label, turn, inc, reported)
        return inc


# --- one invocation --------------------------------------------------------------------------------------------
def command(claude_bin: str, prompt_text: str, sid: str, resume: bool, model: str = MODEL, budget: float = CALL_BUDGET_USD) -> list[str]:
    cmd = [claude_bin, "-p", prompt_text, "--model", model, "--output-format", "stream-json", "--verbose",
           "--permission-mode", PERMISSION_MODE, "--allowedTools", ALLOWED_TOOLS, "--disallowedTools", DISALLOWED_TOOLS,
           "--max-budget-usd", str(budget)]
    return cmd + (["--resume", sid] if resume else ["--session-id", sid])


def parse_result(stdout: str) -> dict:
    """The final result event of a stream-json run, without any text: cost, error flag, subtype, number of turns, session id."""
    last = None
    for line in stdout.splitlines():
        if line.startswith("{"):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "result":
                last = event
    if last is None:
        return {"ok": False, "cost": 0.0, "subtype": "no_result", "num_turns": 0, "session_id": None}
    return {"ok": not last.get("is_error", False) and last.get("subtype") == "success", "cost": float(last.get("total_cost_usd") or 0.0),
            "subtype": last.get("subtype"), "num_turns": int(last.get("num_turns") or 0), "session_id": last.get("session_id")}


def invoke(claude_bin: str, prompt_text: str, sid: str, resume: bool, cwd: Path, env: dict, ledger: Ledger, label: str, turn: int,
           model: str = MODEL, budget: float = CALL_BUDGET_USD, run=subprocess.run) -> dict:
    ledger.reserve(budget)
    done = run(command(claude_bin, prompt_text, sid, resume, model, budget), env=env, cwd=str(cwd), capture_output=True, text=True,
               timeout=INVOCATION_TIMEOUT)
    res = parse_result(done.stdout)
    res["returncode"] = done.returncode
    res["cost_increment"] = ledger.charge(sid, label, turn, res["cost"], resume)
    return res


def transcript_of(home: Path, sid: str) -> str | None:
    found = sorted((Path(home) / ".claude" / "projects").glob(f"*/{sid}.jsonl"))
    return str(found[0]) if found else None


# --- jobs ------------------------------------------------------------------------------------------------------
def run_task_turn(task: str, label: str, turn: int, prompt_text: str, sid: str, resume: bool, root: Path, fixture: Path, call, accept) -> dict:
    """One task-turn: the prompt, then at most MAX_CONTINUES continue messages while the acceptance check fails.
    `call(prompt, resume, turn)` makes the invocation, `accept(task, label)` the check."""
    results = [call(prompt_text, resume, turn)]
    continues = 0
    while not accept(task, label)[0] and continues < MAX_CONTINUES and results[-1]["ok"]:
        continues += 1
        results.append(call(continue_prompt(task, fixture), True, turn))
    return {"continues": continues, "ok": all(r["ok"] for r in results)}


def run_solo(task: str, root: Path, home: Path, cwd: Path, env: dict, ledger: Ledger, claude_bin: str, fixture: Path = FIXTURE,
             label: str = "f1", run=subprocess.run) -> dict:
    sid = str(uuid.uuid4())
    runs = json.loads((root / "prompts.json").read_text())
    text = runs[f"{task}-{label}"]["prompt"]

    def call(p, resume, turn):
        return invoke(claude_bin, p, sid, resume, cwd, env, ledger, f"{task}-{label}", turn, run=run)

    out = run_task_turn(task, label, 1, text, sid, False, root, fixture, call, lambda t, a: check(root, t, a, fixture))
    return {"task": task, "label": label, "transcript": transcript_of(home, sid)} | out


def run_session(label: str, root: Path, home: Path, cwd: Path, env: dict, ledger: Ledger, claude_bin: str, fixture: Path = FIXTURE,
                run=subprocess.run) -> dict:
    plan = json.loads((root / "sessions.json").read_text())[label]
    sid = str(uuid.uuid4())
    continues, ok = {}, True

    def call(p, resume, turn):
        return invoke(claude_bin, p, sid, resume, cwd, env, ledger, label, turn, run=run)

    for turn, (task, text) in enumerate(zip(plan["order"], plan["prompts"]), 1):
        out = run_task_turn(task, label, turn, text, sid, turn > 1, root, fixture, call, lambda t, a: check(root, t, a, fixture))
        continues[task] = out["continues"]
        ok = ok and out["ok"]
        if not out["ok"]:
            break
    return {"label": label, "order": plan["order"], "transcript": transcript_of(home, sid), "continues": continues, "ok": ok}


def warm_up(claude_bin: str, cwd: Path, env: dict, ledger: Ledger, run=subprocess.run) -> dict:
    """One call of the registered model before the batch, so the shared launch prefix is cached for every run (rounds 22 to 25)."""
    return invoke(claude_bin, WARMUP_PROMPT, str(uuid.uuid4()), False, cwd, env, ledger, "warm-up", 0, run=run)


def execute(stage: str, root: Path, home: Path, cwd: Path, env: dict, ledger: Ledger, claude_bin: str, runmap_path: Path,
            fixture: Path = FIXTURE, parallel: int = PARALLEL, run=subprocess.run, reruns: tuple = (), suffix: str = RERUN_SUFFIX) -> dict:
    """stage 0: warm-up and the first solo run; stage 1: the other 47 solo runs (repetition f1, then f2); stage 2: the 12 sessions; stage rerun: the
    sessions named in `reruns` under their new labels (the plan must hold them: `setup_reruns`). The run map (local) accumulates."""
    runmap = json.loads(runmap_path.read_text()) if runmap_path.exists() else {"fresh": [], "sessions": {}}
    names = sorted(tasks(fixture))
    if stage == "0":
        warm_up(claude_bin, cwd, env, ledger, run)
        jobs = [lambda: ("fresh", run_solo(SOLO_FIRST, root, home, cwd, env, ledger, claude_bin, fixture, run=run))]
    elif stage == "1":
        jobs = [(lambda t=t, rep=rep: ("fresh", run_solo(t, root, home, cwd, env, ledger, claude_bin, fixture, label=rep, run=run)))
                for rep in SOLO_REPS for t in names if (t, rep) != (SOLO_FIRST, SOLO_REPS[0])]
    elif stage == "2":
        if ledger.spent() > STAGE1_MAX_USD:
            raise StopRun(f"stages 0 and 1 cost more than USD {STAGE1_MAX_USD}: stage 2 does not start")
        jobs = [(lambda lab=lab: ("session", run_session(lab, root, home, cwd, env, ledger, claude_bin, fixture, run=run))) for lab in partitions(fixture)]
    elif stage == "rerun":
        if not reruns or suffix not in RERUN_SUFFIXES:
            raise ValueError("no session named for the re-run, or an unknown suffix")
        jobs = [(lambda lab=lab: ("session", run_session(lab + suffix, root, home, cwd, env, ledger, claude_bin, fixture, run=run))) for lab in reruns]
    else:
        raise ValueError(stage)
    errors = []
    with cf.ThreadPoolExecutor(parallel) as ex:
        futures = [ex.submit(j) for j in jobs]
        for fut in futures:
            try:
                kind, res = fut.result()
            except StopRun as e:
                errors.append(str(e))
                continue
            except Exception as e:                      # a failed job is reported by type only (an error text could carry a prompt)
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
        root = Path(a.root)
        print(len(setup_solo(root)), "solo runs prepared;", {k: len(v["order"]) for k, v in setup_sessions(root).items()})
    else:
        ok, line = check(Path(a.root), a.task, a.label)
        print("accepted" if ok else "failing", "-", line)


if __name__ == "__main__":
    main()
