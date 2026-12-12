"""Review of round 30 on a fresh read (diary 2026-12-12 09:03:30 UTC): the spend ledger, the visibility of the carried-edit signal, and the gate's power.

    python -m bench.optimizer_lab.review_r30 --runmap RUNMAP.json --ledger LEDGER.jsonl --out results/review-r30.json

Reads the local run logs named in the runmap and the local ledger (never printed or written: only counts, categories and ratios reach the output).
(1) Spend: the CLI's `total_cost_usd` of a resumed turn is the conversation's running total; per conversation, the figure of turn t is compared with
the running sum of half the dollar formula (`r13.usd_of`) over the stored rows, and the spend is rebuilt from each conversation's last figure.
(2) Signal: per task-turn, file work through the Read/Edit/Write tools (what `r22.turn_ops` sees) against file work through Bash, classified by a
pattern match on the command (`bash_kind`). (3) Post hoc, not a result: K6 with a Bash-aware carried count, the rules fixed before it was first run.
(4) The probability that a correctly calibrated range passes the coverage gate.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.stats import binom

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import confirm_r30 as c30

BASH_EDIT = re.compile(r"(sed\s+-i|perl\s+-[a-z]*i|\.write_text\(|open\([^)]*['\"][wa]['\"]|>\s*\S+\.py|\btee\b|\bpatch\b|\.replace\()")
BASH_READ = re.compile(r"(\bcat\b|\bsed\s+-n|\bhead\b|\btail\b|\bgrep\b|\bnl\b|\bawk\b)")
PY_FILE = re.compile(r"[\w./-]+\.py\b")
TOOL_EDIT = ("Edit", "MultiEdit", "Write")
CLI_SCALE = 0.5                      # the CLI's cost figure over r13.usd_of, the same on every solo run of round 30
C6 = 1.30
E_CALLS = c30.E_REGISTERED["calls"]
SOLO_SUFFIXES = ("-f1", "-f2")
STAGES = {"sessions_stage_2": ("p1a", "p1b", "p1c", "p2a", "p2b", "p2c", "p3a", "p3b", "p3c", "p4a", "p4b", "p4c"),
          "aborted_first_rerun_attempt": ("p1ar", "p2cr"), "second_rerun_attempt": ("p1as", "p2cs")}


def bash_kind(cmd: str) -> str:
    """'edit' if the command writes a file, else 'read' if it reads one, else 'other' (a pattern match, not a parser)."""
    if BASH_EDIT.search(cmd):
        return "edit"
    if BASH_READ.search(cmd):
        return "read"
    return "other"


def turn_work(calls: list[dict]) -> dict:
    """Counts and file sets of one task-turn: tool-call names, Bash kinds, and the basenames read and edited (tools and Bash together)."""
    names, kinds = collections.Counter(), collections.Counter()
    read, edit, tool_edit = set(), set(), False
    for call in calls:
        for b in call["blocks"]:
            if not (isinstance(b, dict) and b.get("type") == "tool_use"):
                continue
            name, inp = b.get("name"), b.get("input") or {}
            names[name] += 1
            if name == "Bash":
                cmd = str(inp.get("command", ""))
                kind = bash_kind(cmd)
                kinds[kind] += 1
                files = {os.path.basename(x) for x in PY_FILE.findall(cmd)}
                if kind == "edit":
                    edit |= files
                elif kind == "read":
                    read |= files
            elif name == "Read":
                read.add(os.path.basename(str(inp.get("file_path", ""))))
            elif name in TOOL_EDIT:
                tool_edit = True
                edit.add(os.path.basename(str(inp.get("file_path", ""))))
    return {"names": names, "kinds": kinds, "read": read, "edit": edit, "tool_edit": tool_edit, "bash_edit": kinds["edit"] > 0}


def carried(turns: list[dict]) -> list[int]:
    """r22's carried-edit count on the Bash-aware file sets: files edited in the turn and not read in it, seen in an earlier turn."""
    seen: set[str] = set()
    out = []
    for w in turns:
        out.append(len((w["edit"] - w["read"]) & seen))
        seen |= w["read"] | w["edit"]
    return out


def running_total_ratios(ledger: dict, rows: list[dict]) -> dict[str, list[float]]:
    """Per stored conversation: the CLI figure of each turn over the running sum of CLI_SCALE times the formula (1.0 = a running total)."""
    out = {}
    for lab in sorted({r["label"] for r in rows if r["kind"] == "grouped"}):
        rs = sorted((r for r in rows if r["label"] == lab), key=lambda r: r["pos"])
        cum, ratios = 0.0, []
        for r in rs:
            cum += CLI_SCALE * r13.assemble(r13.row_components(r))["usd"]
            ratios.append(ledger[(lab.replace("session-", ""), r["pos"])] / cum)
        out[lab.replace("session-", "")] = ratios
    return out


def corrected_spend(entries: list[dict]) -> dict:
    """Solo runs and warm-ups are single calls (summed); a conversation costs its last figure. Also the sum as logged."""
    solo = sum(x["cost"] for x in entries if x["label"].endswith(SOLO_SUFFIXES) or x["label"] == "warm-up")
    last: dict[str, float] = {}
    for x in entries:
        if not (x["label"].endswith(SOLO_SUFFIXES) or x["label"] == "warm-up"):
            last[x["label"]] = max(last.get(x["label"], 0.0), x["cost"])
    out = {"solo_stages_0_and_1": round(solo, 4)}
    for stage, labels in STAGES.items():
        out[stage] = round(sum(last[k] for k in labels), 4)
    out["ledger_total"] = round(solo + sum(last.values()), 4)
    out["as_logged"] = round(sum(x["cost"] for x in entries), 4)
    return out


def gate_power(n: int = 12, need: float = c30.COVERAGE_MIN, levels: tuple = (0.85, 0.90, 0.95)) -> dict:
    k = int(np.ceil(need * n))
    return {"sessions": n, "inside_needed": k, "pass_probability": {f"{p:.2f}": round(float(binom.sf(k - 1, n, p)), 4) for p in levels}}


def posthoc_k6(sessions: dict[str, list[dict]], rows: list[dict]) -> dict:
    """POST HOC (scored data, not a result): K6 with the Bash-aware carried count; the calls range with the frozen e."""
    tc = r21.truth_calls(rows)
    out = []
    for s, turns in sorted(sessions.items()):
        rs = sorted((r for r in rows if r["kind"] == "grouped" and r["session"] == s), key=lambda r: r["pos"])
        cr = carried(turns)
        judged = [r for r in rs if r["pos"] >= 2]
        g = sum(r["k"] for r in judged)
        f = sum(tc[r["task"]] for r in judged)
        fhat = sum(r["k"] + C6 * (cr[r["pos"] - 1] > 0) for r in judged)
        truth, point = 100 * (1 - g / f), 100 * (1 - g / fhat)
        lo, hi = 100 * (1 - g * (1 + E_CALLS) / fhat), 100 * (1 - g * (1 - E_CALLS) / fhat)
        out.append({"session": s, "judged_turns_carried": int(sum(x > 0 for x in cr[1:])), "truth_pct": round(truth, 2), "point_pct": round(point, 2),
                    "inside": bool(lo <= truth <= hi)})
    return {"sessions": out, "inside": int(sum(o["inside"] for o in out)),
            "median_abs_error_pts": round(float(np.median([abs(o["point_pct"] - o["truth_pct"]) for o in out])), 2)}


def review(runmap: dict, entries: list[dict]) -> dict:
    rows = c30.load()
    ledger = {}
    for x in entries:
        ledger[(x["label"], x["turn"])] = x["cost"]               # the last entry of a (label, turn) wins
    solo_ratio = [ledger[(f"{r['task']}-{r['label']}", 1)] / r13.assemble(r13.row_components(r))["usd"] for r in rows if r["kind"] == "fresh"]
    rt = running_total_ratios(ledger, rows + [r for r in c30.stored_batches()["S"] if r["session"] in c30.replaced_sessions()])
    labels = sorted({r["label"].replace("session-", "") for r in rows if r["kind"] == "grouped"})
    by_pos = {k: collections.Counter() for k in ("first", "judged")}
    names_all = collections.Counter()
    sessions = {}
    for lab in labels:
        order, parts = r22.session_parts(runmap["sessions"][lab], lab)
        turns = [turn_work(parts[t]) for t in order]
        sessions[lab[:-1] if c30.is_rerun(lab) else lab] = turns
        for pos, w in enumerate(turns, 1):
            key = "first" if pos == 1 else "judged"
            names_all += w["names"]
            by_pos[key]["turns"] += 1
            by_pos[key]["tool_edit"] += w["tool_edit"]
            by_pos[key]["bash_edit"] += w["bash_edit"]
            by_pos[key]["any_edit"] += w["tool_edit"] or w["bash_edit"]
            by_pos[key]["bash_read_commands"] += w["kinds"]["read"]
            by_pos[key]["read_tool_calls"] += w["names"]["Read"]
    stored_edit = {k: int(sum(r["edit_files"] > 0 for r in rows if r["kind"] == "grouped" and (r["pos"] >= 2) == (k == "judged"))) for k in by_pos}
    return {"label": "round 30 review on a fresh read (diary 2026-12-12 09:03:30 UTC); counts only",
            "spend": {"cli_over_formula_solo": {"min": round(min(solo_ratio), 4), "max": round(max(solo_ratio), 4), "n": len(solo_ratio)},
                      "running_total_ratio": {"conversations": len(rt), "min": round(min(min(v) for v in rt.values()), 4),
                                              "max": round(max(max(v) for v in rt.values()), 4)},
                      "corrected_usd": corrected_spend(entries)},
            "signal": {"session_tool_calls": dict(sorted(names_all.items())), "turns": {k: dict(v) for k, v in by_pos.items()},
                       "stored_rows_with_edit_files": stored_edit},
            "posthoc_bash_aware_k6": posthoc_k6(sessions, rows),
            "gate_power": gate_power()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runmap", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    entries = [json.loads(x) for x in Path(a.ledger).read_text().splitlines() if x.strip()]
    res = review(json.loads(Path(a.runmap).read_text()), entries)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print("written")


if __name__ == "__main__":
    main()
