"""The call signature of a run: for each model call of a run or a task-turn, the sorted tool categories it used, and nothing else.

Categories per tool use: R read, S search (Grep, Glob, LS), E edit or write, T test run (a Bash command that runs the fixture's test script), B any other
Bash command, O any other tool; a call with no tool use is '.'. A signature is a list of such strings, one per call, for example
['RS', 'R', 'ET', 'O']: an orientation call that reads and searches, a read, an edit and the test run in one call, a closing call. No command, path, file
name or text is kept, and the number of calls of a signature is the stored `k` of the same run.

    python -m bench.optimizer_lab.call_signatures extract --runmap RUNMAP.json --batch L --out BATCH.json [--no-fresh]
    python -m bench.optimizer_lab.call_signatures merge --out results/baseline-estimate-call-signatures.json A=A.json D=D.json ...

`extract` reads local transcripts (never printed or written) in the way round 22's `extract` does; `merge` joins the per-batch files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CATEGORIES = {"R": "read", "S": "search (Grep, Glob, LS)", "E": "edit or write", "T": "test run (Bash with the fixture's test script)",
              "B": "other Bash", "O": "other tool", ".": "no tool use"}
SIGNATURES_FILE = "baseline-estimate-call-signatures.json"


def category(block: dict) -> str:
    name = block.get("name")
    inp = block.get("input") or {}
    if name == "Read":
        return "R"
    if name in ("Grep", "Glob", "LS"):
        return "S"
    if name in ("Edit", "MultiEdit", "Write", "NotebookEdit"):
        return "E"
    if name == "Bash":
        return "T" if "run_tests" in str(inp.get("command", "")) else "B"
    return "O"


def signature(calls: list[dict]) -> list[str]:
    """One string of sorted categories per call (calls: dicts with a list of content `blocks`, as `session_tokens.load` returns them)."""
    out = []
    for c in calls:
        cats = sorted(category(b) for b in c["blocks"] if isinstance(b, dict) and b.get("type") == "tool_use")
        out.append("".join(cats) or ".")
    return out


def n_tools(sig: list[str]) -> int:
    """Tool uses in a signature (a call batches several of them)."""
    return sum(len(s) for s in sig if s != ".")


def count(sig: list[str], cat: str) -> int:
    return sum(s.count(cat) for s in sig if s != ".")


def edit_test_merged(sig: list[str]) -> bool:
    """True when an edit and a test run share one call."""
    return any("E" in s and "T" in s for s in sig)


def extract(runmap: dict, batch: str, fresh: bool = True) -> list[dict]:
    """Rows of one batch from a run map (round 22's: runmap["sessions"][label] and runmap["fresh"][i] = {task, label, transcript})."""
    from bench.optimizer_lab import baseline_estimate_r22 as r22
    from bench.optimizer_lab import session_tokens as st
    rows = []
    for label, s in sorted(runmap.get("sessions", {}).items()):
        order, parts = r22.session_parts(s, label)
        for pos, t in enumerate(order, 1):
            rows.append({"kind": "grouped", "session": label, "task": t, "pos": pos, "sig": signature(parts[t])})
    if fresh:
        for r in runmap.get("fresh", []):
            rows.append({"kind": "fresh", "session": None, "task": r["task"], "pos": None, "label": r["label"],
                         "sig": signature(st.load(r["transcript"], main_only=False))})
    return rows


def merge(files: dict[str, Path]) -> dict:
    batches = {b: json.loads(Path(p).read_text()) for b, p in sorted(files.items())}
    return {"label": "call signatures: the tool categories of each call of each stored run, no text; the number of calls of a signature is the stored k of the same run",
            "categories": CATEGORIES, "batches": batches}


def load(res_dir: Path) -> dict[str, list[dict]]:
    return json.loads((Path(res_dir) / SIGNATURES_FILE).read_text())["batches"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--runmap", required=True)
    e.add_argument("--batch", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--no-fresh", action="store_true")
    g = sub.add_parser("merge")
    g.add_argument("--out", required=True)
    g.add_argument("pairs", nargs="+", help="BATCH=FILE")
    a = ap.parse_args()
    if a.cmd == "extract":
        rows = extract(json.loads(Path(a.runmap).read_text()), a.batch, fresh=not a.no_fresh)
        Path(a.out).write_text(json.dumps(rows))
        print(a.batch, len(rows), "rows")
    else:
        files = dict(p.split("=", 1) for p in a.pairs)
        Path(a.out).write_text(json.dumps(merge(files), indent=None, sort_keys=True) + "\n")
        print(len(files), "batches")


if __name__ == "__main__":
    main()
