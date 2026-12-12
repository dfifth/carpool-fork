"""Round 16 (addendum Q): a clean replication of E9 on a third grouped batch (C), the call level taken from history only.

Batch C is the same 24 tasks of `fixtures/confirm3` in four new sessions of six (labels c1..c4; a re-run under the suffix r),
scored against the 96 round-3 fresh runs. The call level is K = 4.625, the mean of the eight first-task call counts of the
scored sessions of batches A and B, frozen before any C session; E8 uses the pooled later-task ratio 0.72. Everything else
(gates G0 to G5, M0, the estimators E0, E2, E3, E9a) is round 15's.

    python -m bench.optimizer_lab.baseline_estimate_r16 extract --runmap RUNMAP.json --workspace WORKSPACE \
        --out bench/optimizer_lab/results/baseline-estimate-r16-runs.json
    python -m bench.optimizer_lab.baseline_estimate_r16 score --runs bench/optimizer_lab/results/baseline-estimate-r16-runs.json \
        --b-runs bench/optimizer_lab/results/baseline-estimate-r15-runs.json --out bench/optimizer_lab/results/baseline-estimate-r16.json

`extract` is the round-13 extraction (local transcripts, never printed or written; one aggregate row per run). `score` reads
only those rows. Only aggregates and public fixture ids are written: no prompt, reply, path or session id.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r15 as r15

# --- frozen constants (addendum Q) ------------------------------------------------------------------------
FIRST_CALLS_A_B = (4, 5, 4, 5, 5, 5, 5, 4)      # first-task calls of the scored sessions of batch A (4, 5, 4, 5) and B (5, 5, 5, 4)
K_HISTORY = 4.625                                # their mean, frozen before any C session
RHO_E8 = 0.72                                    # the pooled later-task call ratio of A (0.775) and B (0.670), rounded
SEED_START = 20261301
LABELS = ("c1", "c2", "c3", "c4")
MAX_OVERLAP = 3
JUDGED = r15.JUDGED
PRIMARY = r15.PRIMARY
SENSITIVITY_K = (4.25, 4.5, 4.625, 4.75)         # descriptive, never gated


# --- the partition --------------------------------------------------------------------------------------
def _positions(parts: list[list[str]]) -> dict[str, int]:
    return {t: p for s in parts for p, t in enumerate(s)}


def earlier_partitions(tasks: list[str]) -> list[list[str]]:
    """The four sessions of batch A and the four of batch B (the registered partitions of rounds 13 and 15)."""
    return list(r13.partition(sorted(tasks))) + list(r15.partition_b(sorted(tasks)).values())


def positions_ok(parts: list[list[str]], earlier: list[list[str]]) -> bool:
    """No task stands at the position it had in batch A or in batch B."""
    pos_a, pos_b, pos_c = _positions(earlier[:4]), _positions(earlier[4:]), _positions(parts)
    return not any(pos_c[t] == pos_a[t] or pos_c[t] == pos_b[t] for t in pos_c)


def overlap_ok(parts: list[list[str]], earlier: list[list[str]]) -> bool:
    """No session shares more than MAX_OVERLAP tasks with a session of batch A or B."""
    return all(len(set(x) & set(y)) <= MAX_OVERLAP for x in parts for y in earlier)


def partition_ok(parts: list[list[str]], earlier: list[list[str]]) -> bool:
    return positions_ok(parts, earlier) and overlap_ok(parts, earlier)


def find_seed(tasks: list[str], start: int = SEED_START, limit: int = 100000) -> int:
    """The first seed from `start` upward whose shuffle (cut into four sessions of six) satisfies `partition_ok`."""
    earlier = earlier_partitions(tasks)
    for seed in range(start, start + limit):
        if partition_ok(r13.partition(sorted(tasks), seed), earlier):
            return seed
    raise ValueError("no seed found")


def partition_c(tasks: list[str], seed: int | None = None) -> dict[str, list[str]]:
    seed = find_seed(tasks) if seed is None else seed
    return {label: p for label, p in zip(LABELS, r13.partition(sorted(tasks), seed))}


# --- scoring --------------------------------------------------------------------------------------------
def k_sensitivity(rows: list[dict]) -> dict:
    """E9 at other history levels on these rows (descriptive): task-level total tokens and session-level total tokens."""
    out = {}
    for k in SENSITIVITY_K:
        recs = r15.predictions(rows, level=k, rho=RHO_E8)
        cases = [r for r in recs if r["pos"] >= 2]
        tot = [abs(r["E9"]["total"] / r["truth"]["total"] - 1) for r in cases]
        s = r15.session_level(recs, rows)["total"]["E9"]
        out[f"{k:g}"] = {"task_total_median": round(float(np.median(tot)), 6), "task_total_p90": round(float(np.percentile(tot, 90)), 6),
                         "session_total_median": s["median"], "session_total_max": s["max"]}
    return out


def pooled_false_savings(c_rows: list[dict], b_rows: list[dict] | None) -> dict | None:
    """Descriptive: the false-saving counts of batches B and C together (the gate needs 5 cases below 15% in one batch)."""
    if b_rows is None:
        return None
    recs = [r for rows in (b_rows, c_rows) for r in r15.predictions(rows, level=K_HISTORY, rho=RHO_E8) if r["pos"] >= 2]
    return {"cases": len(recs), "by_estimator": {e: {q: r13.false_saving(recs, q, e) for q in r13.SESSION_QUANTITIES} for e in JUDGED}}


def score(payload: dict, b_rows: list[dict] | None = None) -> dict:
    rows = payload["rows"]
    result = r15.score(payload, None, level=K_HISTORY, rho=RHO_E8)
    result["label"] = payload.get("label")
    result["registered"] = {"K_history": K_HISTORY, "E8_rho": RHO_E8, "first_calls_A_B": list(FIRST_CALLS_A_B), "addendum": "Q"}
    if result["m0"]["all_ok"]:
        result["descriptive"]["first_task_calls"]["K"] = K_HISTORY
        result["descriptive"]["k_sensitivity"] = k_sensitivity(rows)
        result["descriptive"]["pooled_B_C"] = pooled_false_savings(rows, b_rows)
        if b_rows is not None:
            result["descriptive"]["batch_B_at_this_level"] = {
                "status": "exposed in round 15; descriptive",
                "task_total_median": r15_total_median(b_rows)}
    return result


def r15_total_median(rows: list[dict]) -> float:
    recs = [r for r in r15.predictions(rows, level=K_HISTORY, rho=RHO_E8) if r["pos"] >= 2]
    return round(float(np.median([abs(r["E9"]["total"] / r["truth"]["total"] - 1) for r in recs])), 6)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--runmap", required=True)
    e.add_argument("--workspace", required=True)
    e.add_argument("--fresh-runs", default="bench/optimizer_lab/results/baseline-estimate-r3-runs.json")
    e.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--runs", required=True)
    s.add_argument("--b-runs", default=None)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "extract":
        runmap = json.loads(Path(a.runmap).read_text())
        meta = {(r["task"], r["label"]): r for r in json.loads(Path(a.fresh_runs).read_text())["per_run"]}
        payload = r13.extract(runmap, Path(a.workspace), meta)
        payload["label"] = ("live measurement (Claude Code subagents on nmayp's subscription): one-task sessions of round 3 "
                            "and six-task sessions of batch C (round 16); aggregates per run, no text")
        Path(a.out).write_text(json.dumps(payload, indent=1) + "\n")
        print(f"wrote {len(payload['rows'])} rows to {a.out}")
    else:
        payload = json.loads(Path(a.runs).read_text())
        b_rows = json.loads(Path(a.b_runs).read_text())["rows"] if a.b_runs else None
        result = score(payload, b_rows)
        Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        print(json.dumps(result["verdicts"]))


if __name__ == "__main__":
    main()
