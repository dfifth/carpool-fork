"""Round 15, post hoc and not gated: how much does E9 depend on the history call level K?

Written after the single scoring run of round 15, from the same stored rows. It changes no verdict. It answers "how much
history is needed" for the one input E9 takes from earlier sessions: the mean number of calls of a session's first task.

    PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r15_posthoc \
        --b-runs bench/optimizer_lab/results/baseline-estimate-r15-runs.json \
        --a-runs bench/optimizer_lab/results/baseline-estimate-r13-runs.json \
        --out bench/optimizer_lab/results/baseline-estimate-r15-posthoc.json

Both batches share the 96 fresh runs (24 tasks x 4), so the truth is the same. Each batch is scored with E9 at a grid of K, and
at the mean first-task calls of every subset of m of the eight sessions (four per batch). The subsets include the scored
batch's own sessions (not blind), so this is a sensitivity analysis, not a held-out result.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r15 as m

GRID = (4.0, 4.25, 4.5, 4.625, 4.75, 5.0)
LIMITS = {"task_total_median": 0.10, "session_total_median": 0.10, "session_total_max": 0.20}


def e9_at(rows: list[dict], level: float) -> dict:
    recs = m.predictions(rows, level=level)
    cases = [r for r in recs if r["pos"] >= 2]
    tot = [abs(r["E9"]["total"] / r["truth"]["total"] - 1) for r in cases]
    usd = [abs(r["E9"]["usd"] / r["truth"]["usd"] - 1) for r in cases]
    sess = m.session_level(recs, rows)
    return {"task_total_median": round(float(np.median(tot)), 6), "task_total_p90": round(float(np.percentile(tot, 90)), 6),
            "task_usd_median": round(float(np.median(usd)), 6),
            "session_total_median": sess["total"]["E9"]["median"], "session_total_max": sess["total"]["E9"]["max"],
            "session_usd_median": sess["usd"]["E9"]["median"], "session_usd_max": sess["usd"]["E9"]["max"]}


def passes(cell: dict) -> bool:
    return all(cell[k] <= v for k, v in LIMITS.items())


def first_calls(rows: list[dict]) -> list[int]:
    return [int(rs[0]["k"]) for rs in r13.session_rows(rows).values()]


def analyse(b_rows: list[dict], a_rows: list[dict]) -> dict:
    firsts = first_calls(a_rows) + first_calls(b_rows)
    fresh_mean = float(np.mean([r["k"] for r in b_rows if r["kind"] == "fresh"]))
    cache: dict[float, dict] = {}

    def at(level: float) -> dict:
        key = round(level, 6)
        if key not in cache:
            cache[key] = {"B": e9_at(b_rows, level), "A": e9_at(a_rows, level)}
        return cache[key]

    grid = {f"{k:g}": at(k) for k in GRID}
    subsets = {}
    for size in range(1, len(firsts) + 1):
        levels = [float(np.mean(c)) for c in itertools.combinations(firsts, size)]
        ok = [all(passes(at(k)[b]) for b in ("A", "B")) for k in levels]
        subsets[str(size)] = {"n_subsets": len(levels), "level_min": round(min(levels), 4), "level_max": round(max(levels), 4),
                              "share_passing_limits_on_both_batches": round(float(np.mean(ok)), 4)}
    return {"status": "post hoc, not gated, changes no verdict; subsets include the scored sessions' own first tasks",
            "first_task_calls_all_sessions": firsts, "fresh_mean_calls": round(fresh_mean, 4), "grid": grid, "subsets": subsets}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--b-runs", required=True)
    ap.add_argument("--a-runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = analyse(json.loads(Path(a.b_runs).read_text())["rows"], json.loads(Path(a.a_runs).read_text())["rows"])
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: out["subsets"][k]["share_passing_limits_on_both_batches"] for k in out["subsets"]}))


if __name__ == "__main__":
    main()
