"""Round 16, post hoc and not gated: how much history does the level K of E9 need, now that three batches exist?

Written after the single scoring run of round 16, from the same stored rows. It changes no verdict. E9 takes one number from
earlier sessions, the mean call count K of the first tasks of grouped sessions; this asks how often a mean of m of the twelve
first-task counts (four per batch, batches A, B and C) is a level at which E9 passes on all three batches, and where those levels are.

    PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r16_posthoc \
        --c-runs bench/optimizer_lab/results/baseline-estimate-r16-runs.json \
        --b-runs bench/optimizer_lab/results/baseline-estimate-r15-runs.json \
        --a-runs bench/optimizer_lab/results/baseline-estimate-r13-runs.json \
        --out bench/optimizer_lab/results/baseline-estimate-r16-posthoc.json

The three batches share the 96 fresh runs, so the truth is the same. The subsets include the scored batches' own sessions (not
blind): a sensitivity analysis, not a held-out result.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r15 as m
from bench.optimizer_lab import baseline_estimate_r15_posthoc as p15

SCAN = tuple(round(3.5 + 0.05 * i, 2) for i in range(41))   # 3.5 .. 5.5
BATCHES = ("A", "B", "C")


def later_call_spread(rows: list[dict]) -> dict:
    """Per batch: the sessions whose later tasks (positions 2 to 6) did not all make the same number of calls."""
    out = {}
    for s, rs in r13.session_rows(rows).items():
        ks = sorted({int(r["k"]) for r in rs[1:]})
        out[s] = {"later_calls_distinct": ks, "varies": len(ks) > 1}
    return out


def iid_share_passing(values: list[int], size: int, passing) -> float:
    """Exact share of means of `size` draws with replacement from `values` (an independent history) that pass."""
    dist: dict[int, float] = {0: 1.0}
    for _ in range(size):
        nxt: dict[int, float] = {}
        for tot, pr in dist.items():
            for v in values:
                nxt[tot + v] = nxt.get(tot + v, 0.0) + pr / len(values)
        dist = nxt
    return float(sum(pr for tot, pr in dist.items() if passing(tot / size)))


def savings_by_session(rows: list[dict], level: float) -> dict:
    """Per session (tasks 2 to 6 summed): the true saving against the fresh means, the saving E9 would print, and whether a
    saving of 15% or more was printed where the truth is below 15% (the false-saving rule applied to whole sessions)."""
    recs = [r for r in m.predictions(rows, level=level) if r["pos"] >= 2]
    out = {}
    for q in ("total", "usd"):
        cells = {}
        for sess in sorted({r["session"] for r in recs}):
            rs = [r for r in recs if r["session"] == sess]
            obs, truth, est = (sum(r[k][q] for r in rs) for k in ("obs", "truth", "E9"))
            cells[sess] = {"true_saving": round(1 - obs / truth, 4), "printed_saving": round(1 - obs / est, 4)}
        below = [c for c in cells.values() if c["true_saving"] < 0.15]
        out[q] = {"sessions": cells, "n_below_15": len(below),
                  "n_false": sum(c["printed_saving"] >= 0.15 for c in below)}
    return out


def analyse(c_rows: list[dict], b_rows: list[dict], a_rows: list[dict]) -> dict:
    data = {"A": a_rows, "B": b_rows, "C": c_rows}
    firsts = {b: p15.first_calls(r) for b, r in data.items()}
    allf = [k for b in BATCHES for k in firsts[b]]
    fresh_mean = float(np.mean([r["k"] for r in c_rows if r["kind"] == "fresh"]))
    cache: dict[tuple[str, float], dict] = {}

    def at(batch: str, level: float) -> dict:
        key = (batch, round(level, 6))
        if key not in cache:
            cache[key] = p15.e9_at(data[batch], level)
        return cache[key]

    def passing(level: float, batches=BATCHES) -> bool:
        return all(p15.passes(at(b, level)) for b in batches)

    ok_levels = [k for k in SCAN if passing(k)]
    window = {"scan_step": 0.05, "passing_levels": ok_levels,
              "lowest": min(ok_levels) if ok_levels else None, "highest": max(ok_levels) if ok_levels else None,
              "has_holes": bool(ok_levels) and len(ok_levels) != round((max(ok_levels) - min(ok_levels)) / 0.05) + 1,
              "lowest_vs_fresh_mean": round(min(ok_levels) / fresh_mean - 1, 4) if ok_levels else None,
              "highest_vs_fresh_mean": round(max(ok_levels) / fresh_mean - 1, 4) if ok_levels else None}
    subsets = {}
    for size in range(1, len(allf) + 1):
        levels = [float(np.mean(c)) for c in itertools.combinations(allf, size)]
        subsets[str(size)] = {"n_subsets": len(levels), "level_min": round(min(levels), 4), "level_max": round(max(levels), 4),
                              "share_passing_on_all_three": round(float(np.mean([passing(k) for k in levels])), 4),
                              "share_passing_independent_draws": round(iid_share_passing(allf, size, passing), 4)}
    return {"status": "post hoc, not gated, changes no verdict; subsets include the scored sessions' own first tasks",
            "first_task_calls_by_batch": firsts, "first_task_calls_mean": round(float(np.mean(allf)), 4),
            "first_task_calls_sd": round(float(np.std(allf, ddof=1)), 4), "fresh_mean_calls": round(fresh_mean, 4),
            "batch_mean_vs_fresh": {b: round(float(np.mean(firsts[b])) / fresh_mean - 1, 4) for b in BATCHES},
            "later_call_spread": {b: later_call_spread(data[b]) for b in BATCHES},
            "window": window,
            "savings_by_session": {"B_at_4.5": savings_by_session(b_rows, 4.5), "C_at_4.625": savings_by_session(c_rows, 4.625)},
            "grid": {f"{k:g}": {b: at(b, k) for b in BATCHES} for k in p15.GRID},
            "subsets": subsets}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--c-runs", required=True)
    ap.add_argument("--b-runs", required=True)
    ap.add_argument("--a-runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rd = lambda p: json.loads(Path(p).read_text())["rows"]
    out = analyse(rd(a.c_runs), rd(a.b_runs), rd(a.a_runs))
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"lowest": out["window"]["lowest"], "highest": out["window"]["highest"], "share_passing_on_all_three": {k: v["share_passing_on_all_three"] for k, v in out["subsets"].items()}}))


if __name__ == "__main__":
    main()
