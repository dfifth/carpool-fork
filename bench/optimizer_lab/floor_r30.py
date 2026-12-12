"""Round 30 floor test: the narrowest 90% range any estimator could print for one session, because two solo runs of the same tasks differ.

For a session with Carpool cost g and expected solo cost f (the sum of the mean stored solo runs of its tasks), the truth the gate GA uses is the
sum of `runs` measured solo runs per task. An oracle that knows g and f exactly still faces the solo-run noise: the sum over the session's tasks
of the variance of one solo run (ddof=1 over the stored runs of the task) divided by `runs`. The range is 1 - g / (f -+ 1.645 sd), as a saving in
points; the floor of a pool is the median over its sessions of the larger distance from the saving to an end. Stored data, no model call.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r29_real as r29

Z90 = 1.645
LIMITS = {"usd": 15.0, "total": 25.0, "calls": 20.0}   # GA half-width limits in points, frozen in the diary before this was computed
RUNS = (1, 2)


def session_floor(g: float, f: float, task_runs: list, runs: int) -> float:
    """Half-width in points of the oracle's range for one session; task_runs holds, per task, the stored solo costs."""
    var = sum(float(np.var(np.asarray(x, float), ddof=1)) / runs for x in task_runs)
    sd = float(np.sqrt(var))
    lower = 1.0 - g / max(f - Z90 * sd, 1e-9)
    upper = 1.0 - g / (f + Z90 * sd)
    s = 1.0 - g / f
    return 100.0 * max(s - lower, upper - s)


def pool_floor(pool: dict, currency: str, runs: int) -> dict:
    g, f, _ = r29.arrays(pool, currency)
    hw = [session_floor(float(gi), float(fi), [[r[currency] for r in pool["fresh"][t]] for t in s["tasks"]], runs)
          for s, gi, fi in zip(pool["sessions"], g, f)]
    return {"median": float(np.median(hw)), "max": float(np.max(hw)), "sessions": len(hw)}


def floors(pools: dict) -> dict:
    out = {"limits": LIMITS, "floor": {}}
    for kind in r29.KINDS:
        out["floor"][kind] = {c: {str(r): pool_floor(pools[kind], c, r) for r in RUNS} for c in r29.CURRENCIES}
    over = [f"{k} {c} truth={r} run(s)" for k, by in out["floor"].items() for c, byr in by.items() for r, v in byr.items() if v["median"] > LIMITS[c]]
    out["impossible_by_floor"] = over
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).write_text(json.dumps(floors(r29.load_pools()), indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
