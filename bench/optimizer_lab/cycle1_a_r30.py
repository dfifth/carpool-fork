"""Round 30, cycle 1: candidate A for one session. The user's holdout range for the average, widened by the spread of other kinds' sessions.

Range for one session of the held-out kind K: [S_low + (q5 - m_o), S_high + (q95 - m_o)], with S_low and S_high the randomization range of a
holdout drawn from K, q5 and q95 the 5th and 95th percentile of the other kinds' per-session savings and m_o their mean. Coverage is the share of K's
sessions whose true saving (1 - g / f from the stored solo twins) lies inside, averaged over the draws. Stored sessions, no model call.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r29_real as r29
from carpool import saving_holdout as sh

SEED = 30001
DRAWS = 300
PERMS = 99
LEVEL = 0.90
GATED_TOTAL = 192
TOTALS = (48, 192)
COVERAGE_FLOOR = 0.85
LIMITS = {"usd": 15.0, "total": 25.0, "calls": 20.0}


def borrowed_shape(pools: dict, held: str, currency: str) -> tuple:
    """(q5 - m_o, q95 - m_o): the 5th and 95th percentile of the other kinds' per-session savings, relative to their mean."""
    others = np.concatenate([r29.session_savings(pools[k], currency) for k in r29.KINDS if k != held])
    q5, q95 = np.percentile(others, [5, 95])
    return float(q5 - others.mean()), float(q95 - others.mean())


def session_range(avg_low: float, avg_high: float, shape: tuple) -> tuple:
    return avg_low + shape[0], avg_high + shape[1]


def run(pools: dict, seed: int = SEED, draws: int = DRAWS, totals: tuple = TOTALS, perms: int = PERMS) -> dict:
    rng = np.random.default_rng(seed)
    out = {"seed": seed, "draws": draws, "permutations": perms, "level": LEVEL, "cells": {}}
    for held in r29.KINDS:
        for total in totals:
            cov = {c: [] for c in r29.CURRENCIES}
            half = {c: [] for c in r29.CURRENCIES}
            refused = {c: 0 for c in r29.CURRENCIES}
            for _ in range(draws):
                salt = str(int(rng.integers(0, 2 ** 62)))
                recs = r29.draw_records(rng, [pools[held]], total, salt)
                for c in r29.CURRENCIES:
                    try:
                        est = sh.estimate_saving(recs, c, LEVEL, perms, int(rng.integers(0, 2 ** 31)))
                    except ValueError:
                        refused[c] += 1
                        continue
                    lo, hi = session_range(est["low_pct"], est["high_pct"], borrowed_shape(pools, held, c))
                    cov[c].append(r29.share_inside(r29.session_savings(pools[held], c), lo, hi))
                    half[c].append((hi - lo) / 2.0)
            out["cells"][f"{held} {total}"] = {c: {"coverage": float(np.mean(cov[c])) if cov[c] else 0.0, "median_half_width": float(np.median(half[c])) if half[c] else float("nan"),
                                                   "draws_used": len(cov[c]), "refused": refused[c]} for c in r29.CURRENCIES}
    return out


def verdict(res: dict, total: int = GATED_TOTAL) -> dict:
    fails = []
    for key, by in res["cells"].items():
        if not key.endswith(f" {total}"):
            continue
        for c, v in by.items():
            if v["coverage"] < COVERAGE_FLOOR:
                fails.append(f"coverage {key} {c}")
            if not v["median_half_width"] <= LIMITS[c]:
                fails.append(f"width {key} {c}")
    return {"verdict": "GO" if not fails else "REJECTED", "failed_cells": fails}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = run(r29.load_pools())
    res["verdict"] = verdict(res)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res["verdict"]))


if __name__ == "__main__":
    main()
