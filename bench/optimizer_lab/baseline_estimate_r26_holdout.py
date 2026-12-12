"""Round 26: does the holdout estimator of ``carpool.saving_holdout`` give a range that holds on real users' costs?

Registered in the diary before the run (gates G1 and G2, predictions P1 to P3, one scoring run, no second interval type). On the public
round-17 real-user sessions (users with at least 10 qualifying sessions), the cost per task of a session is the cost of a drawn session of the
user. The product code is used as shipped: ``assign`` flips the coin of each session (so the arms are not exactly half and half) and
``estimate_saving`` returns the saving with its 90% range; sessions given to Carpool have their cost multiplied by 1 - s, so the true saving s is
known. s = 0.5 (the effect), s = 0 (A/A: the null and the placebo in one) and s = 0.05 (the near-zero case). Columns: all sessions and sessions
of 6 tasks or more. Per row: the share of ranges that contain the truth (coverage), the share whose lower end is above 0 (false savings when
s = 0), the share that exclude 0, the share whose upper end is below 0 (the wrong sign), the median half-width and the median error in points.
Only aggregates are written.

    python -m bench.optimizer_lab.baseline_estimate_r26_holdout --data <train.parquet> --out results/baseline-estimate-r26-holdout.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bench.optimizer_lab import baseline_estimate_r17 as r17
from bench.optimizer_lab import baseline_estimate_r25_pertask as pt
from carpool import saving_holdout as sh

SEED = 26001
DRAWS = 300
BOOT = 200
LEVEL = 0.90
TOTALS = (120, 480, 1920)
SAVINGS = (0.5, 0.0, 0.05)
MIN_SESSIONS = 10
COLUMNS = (("all", 1), ("6_plus_tasks", 6))
GATED_TOTALS = (480, 1920)
COVERAGE_FLOOR = 0.85
FALSE_SAVINGS_CEILING = 0.10


def draw_records(rng: np.random.Generator, users: list, per_user: int, s: float, salt: str) -> list:
    """`per_user` sessions per user drawn with replacement; the coin of ``assign`` decides the arm; Carpool sessions cost (1 - s) times as much."""
    recs = []
    for name, per_task, m in users:
        for k, i in enumerate(rng.integers(0, len(per_task), per_user)):
            carpool = sh.assign(salt, f"{name}:{k}")
            total = float(per_task[i]) * int(m[i]) * ((1.0 - s) if carpool else 1.0)
            recs.append(sh.record("carpool" if carpool else "solo", int(m[i]), uncached=total, user=name))
    return recs


def one_draw(rng: np.random.Generator, users: list, per_user: int, s: float) -> tuple | None:
    """(saving, low, high) in percent for one holdout, or None when no user has a session in each arm."""
    salt = str(int(rng.integers(0, 2 ** 62)))
    recs = draw_records(rng, users, per_user, s, salt)
    try:
        r = sh.estimate_saving(recs, "total", LEVEL, BOOT, int(rng.integers(0, 2 ** 31)), method="bootstrap")
    except ValueError:
        return None
    return r["saving_pct"], r["low_pct"], r["high_pct"]


def summarise(res: np.ndarray, s: float, refused: int) -> dict:
    """Coverage, false savings and widths over the draws (rows of saving, low, high)."""
    truth = 100.0 * s
    sav, lo, hi = res[:, 0], res[:, 1], res[:, 2]
    return {"draws_used": int(len(res)), "refused": refused, "coverage": float(np.mean((lo <= truth) & (truth <= hi))),
            "lower_above_zero": float(np.mean(lo > 0)), "excludes_zero": float(np.mean((lo > 0) | (hi < 0))),
            "upper_below_zero": float(np.mean(hi < 0)), "median_half_width": float(np.median((hi - lo) / 2.0)),
            "median_error": float(np.median(sav - truth))}


def analyse(sessions: pd.DataFrame, seed: int = SEED, draws: int = DRAWS, totals: tuple = TOTALS, savings: tuple = SAVINGS,
            columns: tuple = COLUMNS) -> dict:
    rng = np.random.default_rng(seed)
    out = {"level": LEVEL, "draws": draws, "bootstrap": BOOT, "totals": list(totals), "savings": list(savings), "columns": {}}
    for name, lo in columns:
        sub = sessions[sessions["m"] >= lo]
        cnt = sub.groupby("user").size()
        keep = sorted(cnt[cnt >= MIN_SESSIONS].index)
        users = [(f"u{j}", sub.loc[sub["user"] == u, "per_task"].values.astype(float), sub.loc[sub["user"] == u, "m"].values.astype(int))
                 for j, u in enumerate(keep)]
        col = {"users": len(users), "rows": {}}
        for total in totals:
            per_user = max(2, round(total / len(users)))
            for s in savings:
                got = [one_draw(rng, users, per_user, s) for _ in range(draws)]
                ok = np.array([g for g in got if g is not None])
                col["rows"][f"{total}|{s}"] = {"per_user": per_user, "total_sessions": per_user * len(users),
                                               **summarise(ok, s, draws - len(ok))}
        out["columns"][name] = col
    return out


def verdict(res: dict) -> dict:
    """Gates of the diary entry: G1 coverage at s = 0.5 and G2 false savings at s = 0, in each column at each gated total."""
    fails = []
    for name, col in res["columns"].items():
        for total in GATED_TOTALS:
            if col["rows"][f"{total}|0.5"]["coverage"] < COVERAGE_FLOOR:
                fails.append(f"G1 {name} {total}")
            if col["rows"][f"{total}|0.0"]["lower_above_zero"] > FALSE_SAVINGS_CEILING:
                fails.append(f"G2 {name} {total}")
    return {"verdict": "SUPPORTED" if not fails else "NOT SUPPORTED", "failed_cells": fails}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the round-17 rounds parquet (not in the repository)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    calls = pd.read_parquet(a.data, columns=r17.CALL_COLUMNS)
    d = analyse(pt.session_frame(r17.build_tasks(calls)))
    d.update(verdict(d))
    Path(a.out).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": d["verdict"], "failed": d["failed_cells"]}))


if __name__ == "__main__":
    main()
