"""Round 25, post hoc: how far does adding public sessions to a holdout go?

Development only, unregistered as a gate (predictions are in the diary entry written before the run). On the public round-17 real-user sessions, compared
per task (item 12 of the findings), a focal user's own sessions form the treated arm with the cost multiplied by (1 - s), s = 0.5, so the true saving is
known. The control arm is
  * the user's own other sessions (resampled), or
  * sessions pooled from all other users, 10 to 3,000 of them drawn without replacement, or all of them (the real pool, about 5,000 sessions: sizes above
    it would be resampling and are not used), or
  * all other users' sessions with the user's task-count mix imposed (post-stratified on four task-count bins).
The estimate is 1 - mean(treated) / mean(control); the error is the estimate minus s in points. Written per cell, over users with at least 40 sessions:
the median over users of the mean error (the part that does not average away), the median over users of the standard deviation over draws, and the
90th percentile of the absolute error over all users and draws (the half-width a 90% claim would need). Also the half-width of a randomized holdout over
the whole pool (the population average, not any one user), at 96 to 6,144 sessions. Only aggregates over users are written.

    python -m bench.optimizer_lab.baseline_estimate_r25_pool --data <train.parquet> --out results/baseline-estimate-r25-pool.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from bench.optimizer_lab import baseline_estimate_r17 as r17
from bench.optimizer_lab import baseline_estimate_r25_estimand as est
from bench.optimizer_lab import baseline_estimate_r25_pertask as pt

SEED = 25031
DRAWS = 200
TRUE_SAVING = 0.5
OWN_SIZES = (24, 96, 384)
CONTROL_SIZES = (10, 30, 100, 300, 1000, 3000)
OWN_CONTROL_LARGE = 10000
MIN_SESSIONS = 40
LENGTH_BINS = ((1, 1), (2, 3), (4, 9), (10, 10 ** 9))
POOLED_GRID = (96, 384, 1536, 6144)


def length_bin(m: np.ndarray) -> np.ndarray:
    """Index of the task-count bin of each session."""
    m = np.asarray(m)
    out = np.full(len(m), len(LENGTH_BINS) - 1, dtype=int)
    for k, (lo, hi) in enumerate(LENGTH_BINS):
        out[(m >= lo) & (m <= hi)] = k
    return out


def saving_error(treated_mean: float, control_mean: float, s: float = TRUE_SAVING) -> float:
    """Error, in points, of the printed saving 1 - treated / control against the true saving s."""
    return 100.0 * ((1.0 - treated_mean / control_mean) - s)


def poststratified_mean(pool: np.ndarray, pool_bin: np.ndarray, shares: np.ndarray) -> float:
    """Mean of the pool with the bin shares of the treated arm; a bin with no pool session is dropped and the shares are renormalised."""
    num = den = 0.0
    for b, sh in enumerate(shares):
        sel = pool_bin == b
        if sh > 0 and sel.any():
            num += sh * float(pool[sel].mean())
            den += sh
    return num / den


def draw_errors(rng: np.random.Generator, own: np.ndarray, own_bin: np.ndarray, pool: np.ndarray, pool_bin: np.ndarray, n_t: int, control: str,
                size: int | None, draws: int, s: float = TRUE_SAVING) -> np.ndarray:
    """Errors over `draws` repetitions. control: 'own' (resampled from the user's sessions), 'pool' (size sessions without replacement, or all if None),
    'matched' (all of the pool, post-stratified on the task-count mix of the treated draw)."""
    out = np.empty(draws)
    for i in range(draws):
        idx = rng.integers(0, len(own), n_t)
        treated = (1.0 - s) * float(own[idx].mean())
        if control == "own":
            c = float(own[rng.integers(0, len(own), size)].mean())
        elif control == "pool":
            c = float(pool.mean()) if size is None else float(pool[rng.choice(len(pool), size, replace=False)].mean())
        else:
            shares = np.bincount(own_bin[idx], minlength=len(LENGTH_BINS)) / n_t
            c = poststratified_mean(pool, pool_bin, shares)
        out[i] = saving_error(treated, c, s)
    return out


def _summary(per_user: list) -> dict:
    e = np.concatenate(per_user)
    return {"bias_median_over_users": float(np.median([x.mean() for x in per_user])), "sd_median_over_users": float(np.median([x.std() for x in per_user])),
            "abs_error_p90": float(np.percentile(np.abs(e), 90))}


def analyse(sessions: pd.DataFrame, seed: int = SEED, draws: int = DRAWS, own_sizes: tuple = OWN_SIZES, control_sizes: tuple = CONTROL_SIZES,
            pooled_grid: tuple = POOLED_GRID) -> dict:
    rng = np.random.default_rng(seed)
    sessions = sessions.copy()
    sessions["bin"] = length_bin(sessions["m"].values)
    counts = sessions.groupby("user")["user"].transform("size")
    focal = sorted(sessions.loc[counts >= MIN_SESSIONS, "user"].unique())
    out = {"true_saving": TRUE_SAVING, "users": len(focal), "own_sizes": list(own_sizes), "control_sizes": list(control_sizes),
           "pool_sessions_all_users": int(len(sessions)), "own_control": {}, "pooled_control": {}, "pooled_control_matched_on_task_count": {},
           "population_holdout": {}}
    for n_t in own_sizes:
        oc = {str(k): [] for k in control_sizes + (OWN_CONTROL_LARGE,)}
        pc = {str(k): [] for k in control_sizes + ("all",)}
        mm = []
        for u in focal:
            g, other = sessions[sessions["user"] == u], sessions[sessions["user"] != u]
            own, own_bin = g["per_task"].values.astype(float), g["bin"].values
            pool, pool_bin = other["per_task"].values.astype(float), other["bin"].values
            for k in control_sizes + (OWN_CONTROL_LARGE,):
                oc[str(k)].append(draw_errors(rng, own, own_bin, pool, pool_bin, n_t, "own", k, draws))
            for k in control_sizes:
                pc[str(k)].append(draw_errors(rng, own, own_bin, pool, pool_bin, n_t, "pool", min(k, len(pool)), draws))
            pc["all"].append(draw_errors(rng, own, own_bin, pool, pool_bin, n_t, "pool", None, draws))
            mm.append(draw_errors(rng, own, own_bin, pool, pool_bin, n_t, "matched", None, draws))
        out["own_control"][str(n_t)] = {k: _summary(v) for k, v in oc.items()}
        out["pooled_control"][str(n_t)] = {k: _summary(v) for k, v in pc.items()}
        out["pooled_control_matched_on_task_count"][str(n_t)] = _summary(mm)
    y = sessions["per_task"].values.astype(float)
    for n in pooled_grid:
        hm, hd = est.half_widths(y, n, rng, draws)
        out["population_holdout"][str(n)] = {"mean_based": hm, "median_based": hd, "mean_based_times_sqrt_n": hm * math.sqrt(n),
                                             "saving_range_points_mean_based": list(pt.saving_range(hm))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the round-17 rounds parquet (not in the repository)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    calls = pd.read_parquet(a.data, columns=r17.CALL_COLUMNS)
    d = analyse(pt.session_frame(r17.build_tasks(calls)))
    Path(a.out).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"users": d["users"], "pool_sessions_all_users": d["pool_sessions_all_users"]}))


if __name__ == "__main__":
    main()
