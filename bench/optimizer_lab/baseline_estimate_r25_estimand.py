"""Round 25, post hoc: does a median-based (typical session) estimand need fewer holdout sessions than the mean-based one on real users' sessions?

Descriptive and unregistered: the question came from reading the round-17 sessions-needed table again (a session's cost has a coefficient of variation of
about 4), nothing here is gated, and the numbers are leads. For every user of the public round-17 data with at least 40 sessions, sessions are drawn with
replacement from the user's own sessions and split at random into two equal-probability arms; the 90% half-width of the log ratio of the arms' means and
of the arms' medians is 1.645 times the standard deviation of that log ratio over the draws. Only aggregates over users are written.

    python -m bench.optimizer_lab.baseline_estimate_r25_estimand --data <train.parquet> --out results/baseline-estimate-r25-estimand.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bench.optimizer_lab import baseline_estimate_r17 as r17
from bench.optimizer_lab import baseline_estimate_r25 as m

SEED = 25028
DRAWS = 300
GRID = (24, 48, 96, 192, 384)
MIN_SESSIONS = 40
P_ASSIGN = 0.5
LOG_HALF_WIDTHS = (0.10, 0.20)


def half_widths(y: np.ndarray, n: int, rng: np.random.Generator, draws: int = DRAWS, p: float = P_ASSIGN) -> tuple[float, float]:
    """90% half-width of the log ratio of the treated to the control arm, for the mean and for the median, with n sessions drawn from `y`."""
    by_mean, by_median = [], []
    for _ in range(draws):
        yy = y[rng.integers(0, len(y), n)]
        treated = rng.random(n) < p
        if treated.sum() < 2 or (~treated).sum() < 2:
            continue
        by_mean.append(np.log(yy[treated].mean() / yy[~treated].mean()))
        by_median.append(np.log(np.median(yy[treated]) / np.median(yy[~treated])))
    return float(m.Z90 * np.std(by_mean)), float(m.Z90 * np.std(by_median))


def analyse(sessions: pd.DataFrame, seed: int = SEED, draws: int = DRAWS, grid: tuple = GRID) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    for _, g in sessions.groupby("user"):
        if len(g) < MIN_SESSIONS:
            continue
        y = g["total"].values.astype(float)
        row = {"sessions": len(g), "cv": float(y.std(ddof=1) / y.mean()), "sd_log": float(np.log(y).std(ddof=1))}
        for n in grid:
            row[f"mean_{n}"], row[f"median_{n}"] = half_widths(y, n, rng, draws)
        rows.append(row)
    df = pd.DataFrame(rows)
    out = {"users": int(len(df)), "sessions_per_user_median": float(df["sessions"].median()), "cv_median": float(df["cv"].median()),
           "sd_log_cost_median": float(df["sd_log"].median()), "by_sessions": {}, "sessions_for_log_half_width": {}}
    for n in grid:
        out["by_sessions"][str(n)] = {"half_width_mean_based_median_over_users": float(df[f"mean_{n}"].median()),
                                      "half_width_median_based_median_over_users": float(df[f"median_{n}"].median()),
                                      "share_of_users_under_0.20_mean_based": float((df[f"mean_{n}"] < 0.20).mean()),
                                      "share_of_users_under_0.20_median_based": float((df[f"median_{n}"] < 0.20).mean())}
    for h in LOG_HALF_WIDTHS:
        need = 4.0 * df["sd_log"] ** 2 * (m.Z90 / h) ** 2
        out["sessions_for_log_half_width"][f"{h:.2f}"] = {"median_over_users": float(np.ceil(need.median())), "p90_over_users": float(np.ceil(np.percentile(need, 90)))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the round-17 rounds parquet (not in the repository)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    calls = pd.read_parquet(a.data, columns=r17.CALL_COLUMNS)
    d = analyse(r17.session_table(r17.build_tasks(calls)))
    Path(a.out).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in d.items() if k != "by_sessions"}))


if __name__ == "__main__":
    main()
