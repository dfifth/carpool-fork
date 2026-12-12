"""Round 25, post hoc: does dividing a session's cost by its task count narrow a holdout's range on real users' sessions?

Descriptive and unregistered: the question came from a user's challenge that the range of the estimand check (round 25 post hoc, item 11) ignores
everything known about a session before it starts. The task count of a session is known beforehand and, in a holdout of the same work, is the same
in both arms, so the comparison can be made per task. Nothing here is gated, the choice was made after seeing the wide ranges, and the numbers are leads.

On the public round-17 data (raw rows stay outside the repository; only aggregates over users are written):
  * the within-user standard deviation of the log cost of a session, of a task (total / task count) and of the cost adjusted for the pooled slope on
    the task count;
  * the same standard deviation among sessions of at least 1, 3, 6 and 12 tasks (users with at least 10 such sessions);
  * the 90% half-width of the log ratio of two randomly assigned arms (mean and median based, median over users) for the cost of a session and of a task,
    users with at least 40 sessions, and for the cost of a task among sessions of at least 6 and 12 tasks, users with at least 20 such sessions;
  * what a half-width means for a true saving s: the range of the printed saving is [1 - (1 - s) e^h, 1 - (1 - s) e^-h].

    python -m bench.optimizer_lab.baseline_estimate_r25_pertask --data <train.parquet> --out results/baseline-estimate-r25-pertask.json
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

SEED = 25029
DRAWS = 300
GRID = (24, 48, 96, 192, 384, 768, 1536, 3072, 6144, 12288)
GRID_LONG = GRID
MIN_SESSIONS = 40
MIN_SESSIONS_LONG = 20
MIN_SESSIONS_SD = 10
LENGTHS = (1, 3, 6, 12)
LONG_LENGTHS = (6, 12)
TRUE_SAVING = 0.5


def session_frame(tasks: pd.DataFrame) -> pd.DataFrame:
    """One row per session: total cost, task count and cost per task (sessions with a positive total only)."""
    s = tasks.groupby(["user", "session_id"]).agg(total=("total", "sum"), m=("task", "size")).reset_index()
    s = s[s["total"] > 0].copy()
    s["per_task"] = s["total"] / s["m"]
    return s


def _users_with(df: pd.DataFrame, minimum: int) -> pd.DataFrame:
    n = df.groupby("user")["user"].transform("size")
    return df[n >= minimum]


def within_user_sd(df: pd.DataFrame, col: str) -> float:
    """Pooled within-user standard deviation of log(col): sqrt(sum of squared deviations from each user's mean / (rows - users))."""
    l = np.log(df[col].astype(float))
    d = l - l.groupby(df["user"]).transform("mean")
    return float(math.sqrt((d ** 2).sum() / (len(df) - df["user"].nunique())))


def pooled_slope(df: pd.DataFrame) -> float:
    """Within-user slope of log total on log task count."""
    ly, lm = np.log(df["total"].astype(float)), np.log(df["m"].astype(float))
    dy, dm = ly - ly.groupby(df["user"]).transform("mean"), lm - lm.groupby(df["user"]).transform("mean")
    return float((dy * dm).sum() / (dm ** 2).sum())


def adjusted_cost(df: pd.DataFrame) -> pd.Series:
    slope = pooled_slope(df)
    lm = np.log(df["m"].astype(float))
    return pd.Series(np.exp(np.log(df["total"].astype(float)) - slope * (lm - lm.groupby(df["user"]).transform("mean"))), index=df.index)


def saving_range(h: float, s: float = TRUE_SAVING) -> tuple[float, float]:
    """Points below and above the true saving s that a log half-width h of the cost ratio allows: (-, +)."""
    return 100.0 * (-(1 - s) * (math.exp(h) - 1)), 100.0 * ((1 - s) * (1 - math.exp(-h)))


def user_half_widths(df: pd.DataFrame, col: str, minimum: int, grid: tuple, rng: np.random.Generator, draws: int) -> dict:
    rows = []
    for _, g in df.groupby("user"):
        if len(g) < minimum:
            continue
        y = g[col].values.astype(float)
        row = {}
        for n in grid:
            row[f"mean_{n}"], row[f"median_{n}"] = est.half_widths(y, n, rng, draws)
        rows.append(row)
    t = pd.DataFrame(rows)
    out = {"users": int(len(t))}
    for n in grid:
        hm, hd = float(t[f"mean_{n}"].median()), float(t[f"median_{n}"].median())
        out[str(n)] = {"mean_based": hm, "median_based": hd,
                       "saving_range_points_mean_based": list(saving_range(hm)), "saving_range_points_median_based": list(saving_range(hd))}
    return out


def analyse(sessions: pd.DataFrame, seed: int = SEED, draws: int = DRAWS) -> dict:
    rng = np.random.default_rng(seed)
    big = _users_with(sessions, MIN_SESSIONS).copy()
    big["adjusted"] = adjusted_cost(big)
    out = {"true_saving_used_for_ranges": TRUE_SAVING, "users_at_least_40_sessions": int(big["user"].nunique()),
           "tasks_per_session": {"median": float(big["m"].median()), "p90": float(big["m"].quantile(0.9))},
           "slope_log_cost_on_log_tasks": pooled_slope(big),
           "within_user_sd_log": {"session_total": within_user_sd(big, "total"), "per_task": within_user_sd(big, "per_task"),
                                  "adjusted_for_tasks": within_user_sd(big, "adjusted")},
           "within_user_sd_log_per_task_by_min_tasks": {}, "half_width": {}, "half_width_long_sessions": {}}
    for lo in LENGTHS:
        sub = _users_with(sessions[sessions["m"] >= lo], MIN_SESSIONS_SD)
        out["within_user_sd_log_per_task_by_min_tasks"][str(lo)] = {"users": int(sub["user"].nunique()), "sessions": int(len(sub)),
                                                                    "sd": within_user_sd(sub, "per_task")}
    out["half_width"]["session_total"] = user_half_widths(big, "total", MIN_SESSIONS, GRID, rng, draws)
    out["half_width"]["per_task"] = user_half_widths(big, "per_task", MIN_SESSIONS, GRID, rng, draws)
    for lo in LONG_LENGTHS:
        out["half_width_long_sessions"][str(lo)] = user_half_widths(sessions[sessions["m"] >= lo], "per_task", MIN_SESSIONS_LONG, GRID_LONG, rng, draws)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the round-17 rounds parquet (not in the repository)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    calls = pd.read_parquet(a.data, columns=r17.CALL_COLUMNS)
    d = analyse(session_frame(r17.build_tasks(calls)))
    Path(a.out).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in d.items() if k not in ("half_width", "half_width_long_sessions")}))


if __name__ == "__main__":
    main()
