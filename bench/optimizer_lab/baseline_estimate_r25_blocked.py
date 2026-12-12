"""Round 25, post hoc: the range of a holdout randomized within each user and pooled over users, on real users' sessions.

Development only (predictions are in the diary entry written before the run). On the public round-17 real-user sessions, compared per task: every user
with at least 10 qualifying sessions contributes the same number of sessions (drawn with replacement from the user's own), half of them with the cost
multiplied by (1 - s), s = 0.5, so the true saving is known, half as control. Two estimates of the saving: the ratio of the user-averaged arm means
(for total tokens or dollars) and the ratio of the pooled arm medians (the typical session). The error is the printed saving minus s in points; written
per row: the median error, the 5th and 95th percentiles and the 90th percentile of the absolute error (the "u" of (50 +- u)%). Columns: all sessions,
sessions of at least 6 tasks, sessions of at least 12 tasks. Only aggregates are written. Sizes above a user's own session count are resampled.

    python -m bench.optimizer_lab.baseline_estimate_r25_blocked --data <train.parquet> --out results/baseline-estimate-r25-blocked.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bench.optimizer_lab import baseline_estimate_r17 as r17
from bench.optimizer_lab import baseline_estimate_r25_pertask as pt
from bench.optimizer_lab.baseline_estimate_r25_pool import saving_error

SEED = 25032
DRAWS = 1000
TRUE_SAVING = 0.5
TOTALS = (60, 120, 240, 480, 960, 1920, 3840, 7680)
MIN_SESSIONS = 10
COLUMNS = (("all", 1), ("6_plus_tasks", 6), ("12_plus_tasks", 12))


def blocked_draw(rng: np.random.Generator, arrays: list, per_user: int, s: float = TRUE_SAVING) -> tuple[float, float]:
    """One holdout: per user, `per_user` sessions drawn with replacement, per_user // 2 treated (cost times 1 - s), the rest control.
    Returns (error of the ratio of user-averaged means, error of the ratio of pooled medians), in points."""
    t_means, c_means, t_all, c_all = [], [], [], []
    for a in arrays:
        y = a[rng.integers(0, len(a), per_user)]
        treated = rng.permutation(per_user) < per_user // 2
        t, c = (1.0 - s) * y[treated], y[~treated]
        t_means.append(t.mean()); c_means.append(c.mean()); t_all.append(t); c_all.append(c)
    mean_err = saving_error(float(np.mean(t_means)), float(np.mean(c_means)), s)
    med_err = saving_error(float(np.median(np.concatenate(t_all))), float(np.median(np.concatenate(c_all))), s)
    return mean_err, med_err


def _row(errs: np.ndarray) -> dict:
    return {"bias_median": float(np.median(errs)), "error_p5": float(np.percentile(errs, 5)), "error_p95": float(np.percentile(errs, 95)),
            "u_abs_error_p90": float(np.percentile(np.abs(errs), 90))}


def analyse(sessions: pd.DataFrame, seed: int = SEED, draws: int = DRAWS, totals: tuple = TOTALS, columns: tuple = COLUMNS) -> dict:
    rng = np.random.default_rng(seed)
    out = {"true_saving": TRUE_SAVING, "draws": draws, "totals": list(totals), "columns": {}}
    for name, lo in columns:
        sub = sessions[sessions["m"] >= lo]
        cnt = sub.groupby("user").size()
        users = sorted(cnt[cnt >= MIN_SESSIONS].index)
        arrays = [sub.loc[sub["user"] == u, "per_task"].values.astype(float) for u in users]
        col = {"users": len(users), "rows": {}}
        for total in totals:
            per_user = max(2, round(total / len(users)))
            draws_out = np.array([blocked_draw(rng, arrays, per_user) for _ in range(draws)])
            col["rows"][str(total)] = {"per_user": per_user, "total_sessions": per_user * len(users), "mean_based": _row(draws_out[:, 0]),
                                       "median_based": _row(draws_out[:, 1])}
        out["columns"][name] = col
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the round-17 rounds parquet (not in the repository)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    calls = pd.read_parquet(a.data, columns=r17.CALL_COLUMNS)
    d = analyse(pt.session_frame(r17.build_tasks(calls)))
    Path(a.out).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v["users"] for k, v in d["columns"].items()}))


if __name__ == "__main__":
    main()
