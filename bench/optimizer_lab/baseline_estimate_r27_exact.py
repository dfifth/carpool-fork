"""Round 27: a range from a randomization test for the holdout estimator, on real users' costs (gated in the diary before the run).

Round 26 showed that the percentile-bootstrap range of ``carpool.saving_holdout`` undercovers for all sessions of real users. The range of
``estimate_saving(method="randomization")`` inverts a randomization test (exact for any cost distribution when the saving is the same fraction in
every session). Same real users, savings, totals and columns as round 26; the product code as shipped; 300 draws per row; 99 permutations.
Gates: G1 coverage at s = 0.5 at least 85%, G2 false savings at s = 0 at most 10%, G3 median half-width at s = 0.5 at most 1.3 times the item-14
simulated 90th percentile of the absolute error of the same cell, in the four cells (all sessions and 6+ tasks, 480 and 1,920 sessions).
Reported, not gated: 120 sessions, s = 0.05, and a stress case where the saving varies from session to session (each Carpool session costs
(1 - s) x exp(N(-spread^2 / 2, spread^2)) times what it would have cost, mean 1 - s), for both the bootstrap and the randomization range.

    python -m bench.optimizer_lab.baseline_estimate_r27_exact --data <train.parquet> --out results/baseline-estimate-r27-exact.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bench.optimizer_lab import baseline_estimate_r17 as r17
from bench.optimizer_lab import baseline_estimate_r25_pertask as pt
from bench.optimizer_lab import baseline_estimate_r26_holdout as r26
from carpool import saving_holdout as sh

SEED = 27001
DRAWS = 300
PERMS = 99
BOOT = 200
LEVEL = 0.90
TOTALS = (120, 480, 1920)
SAVINGS = (0.5, 0.0, 0.05)
STRESS_TOTALS = (480, 1920)
STRESS_SPREAD = 0.5
MIN_SESSIONS = 10
COLUMNS = (("all", 1), ("6_plus_tasks", 6))
GATED_TOTALS = (480, 1920)
COVERAGE_FLOOR = 0.85
FALSE_SAVINGS_CEILING = 0.10
WIDTH_FACTOR = 1.3
REFERENCE = Path(__file__).resolve().parent / "results" / "baseline-estimate-r25-blocked.json"


def reference_u(path: Path = REFERENCE) -> dict:
    """Item 14's simulated 90th percentile of the absolute error (mean-based, true saving 50%) per column and total."""
    d = json.loads(Path(path).read_text())
    return {(c, int(t)): v["mean_based"]["u_abs_error_p90"] for c, col in d["columns"].items() for t, v in col["rows"].items()}


def draw_records(rng: np.random.Generator, users: list, per_user: int, s: float, salt: str, spread: float = 0.0) -> list:
    """Like round 26, with an optional per-session spread of the saving (spread = 0: the same fraction in every session)."""
    recs = []
    for name, per_task, m in users:
        for k, i in enumerate(rng.integers(0, len(per_task), per_user)):
            carpool = sh.assign(salt, f"{name}:{k}")
            factor = 1.0
            if carpool:
                factor = (1.0 - s) * (float(np.exp(rng.normal(-spread ** 2 / 2.0, spread))) if spread > 0 else 1.0)
            total = float(per_task[i]) * int(m[i]) * factor
            recs.append(sh.record("carpool" if carpool else "solo", int(m[i]), uncached=total, user=name))
    return recs


def one_draw(rng: np.random.Generator, users: list, per_user: int, s: float, method: str, spread: float = 0.0) -> tuple | None:
    """(saving, low, high) in percent for one holdout, or None when no user has a session in each arm."""
    salt = str(int(rng.integers(0, 2 ** 62)))
    recs = draw_records(rng, users, per_user, s, salt, spread)
    try:
        r = sh.estimate_saving(recs, "total", LEVEL, PERMS if method == "randomization" else BOOT, int(rng.integers(0, 2 ** 31)), method=method)
    except ValueError:
        return None
    return r["saving_pct"], r["low_pct"], r["high_pct"]


def _rows(rng, users: list, per_user: int, s: float, method: str, spread: float) -> dict:
    got = [one_draw(rng, users, per_user, s, method, spread) for _ in range(DRAWS)]
    ok = np.array([g for g in got if g is not None])
    return {"per_user": per_user, "total_sessions": per_user * len(users), **r26.summarise(ok, s, DRAWS - len(ok))}


def analyse(sessions: pd.DataFrame, seed: int = SEED, totals: tuple = TOTALS, savings: tuple = SAVINGS, columns: tuple = COLUMNS,
            stress_totals: tuple = STRESS_TOTALS) -> dict:
    rng = np.random.default_rng(seed)
    out = {"level": LEVEL, "draws": DRAWS, "permutations": PERMS, "bootstrap": BOOT, "totals": list(totals), "savings": list(savings),
           "stress_spread": STRESS_SPREAD, "columns": {}}
    for name, lo in columns:
        sub = sessions[sessions["m"] >= lo]
        cnt = sub.groupby("user").size()
        keep = sorted(cnt[cnt >= MIN_SESSIONS].index)
        users = [(f"u{j}", sub.loc[sub["user"] == u, "per_task"].values.astype(float), sub.loc[sub["user"] == u, "m"].values.astype(int))
                 for j, u in enumerate(keep)]
        col = {"users": len(users), "rows": {}, "stress": {}}
        for total in totals:
            per_user = max(2, round(total / len(users)))
            for s in savings:
                col["rows"][f"{total}|{s}"] = _rows(rng, users, per_user, s, "randomization", 0.0)
        for total in stress_totals:
            per_user = max(2, round(total / len(users)))
            for method in sh.METHODS:
                col["stress"][f"{method}|{total}"] = _rows(rng, users, per_user, 0.5, method, STRESS_SPREAD)
        out["columns"][name] = col
    return out


def verdict(res: dict, ref: dict) -> dict:
    """G1, G2 and G3 of the diary entry, in each column at each gated total. ``ref``: reference_u()."""
    fails = []
    for name, col in res["columns"].items():
        for total in GATED_TOTALS:
            if col["rows"][f"{total}|0.5"]["coverage"] < COVERAGE_FLOOR:
                fails.append(f"G1 {name} {total}")
            if col["rows"][f"{total}|0.0"]["lower_above_zero"] > FALSE_SAVINGS_CEILING:
                fails.append(f"G2 {name} {total}")
            if col["rows"][f"{total}|0.5"]["median_half_width"] > WIDTH_FACTOR * ref[(name, total)]:
                fails.append(f"G3 {name} {total}")
    return {"verdict": "SUPPORTED" if not fails else "NOT SUPPORTED", "failed_cells": fails}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the round-17 rounds parquet (not in the repository)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    calls = pd.read_parquet(a.data, columns=r17.CALL_COLUMNS)
    d = analyse(pt.session_frame(r17.build_tasks(calls)))
    d.update(verdict(d, reference_u()))
    Path(a.out).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": d["verdict"], "failed": d["failed_cells"]}))


if __name__ == "__main__":
    main()
