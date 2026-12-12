"""Round 18 of the baseline estimate: how noisy is one run of one task on mixed tasks, and what does knowing the call count remove?

Registered in addendum S of PLAN-baseline-estimate.md before this file existed. Offline: no model call, no spend. Nothing is fitted.

    python3 -m bench.optimizer_lab.baseline_estimate_r18 --runs <percall/end_to_end_runs.csv> --out <result.json>

Input is the public HarnessTax run table (CC BY 4.0): one row per run of a benchmark task by a harness and a model, three replicates for
SWE-bench Lite and Terminal-Bench 2.0 tasks. Output is aggregates only: no task id is written.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20264282
CLAUDE = ("opus48", "opus55", "sonnet", "haiku", "fable")
OTHER = ("sol", "luna", "kimi")
BENCHMARKS = ("swe", "tb2")
HARNESS = "cc"
M_GRID = (1, 3, 6, 12)
S_DRAWS = 2000
S1_LIMIT, S2_LIMIT, S2_RATIO, S3_RATIO, S4_SD, S6_LIMIT, S5_BAND = 0.20, 0.10, 0.85, 0.5, 1.0, 0.10, 0.20
COLUMNS = ["benchmark", "harness", "model", "task", "replicate", "included", "cost_usd", "calls", "uncached_input", "cache_write", "cache_read", "output"]
QUANT = ("total", "unc", "cr", "out", "calls", "usd_fix", "recorded")


def usd_of(unc, cr, out):
    return 4e-6 * (1.25 * unc + 0.05 * cr + 5.0 * out)


def load(runs: pd.DataFrame) -> pd.DataFrame:
    d = runs[runs["included"] == 1].copy()
    d["unc"] = d["uncached_input"] + d["cache_write"]
    d["cr"], d["out"] = d["cache_read"], d["output"]
    d["total"] = d["unc"] + d["cr"] + d["out"]
    d["usd_fix"] = usd_of(d["unc"], d["cr"], d["out"])
    d["recorded"] = d["cost_usd"]
    return d[(d["total"] > 0) & (d["calls"] > 0)]


def three_run_cells(d: pd.DataFrame) -> dict:
    """Cells (benchmark, harness, model, task) with exactly the replicates 1, 2 and 3: arrays of shape (cells, 3) per quantity, plus the keys."""
    d = d[d["benchmark"].isin(BENCHMARKS)].sort_values(["benchmark", "harness", "model", "task", "replicate"], kind="mergesort")
    keys = ["benchmark", "harness", "model", "task"]
    g = d.groupby(keys, sort=False)
    ok = g["replicate"].apply(lambda s: list(s) == [1, 2, 3])
    keep = ok[ok].index
    d = d.set_index(keys).loc[keep].reset_index()
    n = len(d) // 3
    out = {q: d[q].values.astype(float).reshape(n, 3) for q in QUANT}
    out["benchmark"] = d["benchmark"].to_numpy(dtype=object).reshape(n, 3)[:, 0]
    out["model"] = d["model"].to_numpy(dtype=object).reshape(n, 3)[:, 0]
    out["harness"] = d["harness"].to_numpy(dtype=object).reshape(n, 3)[:, 0]
    out["task"] = d["task"].to_numpy(dtype=object).reshape(n, 3)[:, 0]
    return out


def subset(cells: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in cells.items()}


def loo_mean(y: np.ndarray) -> np.ndarray:
    return (y.sum(1, keepdims=True) - y) / 2.0


def loo_error(y: np.ndarray) -> np.ndarray:
    """|y - mean of the other two runs of the cell| / y, one value per run with y > 0."""
    e = (np.abs(y - loo_mean(y)) / np.where(y > 0, y, np.nan)).ravel()
    return e[~np.isnan(e)]


def pair_share(y: np.ndarray, ratio: float) -> float:
    """Share of ordered pairs of runs of one cell where the second is at most `ratio` times the first."""
    hits, tot = 0, 0
    for i in range(3):
        for j in range(3):
            if i != j:
                hits += int((y[:, j] <= ratio * y[:, i]).sum())
                tot += len(y)
    return hits / tot


def structural_error(y: np.ndarray, k: np.ndarray) -> np.ndarray:
    """k x the mean over the other two runs of (y / k), against y: the error if the run's own call count were known."""
    per = y / k
    pred = k * loo_mean(per)
    e = (np.abs(y - pred) / np.where(y > 0, y, np.nan)).ravel()
    return e[~np.isnan(e)]


def within_r2(y: np.ndarray, k: np.ndarray) -> float:
    """Share of the within-cell variance of log y explained by the within-cell variation of log k, pooled over cells."""
    ly, lk = np.log(y), np.log(k)
    ly, lk = ly - ly.mean(1, keepdims=True), lk - lk.mean(1, keepdims=True)
    sxy, sxx, syy = float((lk * ly).sum()), float((lk * lk).sum()), float((ly * ly).sum())
    return float(sxy * sxy / (sxx * syy)) if sxx > 0 and syy > 0 else 0.0


def icc(y: np.ndarray) -> float:
    """One-way ICC(1) of log y over cells of three runs: (MSB - MSW) / (MSB + 2 MSW)."""
    ly = np.log(y)
    n, k = ly.shape
    grand = ly.mean()
    msb = k * float(((ly.mean(1) - grand) ** 2).sum()) / (n - 1)
    msw = float(((ly - ly.mean(1, keepdims=True)) ** 2).sum()) / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw))


def q(x, p):
    return float(np.percentile(x, p))


def noise_block(cells: dict) -> dict:
    """S1 to S5 for one set of cells."""
    n = len(cells["total"])
    if n < 4:
        return {"cells": int(n)}
    s1 = {name: {"median": float(np.median(e)), "p90": q(e, 90)} for name in QUANT for e in [loo_error(cells[name])]}
    s2 = {"at_0.85": pair_share(cells["total"], S2_RATIO), "at_0.95": pair_share(cells["total"], 0.95)}
    s3 = {name: {"median": float(np.median(e)), "p90": q(e, 90)} for name in ("total", "unc", "cr", "usd_fix")
          for e in [structural_error(cells[name], cells["calls"])]}
    lt = np.log(cells["total"]).mean(1)
    k = cells["calls"]
    within_cv = k.std(1, ddof=1) / k.mean(1)
    near = (np.abs(k - k.mean(1, keepdims=True)) / k.mean(1, keepdims=True) <= S5_BAND).all(1)
    return {"cells": int(n), "S1": s1, "S2": s2, "S3": s3, "S3_within_r2_calls": within_r2(cells["total"], k),
            "S3_ratio_to_S1": s3["total"]["median"] / s1["total"]["median"],
            "S4": {"sd_cell_mean_log_total": float(lt.std(ddof=1)), "icc": icc(cells["total"])},
            "S5": {"share_cells_calls_within_20pct": float(near.mean()), "median_within_cell_cv_calls": float(np.median(within_cv))}}


def sessions(cells: dict, rng: np.random.Generator, m_grid=M_GRID, draws: int = S_DRAWS) -> dict:
    """S6: error of the sum of m runs (one drawn per cell) against the sum of those runs' leave-one-out means, within one model."""
    y = cells["total"]
    mean_other = loo_mean(y)
    models = sorted(set(cells["model"]))
    out = {}
    for m in m_grid:
        errs = []
        for _ in range(draws):
            mod = models[int(rng.integers(len(models)))]
            ix = np.flatnonzero(cells["model"] == mod)
            if len(ix) < m:
                continue
            pick = rng.choice(ix, size=m, replace=False)
            rep = rng.integers(0, 3, size=m)
            obs = y[pick, rep]
            errs.append(abs(obs.sum() - mean_other[pick, rep].sum()) / obs.sum())
        out[str(m)] = {"median": float(np.median(errs)), "p90": q(errs, 90), "draws": len(errs)}
    return out


def smallest_m_within(s6: dict, limit: float = S6_LIMIT):
    """The smallest m of the grid whose median session error is at most `limit` (None if there is none)."""
    ok = [m for m in M_GRID if s6[str(m)]["median"] <= limit]
    return min(ok) if ok else None


def verdicts(primary: dict) -> dict:
    s1, s2, s3, s4 = primary["S1"]["total"]["median"], primary["S2"]["at_0.85"], primary["S3_ratio_to_S1"], primary["S4"]["sd_cell_mean_log_total"]
    return {"S1": bool(s1 >= S1_LIMIT), "S2": bool(s2 >= S2_LIMIT), "S3": bool(s3 <= S3_RATIO), "S4": bool(s4 >= S4_SD)}


def score(runs: pd.DataFrame, draws: int = S_DRAWS) -> dict:
    d = load(runs)
    allc = three_run_cells(d)
    is_cc, is_claude = allc["harness"] == HARNESS, np.isin(allc["model"], CLAUDE)
    primary = subset(allc, is_cc & is_claude)
    res = {"data": {"runs_included": int(len(d)), "cells_three_runs": int(len(allc["total"])), "primary_cells": int(len(primary["total"])),
                    "primary_tasks": int(len(set(primary["task"]))), "primary_models": sorted(set(primary["model"])),
                    "primary_by_benchmark": {b: int((primary["benchmark"] == b).sum()) for b in BENCHMARKS}},
           "primary": noise_block(primary)}
    res["verdicts"] = verdicts(res["primary"])
    res["by_benchmark"] = {b: noise_block(subset(primary, primary["benchmark"] == b)) for b in BENCHMARKS}
    res["by_model"] = {mo: noise_block(subset(primary, primary["model"] == mo)) for mo in CLAUDE}
    res["secondary"] = {"pi_claude": noise_block(subset(allc, (allc["harness"] == "pi") & is_claude)),
                        "codex_claude": noise_block(subset(allc, (allc["harness"] == "codex") & is_claude)),
                        "cc_other_models": noise_block(subset(allc, is_cc & np.isin(allc["model"], OTHER)))}
    res["S6_sessions"] = sessions(primary, np.random.default_rng(SEED), draws=draws)
    res["S6_smallest_m_within_0.10"] = smallest_m_within(res["S6_sessions"])
    res["registered"] = {"seed": SEED, "draws": draws, "m_grid": list(M_GRID)}
    return res


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=S_DRAWS)
    a = ap.parse_args(argv)
    res = _clean(score(pd.read_csv(a.runs, usecols=COLUMNS, low_memory=False), draws=a.draws))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("data", "verdicts", "S6_smallest_m_within_0.10")}, indent=1))


if __name__ == "__main__":
    main()
