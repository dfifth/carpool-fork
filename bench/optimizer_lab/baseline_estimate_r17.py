"""Round 17 of the baseline estimate: real-user spread on the sealed TraceLab users.

Registered in addendum R of PLAN-baseline-estimate.md before this file existed. Offline: no model call, no spend.

    python3 -I -m bench.optimizer_lab.baseline_estimate_r17 --calls <rounds/train.parquet> --out <result.json>

Three claims (see the plan): R1 the fixture's constant call level does not carry to real work; R2 a per-task baseline from the user's own
history or task-start signals (zero model calls); R3 the round-5 randomized holdout at the real spread, with a known effect injected.
Input is the public TraceLab call table (CC BY 4.0), Claude Code rows. Output is aggregates only: no user or session id is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from bench.optimizer_lab import baseline_estimate as be
from bench.optimizer_lab import baseline_estimate_r5 as r5

SEED = 20264281
MIN_HISTORY = 5                      # the first five tasks of a user are not scored
RIDGE = 1.0
CONF = 0.90
GRID_N = (12, 24, 48, 96, 192, 384)
EFFECTS = (0.0, 0.10, 0.25)
P_ASSIGN = 0.5
DRAWS = 1000
MIN_USER_SESSIONS = 40
MIN_USER_TASKS = 30
Q = ("total", "usd")
D_SHOW = {"D10": 0.10, "D20": 0.20}
# claim R1
R1_CV, R1_MED_LO, R1_MED_HI, R1_P90 = 0.5, 1, 5, 8
# claim R2
R2A_LIMIT, R2B_RATIO, R2B_SHARE, R2C_LO, R2C_HI, R2D_HALF, R2E_LIMIT, R2E_MIN_TASKS = 0.25, 0.80, 0.60, 0.85, 0.95, 1.25, 0.25, 5
# claim R3 (the thresholds of round 5, claim H)
R3A_COVER, R3A_CELL, R3A_MIN_OK = r5.H1_COVER, r5.H1_CELL_MIN, r5.H1_CELL_MIN_OK
R3B_FALSE, R3B_USER = r5.H2_FALSE, r5.H2_SET_MAX
R3C_TOL, R3C_SHARE = r5.H3_TOL, r5.H3_SHARE
USE_SHARE = 0.5

CALL_COLUMNS = ["provider", "user", "session_id", "round_index", "ingest_seq", "current_user_message_count", "current_user_message_chars",
                "input_tokens_total", "claude_uncached_input_tokens", "claude_cache_creation_input_tokens",
                "claude_cache_read_input_tokens", "output_tokens"]


# ----------------------------------------------------------------------------- data

def user_half(user: str) -> int:
    """0 = development, 1 = sealed, by the parity of the sha256 of the pseudonymous id."""
    return int(hashlib.sha256(str(user).encode()).hexdigest(), 16) % 2


def usd_of(unc, cr, out):
    return 4e-6 * (1.25 * unc + 0.05 * cr + 5.0 * out)


def build_tasks(calls: pd.DataFrame) -> pd.DataFrame:
    """One row per task (a call with a user message plus the calls after it), Claude Code rows only, zero-token tasks dropped."""
    d = calls[calls["provider"] == "claude"].copy()
    d = d.sort_values(["user", "session_id", "round_index"], kind="mergesort").reset_index(drop=True)
    d["task"] = (d["current_user_message_count"] > 0).astype(int).groupby([d["user"], d["session_id"]]).cumsum()
    d = d[d["task"] > 0]
    d["unc"] = d["claude_uncached_input_tokens"] + d["claude_cache_creation_input_tokens"]
    g = d.groupby(["user", "session_id", "task"], sort=False)
    t = g.agg(calls=("round_index", "size"), unc=("unc", "sum"), cr=("claude_cache_read_input_tokens", "sum"), out=("output_tokens", "sum"),
              first_in=("input_tokens_total", "first"), first_chars=("current_user_message_chars", "first"),
              sess_order=("ingest_seq", "min")).reset_index()
    t["total"] = t["unc"] + t["cr"] + t["out"]
    t = t[t["total"] > 0].copy()
    t["usd"] = usd_of(t["unc"], t["cr"], t["out"])
    t["half"] = t["user"].map(user_half)
    t = t.sort_values(["user", "sess_order", "session_id", "task"], kind="mergesort").reset_index(drop=True)
    t["idx"] = t.groupby("user").cumcount()
    return t


def add_history(t: pd.DataFrame) -> pd.DataFrame:
    """P0 and PC: the user's earlier median total tokens and calls (NaN until MIN_HISTORY earlier tasks). Plus session position features."""
    t = t.copy()
    p0, pc = np.full(len(t), np.nan), np.full(len(t), np.nan)
    for _, ix in t.groupby("user").indices.items():
        tot, cal = t["total"].values[ix], t["calls"].values[ix]
        for k in range(MIN_HISTORY, len(ix)):
            p0[ix[k]] = np.median(tot[:k])
            pc[ix[k]] = np.median(cal[:k])
    t["p0"], t["pc"] = p0, pc
    t["pos"] = t.groupby(["user", "session_id"]).cumcount() + 1
    prev = t.groupby(["user", "session_id"])["calls"].shift(1)
    t["prev_calls"] = prev.fillna(0.0)
    t["first_of_session"] = (t["pos"] == 1).astype(float)
    return t


def features(t: pd.DataFrame, fallback_p0: float) -> np.ndarray:
    p0 = t["p0"].fillna(fallback_p0).clip(lower=1.0)
    return np.column_stack([np.log1p(t["first_in"]), np.log1p(t["first_chars"].fillna(0.0)), np.log1p(t["pos"]),
                            np.log1p(t["prev_calls"]), np.log(p0), t["first_of_session"]]).astype(float)


# ----------------------------------------------------------------------------- the predictors

def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = RIDGE):
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd
    ym = y.mean()
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ (y - ym))
    return {"mu": mu, "sd": sd, "w": w, "b": ym}


def predict_ridge(m, X: np.ndarray) -> np.ndarray:
    return m["b"] + ((X - m["mu"]) / m["sd"]) @ m["w"]


def conformal_q(resid_abs: np.ndarray, level: float = CONF) -> float:
    return float(np.quantile(resid_abs, level, method="higher"))


def fit_signals(dev: pd.DataFrame):
    """Psig on the development users: fit, global fallback median, conformal quantile of the absolute log residuals."""
    dv = dev[dev["idx"] >= MIN_HISTORY]
    fb = float(np.median(dev["total"]))
    X = features(dev, fb)
    y = np.log(dev["total"].values)
    m = fit_ridge(X[(dev["idx"] >= MIN_HISTORY).values], y[(dev["idx"] >= MIN_HISTORY).values])
    res = np.abs(y[(dev["idx"] >= MIN_HISTORY).values] - predict_ridge(m, X[(dev["idx"] >= MIN_HISTORY).values]))
    return {"model": m, "fallback": fb, "q": conformal_q(res), "n_fit": int(len(dv))}


# ----------------------------------------------------------------------------- claim R1

def claim_r1(tasks: pd.DataFrame) -> dict:
    u = tasks.groupby("user").agg(n=("calls", "size"), m=("calls", "mean"), s=("calls", "std"))
    u = u[u["n"] >= MIN_USER_TASKS]
    cv = (u["s"] / u["m"]).dropna()
    med_cv = float(cv.median()) if len(cv) else None
    med, p90 = float(tasks["calls"].median()), float(np.percentile(tasks["calls"], 90))
    ok = med_cv is not None and med_cv >= R1_CV and R1_MED_LO <= med <= R1_MED_HI and p90 >= R1_P90
    return {"verdict": "SUPPORTED" if ok else "NOT SUPPORTED", "median_within_user_cv_calls": med_cv, "users_used": int(len(cv)),
            "median_calls_per_task": med, "p90_calls_per_task": p90, "tasks": int(len(tasks)),
            "gates": {"cv_at_least": R1_CV, "median_between": [R1_MED_LO, R1_MED_HI], "p90_at_least": R1_P90}}


# ----------------------------------------------------------------------------- claim R2

def rel_err(pred, truth):
    return np.abs(pred - truth) / truth


def claim_r2(sealed: pd.DataFrame, sig: dict) -> dict:
    s = sealed[sealed["idx"] >= MIN_HISTORY].copy()
    X = features(s, sig["fallback"])
    logp = predict_ridge(sig["model"], X)
    s["psig"] = np.exp(logp)
    e_p0, e_pc, e_sig = rel_err(s["p0"], s["total"]), rel_err(s["pc"], s["calls"]), rel_err(s["psig"], s["total"])
    ll_p0, ll_sig = np.abs(np.log(s["p0"]) - np.log(s["total"])), np.abs(logp - np.log(s["total"]))
    r2a = bool(np.median(e_p0) > R2A_LIMIT and np.median(e_pc) > R2A_LIMIT)
    ratio = float(np.median(ll_sig) / np.median(ll_p0))
    per_user = []
    for _, ix in s.groupby("user").indices.items():
        if len(ix) >= MIN_USER_TASKS:
            per_user.append(float(np.median(ll_sig.values[ix]) < np.median(ll_p0.values[ix])))
    share = float(np.mean(per_user)) if per_user else None
    r2b = bool(ratio <= R2B_RATIO and share is not None and share >= R2B_SHARE)
    lo, hi = logp - sig["q"], logp + sig["q"]
    cov = float(np.mean((np.log(s["total"]) >= lo) & (np.log(s["total"]) <= hi)))
    r2c = bool(R2C_LO <= cov <= R2C_HI)
    mult_half = float(math.exp(sig["q"]))
    r2d = bool(mult_half <= R2D_HALF)
    # sessions with at least R2E_MIN_TASKS tasks, all scored
    sess = []
    sizes = sealed.groupby(["user", "session_id"]).size()
    for key, g in s.groupby(["user", "session_id"]):
        if len(g) == sizes[key] and len(g) >= R2E_MIN_TASKS:
            sess.append(abs(g["psig"].sum() - g["total"].sum()) / g["total"].sum())
    e_sess = float(np.median(sess)) if sess else None
    r2e = bool(e_sess is not None and e_sess <= R2E_LIMIT)
    verdict = "SUPPORTED" if (r2b and r2c and r2d and r2e) else ("CANDIDATE" if (r2b and r2c) else "NOT SUPPORTED")
    q = lambda x, p: float(np.percentile(x, p))
    return {"verdict": verdict, "scored_tasks": int(len(s)), "R2a_history_level_fails": r2a,
            "p0_total_error": {"median": float(np.median(e_p0)), "p90": q(e_p0, 90)}, "pc_calls_error": {"median": float(np.median(e_pc)), "p90": q(e_pc, 90)},
            "psig_total_error": {"median": float(np.median(e_sig)), "p90": q(e_sig, 90)},
            "R2b": r2b, "median_abs_log_error_ratio_psig_over_p0": ratio, "share_users_psig_better": share, "users_compared": len(per_user),
            "R2c": r2c, "interval_coverage": cov, "R2d": r2d, "multiplicative_half_width": mult_half, "conformal_q_log": sig["q"],
            "R2e": r2e, "session_total_error_median": e_sess, "sessions_scored": len(sess),
            "gates": {"R2a_limit": R2A_LIMIT, "R2b_ratio": R2B_RATIO, "R2b_share": R2B_SHARE, "R2c_range": [R2C_LO, R2C_HI],
                      "R2d_half": R2D_HALF, "R2e_limit": R2E_LIMIT}}


# ----------------------------------------------------------------------------- claim R3

def session_table(tasks: pd.DataFrame) -> pd.DataFrame:
    s = tasks.groupby(["user", "session_id"], sort=False).agg(total=("total", "sum"), usd=("usd", "sum")).reset_index()
    return s


def simulate_cell(base: np.ndarray, n: int, s: float, rng: np.random.Generator, draws: int = DRAWS, p: float = P_ASSIGN) -> dict:
    """base: (N, 2) session costs (total, usd) of one cell. Known multiplicative cut s on the assigned sessions; H0 of round 5."""
    N = len(base)
    out = {q: {"ok": 0, "cov": 0, "false": 0, "shown": {k: 0 for k in D_SHOW}, "halves": []} for q in Q}
    idx = rng.integers(0, N, size=(draws, n))
    is_t = rng.random((draws, n)) < p
    for d in range(draws):
        Y = base[idx[d]].astype(float).copy()
        Y[is_t[d]] *= (1.0 - s)
        est = r5.h0_all(Y, is_t[d])
        if est is None:
            continue
        for qi, q in enumerate(Q):
            if not est["ok"][qi]:
                continue
            lo, hi = float(est["lo"][qi]), float(est["hi"][qi])
            half = (hi - lo) / 2
            o = out[q]
            o["ok"] += 1
            o["cov"] += int(lo <= s <= hi)
            o["false"] += int(lo > 0)
            for k, h in D_SHOW.items():
                o["shown"][k] += int(half <= h)
            o["halves"].append(half)
    for q in Q:
        h = out[q].pop("halves")
        out[q]["median_half"] = float(np.median(h)) if h else None
    out["draws"] = draws
    return out


def cell_cv(base: np.ndarray) -> list:
    m = base.mean(0)
    return [float(base[:, i].std(ddof=1) / m[i]) if m[i] > 0 and len(base) > 1 else float("nan") for i in range(base.shape[1])]


def run_cells(sessions: pd.DataFrame, seed: int = SEED, draws: int = DRAWS, grid=GRID_N, effects=EFFECTS) -> list:
    cells = []
    cell_sets = [(f"user-{i + 1}", g[["total", "usd"]].values.astype(float)) for i, (_, g) in
                 enumerate(sorted(sessions.groupby("user"), key=lambda kv: kv[0])) if len(g) >= MIN_USER_SESSIONS]
    cell_sets.append(("pooled", sessions[["total", "usd"]].values.astype(float)))
    for ci, (name, base) in enumerate(cell_sets):
        cv = cell_cv(base)
        for n in grid:
            for ei, s in enumerate(effects):
                rng = np.random.default_rng([seed, ci, n, ei])
                st = simulate_cell(base, n, s, rng, draws)
                an = {}
                for qi, q in enumerate(Q):
                    an[q] = r5.analytic_half(1.0 - s, cv[qi], cv[qi], n, P_ASSIGN)
                cells.append({"cell": name, "n": n, "s": s, "n_sessions": int(len(base)), "cv": dict(zip(Q, cv)), "stats": st, "analytic": an})
    return cells


def _rate(a, b):
    return None if not b else a / b


def evaluate_r3(cells: list, q: str) -> dict:
    """Per quantity: gates R3a to R3c at each n, n_valid, n_use10 and n_use20."""
    by_n = {}
    for n in sorted({c["n"] for c in cells}):
        cs = [c for c in cells if c["n"] == n]
        nonnull = [c for c in cs if c["s"] > 0]
        null = [c for c in cs if c["s"] == 0]
        ok_n = sum(c["stats"][q]["ok"] for c in nonnull)
        cov = _rate(sum(c["stats"][q]["cov"] for c in nonnull), ok_n)
        worst = min((_rate(c["stats"][q]["cov"], c["stats"][q]["ok"]) for c in nonnull if c["stats"][q]["ok"] >= R3A_MIN_OK), default=None)
        a = cov is not None and cov >= R3A_COVER and (worst is None or worst >= R3A_CELL)
        false = _rate(sum(c["stats"][q]["false"] for c in null), sum(c["stats"][q]["ok"] for c in null))
        users = sorted({c["cell"] for c in null})
        per_user = {u: _rate(sum(c["stats"][q]["false"] for c in null if c["cell"] == u), sum(c["stats"][q]["ok"] for c in null if c["cell"] == u)) for u in users}
        b = false is not None and false <= R3B_FALSE and all(v is None or v <= R3B_USER for v in per_user.values())
        close = [abs(c["analytic"][q] / c["stats"][q]["median_half"] - 1) <= R3C_TOL for c in nonnull
                 if c["stats"][q]["median_half"] and not math.isnan(c["analytic"][q])]
        share = (sum(close) / len(close)) if close else None
        cc = share is not None and share >= R3C_SHARE
        ucells = [c for c in nonnull if c["cell"] != "pooled"]
        shown = {}
        for k in D_SHOW:
            ratios = {}
            for c in ucells:
                ratios.setdefault(c["cell"], []).append(_rate(c["stats"][q]["shown"][k], c["stats"][q]["ok"]) or 0.0)
            per = [float(np.mean(v)) for v in ratios.values()]
            shown[k] = float(np.median(per)) if per else None
        by_n[n] = {"coverage": cov, "worst_cell_coverage": worst, "R3a": bool(a), "false_saving": false, "max_user_false": max([v for v in per_user.values() if v is not None], default=None),
                   "R3b": bool(b), "analytic_within_25pct_share": share, "R3c": bool(cc), "all": bool(a and b and cc),
                   "median_user_shown_share": shown}
    ns = sorted(by_n)
    n_valid = None
    for i, n in enumerate(ns):
        if all(by_n[m]["all"] for m in ns[i:]):
            n_valid = n
            break
    use = {}
    for k in D_SHOW:
        use[k] = next((n for n in ns if by_n[n]["median_user_shown_share"][k] is not None and by_n[n]["median_user_shown_share"][k] >= USE_SHARE), None)
    return {"verdict": "SUPPORTED" if n_valid is not None else "NOT SUPPORTED", "n_valid": n_valid, "n_use10": use["D10"], "n_use20": use["D20"], "by_n": by_n}


def sessions_needed(sessions: pd.DataFrame) -> dict:
    out = {}
    cvs = {q: [] for q in Q}
    for _, g in sessions.groupby("user"):
        if len(g) >= MIN_USER_SESSIONS:
            for qi, q in enumerate(Q):
                cvs[q].append(cell_cv(g[["total", "usd"]].values.astype(float))[qi])
    for q in Q:
        c = np.array([x for x in cvs[q] if not math.isnan(x)])
        if not len(c):
            out[q] = None
            continue
        res = {}
        for half in (0.10, 0.20):
            nn = np.array([r5.tasks_needed(1.0, x, x, P_ASSIGN, half) for x in c])
            res[f"half_{half:.2f}"] = {"median": float(np.median(nn)), "p90": float(np.percentile(nn, 90))}
        res["cv"] = {"median": float(np.median(c)), "p90": float(np.percentile(c, 90)), "users": int(len(c))}
        out[q] = res
    return out


# ----------------------------------------------------------------------------- driver

def score(calls: pd.DataFrame, draws: int = DRAWS, grid=GRID_N) -> dict:
    tasks = add_history(build_tasks(calls))
    dev, sealed = tasks[tasks["half"] == 0], tasks[tasks["half"] == 1]
    sig = fit_signals(dev)
    cells = run_cells(session_table(sealed), draws=draws, grid=grid)
    r3 = {q: evaluate_r3(cells, q) for q in Q}
    return {"split": {"dev_users": int(dev["user"].nunique()), "sealed_users": int(sealed["user"].nunique()), "dev_tasks": int(len(dev)),
                      "sealed_tasks": int(len(sealed)), "sealed_sessions": int(sealed.groupby(["user", "session_id"]).ngroups)},
            "R1": claim_r1(sealed), "R2": claim_r2(sealed, sig), "R3": r3, "sessions_needed": sessions_needed(session_table(sealed)),
            "cells": [{k: v for k, v in c.items()} for c in cells], "registered": {"seed": SEED, "draws": draws, "grid": list(grid), "effects": list(EFFECTS)}}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=DRAWS)
    a = ap.parse_args(argv)
    calls = pd.read_parquet(a.calls, columns=CALL_COLUMNS)
    res = _clean(score(calls, draws=a.draws))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("split", "R1")}, indent=1)[:900])
    print("R2", res["R2"]["verdict"], "R3", {q: (res["R3"][q]["verdict"], res["R3"][q]["n_valid"]) for q in Q})


if __name__ == "__main__":
    main()
