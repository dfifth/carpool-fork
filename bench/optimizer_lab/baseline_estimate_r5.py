"""Round 5 of the baseline estimate: what can actually help. A randomized holdout gives an aggregate savings number whose validity needs no model.
Registered in addendum F of PLAN-baseline-estimate.md before this file existed. Offline: no model call, no spend.

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r5 --out bench/optimizer_lab/results/baseline-estimate-r5.json

Model: n tasks, each run once, assigned to Carpool with known probability p (the rest run without it). R = mu_T / mu_B, saving s = 1 - R, estimator
ybar_T / ybar_B, Var(log R_hat) = cv_T^2 / n_T + cv_B^2 / n_B. A pre-task covariate shrinks the variance by (1 - rho^2) at most.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate as be
from bench.optimizer_lab import baseline_estimate_r3 as r3
from bench.optimizer_lab import baseline_estimate_r4 as r4

SETS = ("PUB-HELP", "PUB-NULL", "FIX-1T", "FIX-SEQ", "FIX-1RUN", "FIX-C3")
FIXTURE_SETS = ("FIX-1T", "FIX-SEQ", "FIX-1RUN", "FIX-C3")
NS = (6, 12, 24, 48)
PS = (0.5, 0.75)
DRAWS = 2000
Q = be.QUANTITIES
GATED_Q = ("usd", "total")
VIEWS = {"real": ("cand", "base"), "aa": ("base", "base"), "repeat": ("null", "base")}   # (arm T, arm B)
N_GATE = 12
NEAR_ZERO = 0.02
RIDGE = 1.0
H1_COVER, H1_CELL_MIN, H1_CELL_MIN_OK = 0.85, 0.75, 200
H2_FALSE, H2_SET_MAX = 0.10, 0.20
H3_TOL, H3_SHARE = 0.25, 0.80
D_HALF, D1_COVER, D1_MIN_SHOWN, D2_SHARE, D2_SETS = 0.10, 0.85, 200, 0.5, 2
A_COVER, A_RATIO, A_SETS, A_FALSE = 0.85, 0.90, 3, 0.10
V_RATIO, V_SETS, V_NS = 0.90, 4, (6, 12)
PLAN_Z = 1.645


# ----------------------------------------------------------------------------- data

class Pool:
    """Per set, group, role: array (runs, len(Q)) in the order of Q."""

    def __init__(self, runs, features=None):
        self.features = features or {}
        self.v: dict = {}
        for r in runs:
            self.v.setdefault(r["set"], {}).setdefault(r["group"], {}).setdefault(r["role"], []).append([r[q] for q in Q])
        for s in self.v:
            for g in self.v[s]:
                for role in self.v[s][g]:
                    self.v[s][g][role] = np.array(self.v[s][g][role], float)

    def groups(self, s, roles):
        return sorted(g for g, e in self.v.get(s, {}).items() if all(len(e.get(role, ())) for role in roles))

    def gmeans(self, s, groups, role):
        return np.array([self.v[s][g][role].mean(0) for g in groups])

    def padded(self, s, groups, role):
        m = max(len(self.v[s][g][role]) for g in groups)
        arr = np.zeros((len(groups), m, len(Q)))
        cnt = np.zeros(len(groups), int)
        for i, g in enumerate(groups):
            a = self.v[s][g][role]
            arr[i, :len(a)] = a
            cnt[i] = len(a)
        return arr, cnt

    def set_saving(self, s, q):
        """Full-data saving of the set for one quantity: 1 - mean over groups of Carpool arm means / mean of base arm means."""
        gs = self.groups(s, ("base", "cand"))
        qi = Q.index(q)
        return 1 - self.gmeans(s, gs, "cand")[:, qi].mean() / self.gmeans(s, gs, "base")[:, qi].mean()

    def set_ratio(self, s, q):
        return 1 - self.set_saving(s, q)

    def run_cv(self, s, role, q):
        """Single-run coefficient of variation of one arm, pooled over the set's runs."""
        qi = Q.index(q)
        ys = np.concatenate([self.v[s][g][role][:, qi] for g in self.v[s] if role in self.v[s][g]])
        return float(ys.std(ddof=1) / ys.mean()) if len(ys) > 1 and ys.mean() > 0 else float("nan")


# ----------------------------------------------------------------------------- estimators

def h0_all(Y, is_t):
    """Difference in means on the log scale, delta-method se, Student t range (module table), all quantities at once."""
    n_t, n_b = int(is_t.sum()), int((~is_t).sum())
    if n_t < 3 or n_b < 3:
        return None
    yt, yb = Y[is_t], Y[~is_t]
    mt, mb = yt.mean(0), yb.mean(0)
    ok = (mt > 0) & (mb > 0)
    with np.errstate(all="ignore"):
        var = yt.var(0, ddof=1) / (n_t * mt ** 2) + yb.var(0, ddof=1) / (n_b * mb ** 2)
        se = np.sqrt(var)
        lr = np.log(mt / mb)
    t = be.t95(min(n_t, n_b) - 1)
    return {"s": 1 - np.exp(lr), "lo": 1 - np.exp(lr + t * se), "hi": 1 - np.exp(lr - t * se), "se": se, "lr": lr, "ok": ok}


def aipw_all(Y, is_t, f_t, f_b):
    """AIPW means of both arms with predictions f_t, f_b (n, len(Q)) evaluated at every unit; log-ratio se from the influence values."""
    n = len(is_t)
    n_t, n_b = int(is_t.sum()), n - int(is_t.sum())
    if n_t < 3 or n_b < 3:
        return None
    psi_t = np.where(is_t[:, None], (Y - f_t) / (n_t / n), 0.0) + f_t
    psi_b = np.where(~is_t[:, None], (Y - f_b) / (n_b / n), 0.0) + f_b
    mu_t, mu_b = psi_t.mean(0), psi_b.mean(0)
    dt, db = psi_t - mu_t, psi_b - mu_b
    den = n * (n - 1)
    ok = (mu_t > 0) & (mu_b > 0)
    with np.errstate(all="ignore"):
        var = (dt ** 2).sum(0) / den / mu_t ** 2 + (db ** 2).sum(0) / den / mu_b ** 2 - 2 * (dt * db).sum(0) / den / (mu_t * mu_b)
        se = np.sqrt(np.maximum(var, 0.0))
        lr = np.log(mu_t / mu_b)
    t = be.t95(min(n_t, n_b) - 1)
    return {"s": 1 - np.exp(lr), "lo": 1 - np.exp(lr + t * se), "hi": 1 - np.exp(lr - t * se), "se": se, "lr": lr, "ok": ok}


def loo_ols_predictions(x, Y, in_arm):
    """Predictions of an OLS line of Y on x fitted on the units of one arm. Units in the arm get the leave-one-out prediction, others the full fit.
    Fewer than 3 fitting units: the arm mean (leave-one-out for members). Clipped at 0."""
    xa, ya = x[in_arm], Y[in_arm]
    m = len(xa)
    out = np.empty_like(Y)
    if m < 4:
        if m == 0:
            out[:] = np.nan
            return out
        out[:] = ya.mean(0)
        if m >= 2:
            idx = np.flatnonzero(in_arm)
            for i in idx:
                out[i] = (ya.sum(0) - Y[i]) / (m - 1)
        return out
    sx, sy, sxx, sxy = xa.sum(), ya.sum(0), (xa ** 2).sum(), (xa[:, None] * ya).sum(0)

    def fit(k, sx_, sy_, sxx_, sxy_):
        den = k * sxx_ - sx_ ** 2
        slope = (k * sxy_ - sx_ * sy_) / den if abs(den) > 1e-12 else np.zeros_like(sy_)
        return (sy_ - slope * sx_) / k, slope

    a, b = fit(m, sx, sy, sxx, sxy)
    out[~in_arm] = np.maximum(a + b * x[~in_arm][:, None], 0.0)
    idx = np.flatnonzero(in_arm)
    xi, yi = x[idx], Y[idx]
    den = (m - 1) * (sxx - xi ** 2) - (sx - xi) ** 2
    num = (m - 1) * (sxy - xi[:, None] * yi) - (sx - xi)[:, None] * (sy - yi)
    slope = np.where(np.abs(den)[:, None] > 1e-12, num / np.where(np.abs(den) > 1e-12, den, 1.0)[:, None], 0.0)
    icpt = ((sy - yi) - slope * (sx - xi)[:, None]) / (m - 1)
    out[idx] = np.maximum(icpt + slope * xi[:, None], 0.0)
    return out


def ridge_predictions(pool: Pool, eval_set: str, role: str):
    """Per group of the evaluation set: predictions (len(Q),) in raw scale from a ridge of log(quantity) on (log lines, log tests), fitted on the
    runs of role `role` in the OTHER fixture sets, skipping any task name that also appears in the evaluation set."""
    names = set(pool.v[eval_set])
    X, Ys = [], []
    for s2 in FIXTURE_SETS:
        if s2 == eval_set or s2 not in pool.v:
            continue
        for g, e in pool.v[s2].items():
            if g in names or g not in pool.features or not len(e.get(role, ())):
                continue
            for row in e[role]:
                X.append(pool.features[g])
                Ys.append(row)
    if len(X) < 5:
        return None
    X, Ys = np.array(X, float), np.log(np.maximum(np.array(Ys, float), 1e-9))
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (X - mu) / sd
    ybar = Ys.mean(0)
    w = np.linalg.solve(Z.T @ Z + RIDGE * np.eye(Z.shape[1]), Z.T @ (Ys - ybar))
    smear = np.exp(Ys - ybar - Z @ w).mean(0)
    out = {}
    for g in pool.v[eval_set]:
        if g in pool.features:
            z = (np.array(pool.features[g]) - mu) / sd
            out[g] = np.exp(ybar + z @ w) * smear
    return out


# ----------------------------------------------------------------------------- planning formulas

def analytic_half(R, cv_t, cv_b, n, p, t=None):
    n_t = int(round(n * p))
    n_b = n - n_t
    if n_t < 3 or n_b < 3:
        return float("nan")
    t = be.t95(min(n_t, n_b) - 1) if t is None else t
    return R * math.sinh(t * math.sqrt(cv_t ** 2 / n_t + cv_b ** 2 / n_b))


def tasks_needed(R, cv_t, cv_b, p, half, z=PLAN_Z):
    return (R * z) ** 2 * (cv_t ** 2 / p + cv_b ** 2 / (1 - p)) / half ** 2


# ----------------------------------------------------------------------------- one cell

def cell_stats(est, truth, qi):
    ok = est["ok"][:, qi] if est["ok"].ndim == 2 else est["ok"]
    lo, hi, s = est["lo"][:, qi], est["hi"][:, qi], est["s"][:, qi]
    half = (hi - lo) / 2
    covered = ok & (lo <= truth[:, qi]) & (truth[:, qi] <= hi)
    shown = ok & (half <= D_HALF)
    n_ok = int(ok.sum())
    return {"draws": int(len(ok)), "n_ok": n_ok, "n_cov": int(covered.sum()), "n_false": int((ok & (lo > 0)).sum()),
            "n_shown": int(shown.sum()), "n_cov_shown": int((covered & shown).sum()),
            "median_half": float(np.median(half[ok])) if n_ok else None,
            "median_abs_err": float(np.median(np.abs(s[ok] - truth[ok, qi]))) if n_ok else None}


def run_cell(pool: Pool, s: str, n: int, p: float, view: str, rng: np.random.Generator, draws: int, f_models=None, prior=None):
    """Simulate `draws` experiments of one cell; returns per-estimator, per-quantity stats and (for the vendor-prior claim) shrinkage errors."""
    r_t, r_b = VIEWS[view]
    groups = pool.groups(s, (r_t, r_b)) if r_t != r_b else pool.groups(s, (r_b,))
    if not groups:
        return None
    G = len(groups)
    gm_t, gm_b = pool.gmeans(s, groups, r_t), pool.gmeans(s, groups, r_b)
    arr_t, cnt_t = pool.padded(s, groups, r_t)
    arr_b, cnt_b = pool.padded(s, groups, r_b)
    feats = np.array([pool.features.get(g, (np.nan, np.nan)) for g in groups], float)
    has_x = s in FIXTURE_SETS and not np.isnan(feats).any()
    f_t_all = f_b_all = None
    if has_x and f_models is not None:
        mt, mb = f_models["base" if r_t == "base" or r_t == "null" else "cand"], f_models["base"]
        if mt is not None and mb is not None:
            f_t_all = np.array([mt[g] for g in groups])
            f_b_all = np.array([mb[g] for g in groups])
    n_t = int(round(n * p))
    store = {k: {"s": [], "lo": [], "hi": [], "ok": [], "lr": [], "se": []} for k in ("H0", "H1a", "H1b")}
    truths, lr_truth = [], []
    for _ in range(draws):
        idx = rng.choice(G, size=n, replace=n > G)
        is_t = np.zeros(n, bool)
        is_t[rng.permutation(n)[:n_t]] = True
        jt = (rng.random(n) * cnt_t[idx]).astype(int)
        jb = (rng.random(n) * cnt_b[idx]).astype(int)
        Y = np.where(is_t[:, None], arr_t[idx, jt], arr_b[idx, jb])
        ratio = gm_t[idx].mean(0) / gm_b[idx].mean(0)
        truths.append(1 - ratio)
        lr_truth.append(np.log(ratio))
        res = {"H0": h0_all(Y, is_t)}
        if f_t_all is not None:
            res["H1a"] = aipw_all(Y, is_t, f_t_all[idx], f_b_all[idx])
            x = feats[idx, 0]
            res["H1b"] = aipw_all(Y, is_t, loo_ols_predictions(x, Y, is_t), loo_ols_predictions(x, Y, ~is_t))
        for k in store:
            r = res.get(k)
            if r is None:
                nan = np.full(len(Q), np.nan)
                r = {"s": nan, "lo": nan, "hi": nan, "se": nan, "lr": nan, "ok": np.zeros(len(Q), bool)}
            for f in store[k]:
                store[k][f].append(r[f])
    truth, lr_truth = np.array(truths), np.array(lr_truth)
    arr = {k: {f: np.array(v) for f, v in d.items()} for k, d in store.items()}
    out = {"cells": {}, "ratio_vs_h0": {}, "vendor": {}}
    for k in ("H0", "H1a", "H1b"):
        if k != "H0" and f_t_all is None:
            continue
        out["cells"][k] = {q: cell_stats(arr[k], truth, qi) for qi, q in enumerate(Q)}
        if k != "H0":
            both = arr[k]["ok"] & arr["H0"]["ok"]
            h_k, h_0 = (arr[k]["hi"] - arr[k]["lo"]), (arr["H0"]["hi"] - arr["H0"]["lo"])
            out["ratio_vs_h0"][k] = {q: (float(np.median((h_k / h_0)[both[:, qi], qi])) if both[:, qi].any() else None) for qi, q in enumerate(Q)}
    if prior is not None and view == "real" and p == 0.5 and n in V_NS:
        for qi, q in enumerate(Q):
            if q not in GATED_Q:
                continue
            mu, tau2 = prior[q]
            a = arr["H0"]
            ok = a["ok"][:, qi]
            if not ok.any():
                continue
            lr, se = a["lr"][ok, qi], a["se"][ok, qi]
            w = tau2 / (tau2 + se ** 2) if tau2 > 0 else np.zeros_like(se)
            shrunk = mu + w * (lr - mu)
            out["vendor"][q] = {"n_ok": int(ok.sum()), "mae_plain": float(np.abs(lr - lr_truth[ok, qi]).mean()),
                                "mae_shrunk": float(np.abs(shrunk - lr_truth[ok, qi]).mean()), "mean_weight": float(np.mean(w)) if len(w) else None}
    return out


# ----------------------------------------------------------------------------- vendor prior

def set_effect(pool: Pool, s: str, q: str):
    """Full-data log ratio of the set (equal group weights) and its standard error from the paired group means."""
    gs = pool.groups(s, ("base", "cand"))
    qi = Q.index(q)
    t, b = pool.gmeans(s, gs, "cand")[:, qi], pool.gmeans(s, gs, "base")[:, qi]
    G = len(gs)
    mt, mb = t.mean(), b.mean()
    var = (t.var(ddof=1) / mt ** 2 + b.var(ddof=1) / mb ** 2 - 2 * np.cov(t, b)[0, 1] / (mt * mb)) / G if G > 1 else 0.0
    n_t = sum(len(pool.v[s][g]["cand"]) for g in gs)
    n_b = sum(len(pool.v[s][g]["base"]) for g in gs)
    run_var = pool.run_cv(s, "cand", q) ** 2 / n_t + pool.run_cv(s, "base", q) ** 2 / n_b          # run-level se: the floor when groups are few
    return math.log(mt / mb), math.sqrt(max(var, run_var, 1e-12))


def dersimonian_laird(effects):
    """effects: list of (log ratio, se). Returns (prior mean, tau^2)."""
    y = np.array([e[0] for e in effects])
    w = 1 / np.array([e[1] for e in effects]) ** 2
    ybar = (w * y).sum() / w.sum()
    Q_ = (w * (y - ybar) ** 2).sum()
    denom = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q_ - (len(y) - 1)) / denom) if denom > 0 else 0.0
    w2 = 1 / (1 / w + tau2)
    return float((w2 * y).sum() / w2.sum()), float(tau2)


# ----------------------------------------------------------------------------- claims

def _pool_counts(rows, keys=("n_ok", "n_cov", "n_false", "n_shown", "n_cov_shown")):
    return {k: sum(r[k] for r in rows) for k in keys}


def _rate(num, den):
    return num / den if den else None


def claim_h(cells, set_saving, q):
    """cells: list of dicts with set, n, p, view, stats (H0, one quantity). Gates H1 to H3, D1, D2 of addendum F."""
    big = [c for c in cells if c["n"] >= N_GATE and c["est"] == "H0"]
    nonnull = [c for c in big if c["view"] == "real" and abs(set_saving[c["set"]][q]) > NEAR_ZERO]
    null = [c for c in big if c["view"] != "real" or abs(set_saving[c["set"]][q]) <= NEAR_ZERO]
    h1_pool = _pool_counts([c[q] for c in nonnull])
    cov = _rate(h1_pool["n_cov"], h1_pool["n_ok"])
    cell_cov = [(c["set"], c["n"], c["p"], _rate(c[q]["n_cov"], c[q]["n_ok"])) for c in nonnull if c[q]["n_ok"] >= H1_CELL_MIN_OK]
    worst = min((x[3] for x in cell_cov), default=None)
    h1 = cov is not None and cov >= H1_COVER and (worst is None or worst >= H1_CELL_MIN)
    null_pool = _pool_counts([c[q] for c in null])
    false = _rate(null_pool["n_false"], null_pool["n_ok"])
    per_set = {}
    for s in sorted({c["set"] for c in null}):
        p_ = _pool_counts([c[q] for c in null if c["set"] == s])
        per_set[s] = _rate(p_["n_false"], p_["n_ok"])
    h2 = false is not None and false <= H2_FALSE and all(v is None or v <= H2_SET_MAX for v in per_set.values())
    close = [abs(c["analytic"][q] / c[q]["median_half"] - 1) <= H3_TOL for c in nonnull if c[q]["median_half"] and c.get("analytic", {}).get(q) == c.get("analytic", {}).get(q)]
    h3_share = sum(close) / len(close) if close else None
    h3 = h3_share is not None and h3_share >= H3_SHARE
    d1_rate = _rate(h1_pool["n_cov_shown"], h1_pool["n_shown"])
    d1 = d1_rate is not None and d1_rate >= D1_COVER and h1_pool["n_shown"] >= D1_MIN_SHOWN
    d2_sets = [c["set"] for c in cells if c["est"] == "H0" and c["view"] == "real" and c["n"] == 24 and c["p"] == 0.5 and c["set"] in FIXTURE_SETS
               and c[q]["n_ok"] and c[q]["n_shown"] / c[q]["draws"] >= D2_SHARE]
    d2 = len(d2_sets) >= D2_SETS
    if h1 and h2 and h3 and d1:
        verdict = "SUPPORTED AND USABLE AT 24 TASKS" if d2 else "SUPPORTED"
    elif h1 and h2:
        verdict = "CANDIDATE"
    else:
        verdict = "NOT SUPPORTED"
    return {"verdict": verdict, "H1": h1, "pooled_coverage": cov, "worst_cell_coverage": worst, "H2": h2, "false_saving_pooled": false,
            "false_saving_per_set": per_set, "H3": h3, "h3_share_within_25pct": h3_share, "D1": d1, "coverage_among_shown": d1_rate,
            "n_shown": h1_pool["n_shown"], "D2": d2, "d2_sets": d2_sets, "null_cells": len(null), "nonnull_cells": len(nonnull)}


def claim_a(cells, set_saving, q, variant):
    big = [c for c in cells if c["n"] >= N_GATE and c["est"] == variant and c["set"] in FIXTURE_SETS]
    nonnull = [c for c in big if c["view"] == "real" and abs(set_saving[c["set"]][q]) > NEAR_ZERO]
    null = [c for c in big if c["view"] != "real" or abs(set_saving[c["set"]][q]) <= NEAR_ZERO]
    pc = _pool_counts([c[q] for c in nonnull])
    cov = _rate(pc["n_cov"], pc["n_ok"])
    pn = _pool_counts([c[q] for c in null])
    false = _rate(pn["n_false"], pn["n_ok"])
    sets_ok = [c["set"] for c in cells if c["est"] == variant and c["view"] == "real" and c["n"] == 24 and c["p"] == 0.5
               and c["ratio_vs_h0"][q] is not None and c["ratio_vs_h0"][q] <= A_RATIO]
    a1, a2, a3 = cov is not None and cov >= A_COVER, len(sets_ok) >= A_SETS, false is not None and false <= A_FALSE
    return {"verdict": "SUPPORTED" if a1 and a2 and a3 else "NOT SUPPORTED", "A1": a1, "pooled_coverage": cov, "A2": a2, "sets_with_ratio_le_0.9": sets_ok,
            "A3": a3, "false_saving_pooled": false}


def claim_v(vendor_rows, q):
    """vendor_rows: {set: {n: stats}} with mae_plain, mae_shrunk, n_ok."""
    at12 = {s: v[12][q] for s, v in vendor_rows.items() if 12 in v and q in v[12]}
    if not at12:
        return {"verdict": "NOT SUPPORTED", "reason": "no cells"}
    plain = np.mean([v["mae_plain"] for v in at12.values()])
    shrunk = np.mean([v["mae_shrunk"] for v in at12.values()])
    better = [s for s, v in at12.items() if v["mae_shrunk"] < v["mae_plain"]]
    v1 = shrunk <= V_RATIO * plain and len(better) >= V_SETS
    return {"verdict": "SUPPORTED" if v1 else "NOT SUPPORTED", "mae_plain_n12": float(plain), "mae_shrunk_n12": float(shrunk),
            "ratio": float(shrunk / plain), "sets_improved": sorted(better), "sets": len(at12)}


# ----------------------------------------------------------------------------- score

def score(runs, draws=DRAWS, sets=SETS, ns=NS, ps=PS):
    pool = Pool(runs, be.task_features())
    sets = [s for s in sets if s in pool.v]
    set_saving = {s: {q: float(pool.set_saving(s, q)) for q in Q} for s in sets if pool.groups(s, ("base", "cand"))}
    effects = {s: {q: set_effect(pool, s, q) for q in GATED_Q} for s in set_saving}
    prior = {}
    for s in set_saving:
        prior[s] = {q: dersimonian_laird([effects[o][q] for o in set_saving if o != s]) for q in GATED_Q} if len(set_saving) > 2 else None
    f_models = {s: {"base": ridge_predictions(pool, s, "base"), "cand": ridge_predictions(pool, s, "cand")} for s in sets if s in FIXTURE_SETS}
    cells, vendor, k = [], {}, 0
    for s in sets:
        for n in ns:
            for p in ps:
                for view in VIEWS:
                    k += 1
                    if view == "repeat" and not pool.groups(s, ("null", "base")):
                        continue
                    if view == "real" and not pool.groups(s, ("base", "cand")):
                        continue
                    rng = np.random.default_rng(be.SEED + 7919 * k)
                    out = run_cell(pool, s, n, p, view, rng, draws, f_models.get(s), prior.get(s))
                    if out is None:
                        continue
                    for est, d in out["cells"].items():
                        row = {"set": s, "n": n, "p": p, "view": view, "est": est, "ratio_vs_h0": out["ratio_vs_h0"].get(est, {})}
                        row |= d
                        if est == "H0" and view == "real":
                            row["analytic"] = {q: analytic_half(pool.set_ratio(s, q), pool.run_cv(s, "cand", q), pool.run_cv(s, "base", q), n, p) for q in Q}
                        cells.append(row)
                    if out["vendor"]:
                        for q, v in out["vendor"].items():
                            vendor.setdefault(s, {}).setdefault(n, {})[q] = v
    claims = {"H": {q: claim_h(cells, set_saving, q) for q in GATED_Q},
              "A": {v: {q: claim_a(cells, set_saving, q, v) for q in GATED_Q} for v in ("H1a", "H1b")},
              "V": {q: claim_v(vendor, q) for q in GATED_Q}}
    # descriptive: Ting and Hung check
    rho = {}
    for s in sets:
        if s not in FIXTURE_SETS or f_models[s]["cand"] is None:
            continue
        gs = [g for g in pool.groups(s, ("base", "cand")) if g in f_models[s]["base"]]
        for q in GATED_Q:
            qi = Q.index(q)
            vals = []
            for role in ("cand", "base"):
                f = np.array([f_models[s][role][g][qi] for g in gs])
                m = pool.gmeans(s, gs, role)[:, qi]
                vals.append(float(np.corrcoef(f, m)[0, 1] ** 2) if len(gs) > 2 and f.std() > 0 and m.std() > 0 else None)
            rho.setdefault(s, {})[q] = {"rho2_cand": vals[0], "rho2_base": vals[1],
                                        "predicted_width_ratio": (math.sqrt(1 - np.mean([v for v in vals if v is not None])) if any(v is not None for v in vals) else None)}
    planning = {}
    for s in set_saving:
        for q in GATED_Q:
            R, cv_t, cv_b = pool.set_ratio(s, q), pool.run_cv(s, "cand", q), pool.run_cv(s, "base", q)
            planning.setdefault(s, {})[q] = {"saving": 1 - R, "cv_cand": cv_t, "cv_base": cv_b,
                                             **{f"tasks_for_{int(h * 100)}pts_p{int(p * 100)}": tasks_needed(R, cv_t, cv_b, p, h) for h in (0.10, 0.05) for p in PS}}
    return {"draws": draws, "ns": list(ns), "ps": list(ps), "set_saving": set_saving,
            "set_effects": {s: {q: list(v) for q, v in e.items()} for s, e in effects.items()},
            "prior": {s: ({q: list(v) for q, v in pr.items()} if pr else None) for s, pr in prior.items()},
            "vendor": vendor, "claims": claims, "rho_check": rho, "planning": planning, "cells": cells}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        o = o.item()
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def run(out_path: Path | None, draws=DRAWS):
    result = _clean(score(r4.load_all(), draws))
    plan = be.HERE / "PLAN-baseline-estimate.md"
    result |= {"plan": "bench/optimizer_lab/PLAN-baseline-estimate.md (addendum F)", "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
               "runs_file_sha256": hashlib.sha256(r3.RUNS_FILE.read_bytes()).hexdigest(),
               "code_sha256": {n: hashlib.sha256((be.HERE / n).read_bytes()).hexdigest()
                               for n in ("baseline_estimate.py", "baseline_estimate_r3.py", "baseline_estimate_r4.py", "baseline_estimate_r5.py")}}
    if out_path:
        out_path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--draws", type=int, default=DRAWS)
    a = ap.parse_args(argv)
    res = run(a.out, a.draws)
    print(json.dumps(res["claims"], indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
