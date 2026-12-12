"""Round 6 of the baseline estimate: does the randomized-holdout design hold up? Offline: no model call, no spend.
Registered in addendum G of PLAN-baseline-estimate.md before this file existed.

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r6 --out bench/optimizer_lab/results/baseline-estimate-r6.json

G0 population truth, G1 repeated looks, G2 drift and order, G3 holdout overrides, G4 varied tasks, G5 simulator with a known truth.
Needs scipy (exact Student-t quantiles). Sessions are drawn as a stream: a unit, then one of its runs of the assigned arm.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

try:
    from scipy import stats as _stats
except ImportError as e:                                                      # pragma: no cover
    raise ImportError("baseline_estimate_r6 needs scipy for Student-t quantiles") from e

from bench.optimizer_lab import baseline_estimate as be
from bench.optimizer_lab import baseline_estimate_r3 as r3
from bench.optimizer_lab import baseline_estimate_r4 as r4
from bench.optimizer_lab import baseline_estimate_r5 as r5

SETS = r5.SETS
FIXTURE_SETS = r5.FIXTURE_SETS
PUBLIC_SETS = ("PUB-HELP", "PUB-NULL")
Q = be.QUANTITIES
GATED_Q = r5.GATED_Q
QI = {q: i for i, q in enumerate(Q)}
VIEW_ROLES = {"real": ("cand", "base"), "aa": ("base", "base"), "repeat": ("null", "base")}
DRAWS, DRAWS_G5 = 2000, 4000
SEED_STEP = 104729
NS_G0, PS = (6, 12, 24, 48), (0.5, 0.75)
N_GATE = 12
NEAR_ZERO = 0.02
D_HALF = 0.10
# G0, G4 (coverage gates, as round 5)
COVER, CELL_MIN, CELL_MIN_VALID, FALSE_MAX, FALSE_SET_MAX = 0.85, 0.75, 200, 0.10, 0.20
D1_COVER, D1_MIN_SHOWN, H3_TOL, H3_SHARE = 0.85, 200, 0.25, 0.80
# G1
ALPHA = 0.10
LOOKS = (24, 48, 96)
N_SEQ = 96
G1A_MIN = 0.15
G1_FALSE, G1_MISS, G1_POP_FALSE, G1_POP_MISS, G1_WIDTH = 0.07, 0.15, 0.12, 0.25, 2.0
RHO = 48 / (2 * math.log(1 / ALPHA) + math.log(1 + 2 * math.log(1 / ALPHA)))
# G2
DELTAS = (0.0, math.log(1.5), math.log(2.0))
SCHEMES = ("coin", "alt", "ba")
NS_G2 = (24, 48)
G2A_FALSE_POP = 0.20
G2B_MIN = 0.30
# G3
OVERRIDES = (0.0, 0.2, 0.5)
G3A_MIN, G3B_MAX = 0.85, 0.80
# G4
NS_G4 = (24, 48, 96)
# G5
SIGMA_TASK, SIGMA_RUN, RATIOS = (0.3, 0.8, 1.2), 0.15, (0.8, 1.0)
G5_COV = (0.86, 0.94)
G5_FALSE = (0.02, 0.08)
G5_GATED_SIGMA = (0.3, 0.8)


def t_ppf(q, df):
    return _stats.t.ppf(q, df)


def mix_mult(n, alpha=ALPHA, rho=RHO):
    """Normal-mixture-shaped multiplier on the standard error at n sessions: sqrt((1 + rho/n) log((n + rho) / (rho alpha^2)))."""
    n = np.asarray(n, float)
    return np.sqrt((1 + rho / n) * np.log((n + rho) / (rho * alpha ** 2)))


# ----------------------------------------------------------------------------- populations

class Population:
    """Units (groups) with the runs of the requested roles, padded to (U, max runs, len(Q))."""

    def __init__(self, name, keys, pool: r5.Pool, roles):
        self.name = name
        self.keys = keys
        self.roles = tuple(dict.fromkeys(roles))
        self.U = len(keys)
        self.arr, self.cnt, self.mean = {}, {}, {}
        for role in self.roles:
            runs = [pool.v[s][g][role] for s, g in keys]
            m = max(len(a) for a in runs)
            arr = np.zeros((self.U, m, len(Q)))
            cnt = np.zeros(self.U, int)
            for i, a in enumerate(runs):
                arr[i, :len(a)] = a
                cnt[i] = len(a)
            self.arr[role], self.cnt[role] = arr, cnt
            self.mean[role] = np.array([a.mean(0) for a in runs])
        self.var_within = {role: np.array([pool.v[s][g][role].var(0, ddof=1) if len(pool.v[s][g][role]) > 1 else np.zeros(len(Q))
                                           for s, g in keys]) for role in self.roles}

    def ratio(self, role_t, role_b):
        return self.mean[role_t].mean(0) / self.mean[role_b].mean(0)

    def s_pop(self, role_t, role_b):
        return 1 - self.ratio(role_t, role_b)

    def session_cv(self, role):
        """cv of one session's cost when the unit is drawn uniformly and then one of its runs: between-unit spread plus run noise."""
        m = self.mean[role]
        second = (self.var_within[role] + m ** 2).mean(0)
        mu = m.mean(0)
        return np.sqrt(np.maximum(second - mu ** 2, 0.0)) / mu


def build_populations(pool: r5.Pool):
    """{name: {view: Population}}: a view keeps the units that have both of its roles (A/A: units with base runs)."""
    keysets = {s: [(s, g) for g in pool.groups(s, ())] for s in SETS if s in pool.v}
    keysets["MIX-FIX"] = [k for s in FIXTURE_SETS if s in pool.v for k in keysets[s]]
    keysets["MIX-ALL"] = keysets["MIX-FIX"] + [k for s in PUBLIC_SETS if s in pool.v for k in keysets[s]]
    out = {}
    for name, keys in keysets.items():
        out[name] = {}
        for view, (rt, rb) in VIEW_ROLES.items():
            if name.startswith("MIX") and view == "repeat":
                continue
            ks = [k for k in keys if rt in pool.v[k[0]][k[1]] and rb in pool.v[k[0]][k[1]]]
            if ks:
                out[name][view] = Population(name, ks, pool, (rt, rb))
    return out


# ----------------------------------------------------------------------------- sampling

def pick_units(rng, U, n, D, replace):
    if replace or n > U:
        return rng.integers(0, U, size=(D, n))
    return np.argsort(rng.random((D, U)), axis=1)[:, :n]


def assignment(scheme, n, p, rng, D):
    """Boolean (D, n): True = Carpool. exact: round(n p) at random places; coin: independent Bernoulli(p); alt: alternating with a random start;
    ba: first half holdout, second half Carpool."""
    k = np.arange(n)
    if scheme == "exact":
        is_t = np.zeros((D, n), bool)
        np.put_along_axis(is_t, np.argsort(rng.random((D, n)), axis=1)[:, :int(round(n * p))], True, axis=1)
        return is_t
    if scheme == "coin":
        return rng.random((D, n)) < p
    if scheme == "alt":
        return ((k[None, :] + rng.integers(0, 2, size=(D, 1))) % 2) == 0
    if scheme == "ba":
        return np.broadcast_to(k >= n // 2, (D, n)).copy()
    raise ValueError(scheme)


def observe(pop: Population, idx, use_first, role_first, role_second, rng):
    """Cost vector (D, n, len(Q)) of one random run of unit idx[d, i] from role_first where use_first[d, i], else from role_second."""
    a1, c1, a2, c2 = pop.arr[role_first], pop.cnt[role_first], pop.arr[role_second], pop.cnt[role_second]
    j1 = (rng.random(idx.shape) * c1[idx]).astype(int)
    j2 = (rng.random(idx.shape) * c2[idx]).astype(int)
    return np.where(use_first[..., None], a1[idx, j1], a2[idx, j2])


# ----------------------------------------------------------------------------- estimator (batched H0)

def h0_batch(Y, is_t, level_q=0.95, tq=None):
    """Difference in means on the log scale, delta-method se, Student t. Y (D, n, K), is_t (D, n). Abstains (ok False) with an arm under 3 sessions
    or a non-positive mean. Returns arrays of shape (D, K) (and n_t, n_b of shape (D,))."""
    D, n, K = Y.shape
    w = is_t[..., None]
    n_t = is_t.sum(1).astype(float)
    n_b = n - n_t
    okn = (n_t >= 3) & (n_b >= 3)
    nt, nb = np.where(okn, n_t, 3.0)[:, None], np.where(okn, n_b, 3.0)[:, None]
    mt = (Y * w).sum(1) / nt
    mb = (Y * ~w).sum(1) / nb
    vt = (((Y - mt[:, None, :]) ** 2) * w).sum(1) / (nt - 1)
    vb = (((Y - mb[:, None, :]) ** 2) * ~w).sum(1) / (nb - 1)
    ok = okn[:, None] & (mt > 0) & (mb > 0)
    with np.errstate(all="ignore"):
        se = np.sqrt(vt / (nt * mt ** 2) + vb / (nb * mb ** 2))
        lr = np.log(mt / mb)
    if tq is None:
        tq = t_ppf(level_q, np.where(okn, np.minimum(n_t, n_b) - 1, 2.0))
    tq = np.asarray(tq, float)
    tq = tq[:, None] if tq.ndim == 1 else tq
    return {**interval(lr, se, tq, ok), "n_t": n_t, "n_b": n_b}


def interval(lr, se, mult, ok):
    with np.errstate(all="ignore"):
        return {"lr": lr, "se": se, "ok": ok, "s": 1 - np.exp(lr), "lo": 1 - np.exp(lr + mult * se), "hi": 1 - np.exp(lr - mult * se)}


def cell_stats(est, truth, qidx):
    """truth: saving truth per quantity (len(Q),). Per gated quantity: coverage, false saving/loss, display rule, widths, bias."""
    out = {}
    for qi in qidx:
        ok, lo, hi, s = est["ok"][:, qi], est["lo"][:, qi], est["hi"][:, qi], est["s"][:, qi]
        t = float(truth[qi])
        half = (hi - lo) / 2
        cov = ok & (lo <= t) & (t <= hi)
        shown = ok & (half <= D_HALF)
        n_ok = int(ok.sum())
        out[Q[qi]] = {"draws": int(len(ok)), "n_ok": n_ok, "n_cov": int(cov.sum()), "n_false": int((ok & (lo > 0)).sum()),
                      "n_false_loss": int((ok & (hi < 0)).sum()), "n_shown": int(shown.sum()), "n_cov_shown": int((cov & shown).sum()),
                      "median_half": float(np.median(half[ok])) if n_ok else None,
                      "median_bias": float(np.median(s[ok] - t)) if n_ok else None, "truth": t}
    return out


def analytic_half(R, cv_t, cv_b, n, p):
    """Round 5's formula (nominal arm sizes round(n p), round(n (1-p)))."""
    n_t = int(round(n * p))
    n_b = n - n_t
    if n_t < 3 or n_b < 3:
        return float("nan")
    t = float(t_ppf(0.95, min(n_t, n_b) - 1))
    return R * math.sinh(t * math.sqrt(cv_t ** 2 / n_t + cv_b ** 2 / n_b))


# ----------------------------------------------------------------------------- generic coverage cell (G0, G2, G4)

def coverage_cell(pop: Population, view, n, p, scheme, rng, D, replace, delta=0.0, qidx=None):
    rt, rb = VIEW_ROLES[view]
    qidx = list(range(len(Q))) if qidx is None else qidx
    idx = pick_units(rng, pop.U, n, D, replace)
    is_t = assignment(scheme, n, p, rng, D)
    Y = observe(pop, idx, is_t, rt, rb, rng)
    if delta:
        Y = Y * np.exp(delta * np.arange(n) / (n - 1))[None, :, None]
    est = h0_batch(Y, is_t)
    truth = np.zeros(len(Q)) if view == "aa" else pop.s_pop(rt, rb)
    stats = cell_stats(est, truth, qidx)
    row = {"stats": stats}
    if view == "real":
        R = pop.ratio(rt, rb)
        cv_t, cv_b = pop.session_cv(rt), pop.session_cv(rb)
        row["analytic"] = {Q[qi]: analytic_half(float(R[qi]), float(cv_t[qi]), float(cv_b[qi]), n, p) for qi in qidx}
    return row


def pooled(rows, keys=("n_ok", "n_cov", "n_false", "n_false_loss", "n_shown", "n_cov_shown")):
    return {k: sum(r[k] for r in rows) for k in keys}


def rate(num, den):
    return num / den if den else None


def claim_cover(cells, q, group_key="pop", min_n=N_GATE):
    """Gates G0-1 to G0-3 (and G4-1, G4-2) on a list of cells {pop, n, p, view, ..., stats}."""
    big = [c for c in cells if c["n"] >= min_n and q in c["stats"]]
    nonnull = [c for c in big if c["view"] == "real" and abs(c["stats"][q]["truth"]) > NEAR_ZERO]
    null = [c for c in big if c["view"] != "real" or abs(c["stats"][q]["truth"]) <= NEAR_ZERO]
    pn = pooled([c["stats"][q] for c in nonnull])
    cov = rate(pn["n_cov"], pn["n_ok"])
    cell_cov = [(c[group_key], c["n"], c["p"], rate(c["stats"][q]["n_cov"], c["stats"][q]["n_ok"])) for c in nonnull
                if c["stats"][q]["n_ok"] >= CELL_MIN_VALID]
    worst = min((x[3] for x in cell_cov), default=None)
    pz = pooled([c["stats"][q] for c in null])
    false = rate(pz["n_false"], pz["n_ok"])
    per_group = {}
    for g in sorted({c[group_key] for c in null}):
        pg = pooled([c["stats"][q] for c in null if c[group_key] == g])
        per_group[g] = rate(pg["n_false"], pg["n_ok"])
    g1 = cov is not None and cov >= COVER and (worst is None or worst >= CELL_MIN)
    g2 = false is not None and false <= FALSE_MAX and all(v is None or v <= FALSE_SET_MAX for v in per_group.values())
    d1_rate = rate(pn["n_cov_shown"], pn["n_shown"])
    g3 = d1_rate is not None and d1_rate >= D1_COVER and pn["n_shown"] >= D1_MIN_SHOWN
    return {"verdict": "SUPPORTED" if g1 and g2 and g3 else "NOT SUPPORTED", "coverage_ok": g1, "pooled_coverage": cov, "worst_cell_coverage": worst,
            "false_ok": g2, "false_saving_pooled": false, "false_saving_per_group": per_group, "shown_ok": g3, "coverage_among_shown": d1_rate,
            "n_shown": pn["n_shown"], "nonnull_cells": len(nonnull), "null_cells": len(null)}


def claim_formula(cells, q):
    """G4-3: the width formula within 25% of the median simulated half-width in at least 80% of real-view cells."""
    ok = [abs(c["analytic"][q] / c["stats"][q]["median_half"] - 1) <= H3_TOL for c in cells
          if c["view"] == "real" and c.get("analytic") and c["stats"][q]["median_half"] and not math.isnan(c["analytic"][q])]
    share = sum(ok) / len(ok) if ok else None
    return {"share_within_25pct": share, "ok": share is not None and share >= H3_SHARE, "cells": len(ok)}


# ----------------------------------------------------------------------------- G1 repeated looks

def sequential_paths(pop: Population, view, N, p, rng, D, qidx):
    """Coin-assigned stream of N sessions, cumulative H0 inputs per look: lr, se, ok (D, N, K), df (D, N)."""
    rt, rb = VIEW_ROLES[view]
    idx = rng.integers(0, pop.U, size=(D, N))
    is_t = rng.random((D, N)) < p
    Y = observe(pop, idx, is_t, rt, rb, rng)[..., qidx]
    scale = Y.reshape(-1, Y.shape[-1]).mean(0)
    Y = Y / scale
    w = is_t[..., None]
    cn_t = np.cumsum(is_t, axis=1).astype(float)
    cn_b = np.arange(1, N + 1)[None, :] - cn_t
    s_t, s_b = np.cumsum(Y * w, axis=1), np.cumsum(Y * ~w, axis=1)
    q_t, q_b = np.cumsum(Y ** 2 * w, axis=1), np.cumsum(Y ** 2 * ~w, axis=1)
    okn = (cn_t >= 3) & (cn_b >= 3)
    nt, nb = np.where(okn, cn_t, 3.0)[..., None], np.where(okn, cn_b, 3.0)[..., None]
    mt, mb = s_t / nt, s_b / nb
    vt = np.maximum(q_t - nt * mt ** 2, 0.0) / (nt - 1)
    vb = np.maximum(q_b - nb * mb ** 2, 0.0) / (nb - 1)
    with np.errstate(all="ignore"):
        se = np.sqrt(vt / (nt * mt ** 2) + vb / (nb * mb ** 2))
        lr = np.log(mt / mb)
    ok = okn[..., None] & (mt > 0) & (mb > 0)
    df = np.where(okn, np.minimum(cn_t, cn_b) - 1, 2.0)
    return {"lr": lr, "se": se, "ok": ok, "df": df}


def policy_events(sp, truth_lr):
    """Per-policy per-path events. truth_lr (K,). Returns {policy: {q: arrays}} with ever_miss, ever_false, valid (D,)."""
    lr, se, ok, df = sp["lr"], sp["se"], sp["ok"], sp["df"]
    D, N, K = lr.shape
    n_idx = np.arange(1, N + 1)
    look_idx = [n - 1 for n in LOOKS]
    t_pt = t_ppf(0.95, df)[..., None]
    t_bf = t_ppf(1 - 0.05 / len(LOOKS), df)[..., None]
    m = mix_mult(n_idx)[None, :, None]
    half_s = {}
    mults = {"P1": t_pt, "P4": m * np.ones_like(t_pt), "P3": t_bf, "P2": t_pt, "P0": t_pt}
    looks_mask = {"P1": np.ones(N, bool), "P4": np.ones(N, bool), "P3": np.isin(n_idx, LOOKS), "P2": np.isin(n_idx, LOOKS),
                  "P0": n_idx == LOOKS[0]}
    out = {}
    for pol, mult in mults.items():
        iv = interval(lr, se, mult, ok)
        on = ok & looks_mask[pol][None, :, None]
        miss = on & ((lr - mult * se > truth_lr) | (lr + mult * se < truth_lr))
        false = on & (iv["lo"] > 0)
        half = (iv["hi"] - iv["lo"]) / 2
        e = {"valid": on.any(axis=1), "ever_miss": miss.any(axis=1), "ever_false": false.any(axis=1)}
        if pol == "P1":
            e["ever_false_shown"] = (on & (iv["lo"] > 0) & (half <= D_HALF)).any(axis=1)
            for n in LOOKS:
                e[f"miss_at_{n}"] = miss[:, n - 1]
                e[f"valid_at_{n}"] = on[:, n - 1]
        half_s[pol] = half
        out[pol] = e
    wr = {}
    for n in LOOKS:
        both = ok[:, n - 1] & (half_s["P1"][:, n - 1] > 0)
        wr[n] = [float(np.median((half_s["P4"][:, n - 1, k] / half_s["P1"][:, n - 1, k])[both[:, k]])) if both[:, k].any() else None
                 for k in range(K)]
        wr[f"half_pointwise_{n}"] = [float(np.median(half_s["P1"][:, n - 1, k][ok[:, n - 1, k]])) if ok[:, n - 1, k].any() else None for k in range(K)]
    return out, wr


def g1_cell(pop: Population, view, rng, D, qidx):
    rt, rb = VIEW_ROLES[view]
    sp = sequential_paths(pop, view, N_SEQ, 0.5, rng, D, qidx)
    truth_s = np.zeros(len(Q)) if view == "aa" else pop.s_pop(rt, rb)
    truth_lr = np.log(1 - truth_s[qidx])
    null_q = np.array([view != "real" or abs(truth_s[qi]) <= NEAR_ZERO for qi in qidx])
    ev, wr = policy_events(sp, truth_lr)
    res = {}
    for pol, e in ev.items():
        res[pol] = {}
        for k, qi in enumerate(qidx):
            v = e["valid"][:, k]
            r = {"paths": int(v.sum()), "ever_miss": int((e["ever_miss"][:, k] & v).sum()), "ever_false": int((e["ever_false"][:, k] & v).sum()),
                 "null": bool(null_q[k])}
            if pol == "P1":
                r["ever_false_shown"] = int((e["ever_false_shown"][:, k] & v).sum())
                for n in LOOKS:
                    r[f"miss_at_{n}"] = int((e[f"miss_at_{n}"][:, k] & e[f"valid_at_{n}"][:, k]).sum())
                    r[f"valid_at_{n}"] = int(e[f"valid_at_{n}"][:, k].sum())
            res[pol][Q[qi]] = r
    res["width_ratio_p4_over_pointwise"] = {Q[qi]: {str(n): wr[n][k] for n in LOOKS} for k, qi in enumerate(qidx)}
    res["median_half_pointwise"] = {Q[qi]: {str(n): wr[f"half_pointwise_{n}"][k] for n in LOOKS} for k, qi in enumerate(qidx)}
    return res


def claim_g1(rows, q):
    """rows: list of {pop, view, res} ; q a gated quantity."""
    def agg(pol, null, key, pop=None):
        sel = [r["res"][pol][q] for r in rows if r["res"][pol][q]["null"] == null and (pop is None or r["pop"] == pop)]
        return rate(sum(x[key] for x in sel), sum(x["paths"] for x in sel))
    pops = sorted({r["pop"] for r in rows})
    out = {"P1_ever_false_null": agg("P1", True, "ever_false"), "P1_display_ever_false_null": agg("P1", True, "ever_false_shown"),
           "P1_ever_miss_nonnull": agg("P1", False, "ever_miss")}
    out["G1a"] = "CONFIRMED" if (out["P1_ever_false_null"] or 0) > G1A_MIN else "NOT CONFIRMED"
    wide = [r["res"]["width_ratio_p4_over_pointwise"][q].get(str(LOOKS[1])) for r in rows]
    wide = [w for w in wide if w is not None]
    out["P4_width_ratio_n48_median"] = float(np.median(wide)) if wide else None
    for pol in ("P0", "P2", "P3", "P4"):
        f, m = agg(pol, True, "ever_false"), agg(pol, False, "ever_miss")
        per_pop_f = {p: agg(pol, True, "ever_false", p) for p in pops}
        per_pop_m = {p: agg(pol, False, "ever_miss", p) for p in pops}
        ok = (f is not None and f <= G1_FALSE) and (m is None or m <= G1_MISS) \
            and all(v is None or v <= G1_POP_FALSE for v in per_pop_f.values()) and all(v is None or v <= G1_POP_MISS for v in per_pop_m.values())
        out[pol] = {"ever_false_null": f, "ever_miss_nonnull": m, "per_pop_false": per_pop_f, "per_pop_miss": per_pop_m, "meets_thresholds": ok}
    out["G1b_schedule_P3"] = "SUPPORTED" if out["P3"]["meets_thresholds"] else "NOT SUPPORTED"
    wr = out["P4_width_ratio_n48_median"]
    out["G1c_sequence_P4"] = "SUPPORTED" if out["P4"]["meets_thresholds"] and wr is not None and wr <= G1_WIDTH else "NOT SUPPORTED"
    return out


# ----------------------------------------------------------------------------- G2, G3 claims

def claim_g2(cells, q):
    coin = [c for c in cells if c["scheme"] == "coin" and abs(c["delta"] - math.log(2)) < 1e-9 and c["stats"].get(q)]
    cov = claim_cover(coin, q, min_n=NS_G2[0])
    ok = (cov["pooled_coverage"] is not None and cov["pooled_coverage"] >= COVER) \
        and (cov["false_saving_pooled"] is not None and cov["false_saving_pooled"] <= FALSE_MAX) \
        and all(v is None or v <= G2A_FALSE_POP for v in cov["false_saving_per_group"].values())
    ba = [c for c in cells if c["scheme"] == "ba" and abs(c["delta"] - math.log(1.5)) < 1e-9 and c["n"] == 24 and c["view"] == "aa"]
    pb = pooled([c["stats"][q] for c in ba])
    sig = rate(pb["n_false"] + pb["n_false_loss"], pb["n_ok"])
    alt = [c for c in cells if c["scheme"] == "alt" and abs(c["delta"] - math.log(2)) < 1e-9 and c["view"] == "aa"]
    pa = pooled([c["stats"][q] for c in alt])
    return {"G2a_randomization_survives_drift": "SUPPORTED" if ok else "NOT SUPPORTED", "G2a_detail": cov,
            "G2b_before_after_fails": "SUPPORTED" if sig is not None and sig >= G2B_MIN else "NOT SUPPORTED", "before_after_false_signal_rate_logx1.5_n24": sig,
            "alternating_false_signal_rate_log2": rate(pa["n_false"] + pa["n_false_loss"], pa["n_ok"])}


def claim_g3(cells, q):
    itt = [c for c in cells if c["o"] > 0 and abs(c["truth_itt"][q]) > NEAR_ZERO]
    pi = pooled([c["itt_vs_policy"][q] for c in itt])
    cov_itt = rate(pi["n_cov"], pi["n_ok"])
    at = [c for c in cells if c["o"] == 0.5 and abs(c["truth_full"][q]) > NEAR_ZERO]
    pa = pooled([c["at_vs_full"][q] for c in at])
    cov_at = rate(pa["n_cov"], pa["n_ok"])
    pf = pooled([c["itt_vs_full"][q] for c in at])
    return {"G3a_itt_covers_policy": "SUPPORTED" if cov_itt is not None and cov_itt >= G3A_MIN else "NOT SUPPORTED", "itt_coverage_of_policy_truth": cov_itt,
            "G3b_as_treated_biased": "SUPPORTED" if cov_at is not None and cov_at < G3B_MAX else "NOT SUPPORTED", "as_treated_coverage_of_full_effect_o05": cov_at,
            "itt_coverage_of_full_effect_o05": rate(pf["n_cov"], pf["n_ok"]), "cells_itt": len(itt), "cells_at": len(at)}


def claim_g4(cells, name, q):
    """Gates G4-1 (coverage), G4-2 (A/A false saving), G4-3 (width formula) for one mixed population."""
    cs = [c for c in cells if c["pop"] == name]
    cov = claim_cover(cs, q, min_n=NS_G4[0])
    fm = claim_formula(cs, q)
    return {"verdict": "SUPPORTED" if cov["coverage_ok"] and cov["false_ok"] and fm["ok"] else "NOT SUPPORTED", "G4_1_coverage": cov["coverage_ok"],
            "pooled_coverage": cov["pooled_coverage"], "worst_cell_coverage": cov["worst_cell_coverage"], "G4_2_false_saving": cov["false_ok"],
            "false_saving_pooled": cov["false_saving_pooled"], "G4_3_formula": fm["ok"], "formula_share_within_25pct": fm["share_within_25pct"],
            "coverage_among_shown": cov["coverage_among_shown"], "n_shown": cov["n_shown"]}


# ----------------------------------------------------------------------------- G3 cell

def g3_cell(pop: Population, n, o, rng, D, qidx):
    usd = QI["usd"]
    base_m = pop.mean["base"][:, usd]
    hard = base_m > np.median(base_m)
    idx = rng.integers(0, pop.U, size=(D, n))
    z = rng.random((D, n)) < 0.5
    override = (~z) & hard[idx] & (rng.random((D, n)) < o)
    d = z | override
    Y = observe(pop, idx, d, "cand", "base", rng)
    est_itt, est_at = h0_batch(Y, z), h0_batch(Y, d)
    s_full = pop.s_pop("cand", "base")
    m_t, m_b = pop.mean["cand"], pop.mean["base"]
    m_z0 = (1 - o * hard[:, None]) * m_b + o * hard[:, None] * m_t
    s_itt = 1 - m_t.mean(0) / m_z0.mean(0)
    return {"itt_vs_policy": cell_stats(est_itt, s_itt, qidx), "itt_vs_full": cell_stats(est_itt, s_full, qidx),
            "at_vs_full": cell_stats(est_at, s_full, qidx), "truth_itt": {Q[qi]: float(s_itt[qi]) for qi in qidx},
            "truth_full": {Q[qi]: float(s_full[qi]) for qi in qidx},
            "override_share_of_holdout": float(((override & ~z).sum()) / max((~z).sum(), 1)), "hard_units": int(hard.sum()), "units": int(pop.U)}


# ----------------------------------------------------------------------------- G5

def g5_cell(sigma_task, R, n, rng, D, p=0.5, sigma_run=SIGMA_RUN):
    size = np.exp(sigma_task * rng.standard_normal((D, n)) - sigma_task ** 2 / 2)
    noise = np.exp(sigma_run * rng.standard_normal((D, n)) - sigma_run ** 2 / 2)
    is_t = rng.random((D, n)) < p
    Y = (size * noise * np.where(is_t, R, 1.0))[..., None]
    est = h0_batch(Y, is_t)
    truth = np.array([1 - R])
    ok, lo, hi = est["ok"][:, 0], est["lo"][:, 0], est["hi"][:, 0]
    cv = math.sqrt(math.exp(sigma_task ** 2 + sigma_run ** 2) - 1)
    return {"sigma_task": sigma_task, "R": R, "n": n, "draws": D, "n_ok": int(ok.sum()), "coverage": float((ok & (lo <= truth[0]) & (truth[0] <= hi)).sum() / ok.sum()),
            "false_saving": float((ok & (lo > 0)).sum() / ok.sum()), "median_half": float(np.median(((hi - lo) / 2)[ok])),
            "analytic_half": analytic_half(R, cv, cv, n, p), "cv": cv}


def claim_g5(cells):
    gated = [c for c in cells if c["sigma_task"] in G5_GATED_SIGMA]
    cov_ok = all(G5_COV[0] <= c["coverage"] <= G5_COV[1] for c in gated if c["R"] != 1.0)
    fa_ok = all(G5_FALSE[0] <= c["false_saving"] <= G5_FALSE[1] for c in gated if c["R"] == 1.0)
    heavy = [c for c in cells if c["sigma_task"] == max(SIGMA_TASK) and c["R"] != 1.0 and c["n"] == 24]
    return {"G5a": "SUPPORTED" if cov_ok and fa_ok else "NOT SUPPORTED", "coverage_ok": cov_ok, "false_saving_ok": fa_ok,
            "G5b_heavy_tail_n24_coverage": heavy[0]["coverage"] if heavy else None,
            "G5b_prediction_below_0.86": bool(heavy and heavy[0]["coverage"] < G5_COV[0])}


# ----------------------------------------------------------------------------- score

def score(runs, draws=DRAWS, draws_g5=DRAWS_G5):
    pool = r5.Pool(runs, be.task_features())
    pops = build_populations(pool)
    names = [n for n in list(SETS) + ["MIX-FIX", "MIX-ALL"] if n in pops and "real" in pops[n]]
    k = 0

    def rng_next():
        nonlocal k
        k += 1
        return np.random.default_rng(be.SEED + SEED_STEP * k)

    meta = {n: {"units": pops[n]["real"].U, "saving": {q: float(pops[n]["real"].s_pop("cand", "base")[QI[q]]) for q in Q},
                "cv_cand": {q: float(pops[n]["real"].session_cv("cand")[QI[q]]) for q in GATED_Q},
                "cv_base": {q: float(pops[n]["real"].session_cv("base")[QI[q]]) for q in GATED_Q}} for n in names}
    # G0
    g0 = []
    for name in SETS:
        if name not in pops:
            continue
        for scheme in ("exact", "coin"):
            for n in NS_G0:
                for p in PS:
                    for view in VIEW_ROLES:
                        if view not in pops[name]:
                            continue
                        row = coverage_cell(pops[name][view], view, n, p, scheme, rng_next(), draws, replace=False)
                        g0.append({"pop": name, "scheme": scheme, "n": n, "p": p, "view": view, **row})
    claims_g0 = {sch: {q: claim_cover([c for c in g0 if c["scheme"] == sch], q) for q in GATED_Q} for sch in ("exact", "coin")}
    # G1
    qidx = [QI[q] for q in GATED_Q]
    g1 = []
    for name in names:
        for view in VIEW_ROLES:
            if view in pops[name]:
                g1.append({"pop": name, "view": view, "res": g1_cell(pops[name][view], view, rng_next(), draws, qidx)})
    claims_g1 = {q: claim_g1(g1, q) for q in GATED_Q}
    # G2
    g2 = []
    for name in names:
        for n in NS_G2:
            for delta in DELTAS:
                for scheme in SCHEMES:
                    for view in ("real", "aa"):
                        row = coverage_cell(pops[name][view], view, n, 0.5, scheme, rng_next(), draws, replace=True, delta=delta, qidx=qidx)
                        g2.append({"pop": name, "n": n, "p": 0.5, "delta": delta, "scheme": scheme, "view": view, **row})
    claims_g2 = {q: claim_g2(g2, q) for q in GATED_Q}
    # G3
    g3 = []
    for name in list(FIXTURE_SETS) + ["MIX-FIX", "MIX-ALL"]:
        if name not in pops:
            continue
        for n in NS_G2:
            for o in OVERRIDES:
                row = g3_cell(pops[name]["real"], n, o, rng_next(), draws, qidx)
                g3.append({"pop": name, "n": n, "o": o, **row})
    claims_g3 = {q: claim_g3(g3, q) for q in GATED_Q}
    # G4
    g4 = []
    for name in ("MIX-FIX", "MIX-ALL"):
        if name not in pops:
            continue
        for n in NS_G4:
            for p in PS:
                for view in ("real", "aa"):
                    row = coverage_cell(pops[name][view], view, n, p, "coin", rng_next(), draws, replace=True, qidx=qidx)
                    g4.append({"pop": name, "scheme": "coin", "n": n, "p": p, "view": view, **row})
    claims_g4 = {name: {q: claim_g4(g4, name, q) for q in GATED_Q} for name in ("MIX-FIX", "MIX-ALL") if name in pops}
    planning = {}
    for name in names:
        pp = pops[name]["real"]
        for q in GATED_Q:
            R, cv_t, cv_b = float(pp.ratio("cand", "base")[QI[q]]), float(pp.session_cv("cand")[QI[q]]), float(pp.session_cv("base")[QI[q]])
            planning.setdefault(name, {})[q] = {"saving": 1 - R, "cv_cand": cv_t, "cv_base": cv_b,
                                                **{f"sessions_for_{int(h * 100)}pts_p{int(pp_ * 100)}": r5.tasks_needed(R, cv_t, cv_b, pp_, h) for h in (0.10, 0.05) for pp_ in PS}}
    # G5
    g5 = [g5_cell(s, R, n, rng_next(), draws_g5) for s in SIGMA_TASK for R in RATIOS for n in NS_G4]
    claims_g5 = claim_g5(g5)
    return {"draws": draws, "draws_g5": draws_g5, "populations": meta, "planning": planning,
            "claims": {"G0": claims_g0, "G1": claims_g1, "G2": claims_g2, "G3": claims_g3, "G4": claims_g4, "G5": claims_g5},
            "g0": g0, "g1": g1, "g2": g2, "g3": g3, "g4": g4, "g5": g5, "cells_simulated": k,
            "constants": {"alpha": ALPHA, "rho": RHO, "looks": list(LOOKS), "n_seq": N_SEQ, "deltas": list(DELTAS), "overrides": list(OVERRIDES)}}


def run(out_path: Path | None, draws=DRAWS, draws_g5=DRAWS_G5):
    result = r5._clean(score(r4.load_all(), draws, draws_g5))
    plan = be.HERE / "PLAN-baseline-estimate.md"
    result |= {"plan": "bench/optimizer_lab/PLAN-baseline-estimate.md (addendum G)", "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
               "runs_file_sha256": hashlib.sha256(r3.RUNS_FILE.read_bytes()).hexdigest(),
               "code_sha256": {n: hashlib.sha256((be.HERE / n).read_bytes()).hexdigest()
                               for n in ("baseline_estimate.py", "baseline_estimate_r3.py", "baseline_estimate_r4.py", "baseline_estimate_r5.py",
                                         "baseline_estimate_r6.py")}}
    if out_path:
        out_path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--draws-g5", type=int, default=DRAWS_G5)
    a = ap.parse_args(argv)
    res = run(a.out, a.draws, a.draws_g5)
    print(json.dumps(res["claims"], indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
