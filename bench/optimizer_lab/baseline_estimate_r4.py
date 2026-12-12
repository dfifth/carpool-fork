"""Round 4 of the baseline estimate: a model-derived estimator (E8), a published interval method (hierarchical jackknife+), a derivation check and a placebo.
Registered in addendum E of PLAN-baseline-estimate.md before this file existed. Offline: no model call, no spend.

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r4 --out bench/optimizer_lab/results/baseline-estimate-r4.json

Model (log scale, one quantity): baseline B_g = m + a_g + noise; one Carpool run T = m + tau + a_g + noise. The best linear predictor of B from T has slope
w = Cov(B,T) / Var(T) and error variance Var(B) - Cov^2 / Var(T). w = 0 is the median (E0), w = 1 is the paired ratio (E1w).
E8 estimates w by least squares on the same-set training groups (clipped to [0, 1], it is a variance ratio).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate as be
from bench.optimizer_lab import baseline_estimate_r2 as r2
from bench.optimizer_lab import baseline_estimate_r3 as r3

LARGE = ("FIX-1T", "FIX-SEQ", "FIX-1RUN", "FIX-C3")      # sets with at least 5 groups (addendum E)
NEW = ("E8", "E8u")
ALPHA = 0.05                                               # per side: the jackknife+ guarantee is 1 - 2 alpha = 90%
S1_FACTOR, S2_MARGIN_PTS, S3_COVER, S4_FALSE = 1.15, 1.0, 0.85, 0.05
J2_COVER, J3_RATIO, J_MIN_GROUPS = 0.85, 1.25, 20
P1_MIN_SETS, P2_MARGIN_PTS, SHUFFLES = 3, 1.0, 10
GATED_Q = ("usd", "total")
TESTS = r3.TESTS


# ----------------------------------------------------------------------------- E8

class Data4(r2.Data2):
    def __init__(self, runs, features=None):
        super().__init__(runs, features)
        self._fit8: dict = {}

    def pool(self, est, s, excl, allow=None):
        if est in NEW:
            return super().pool("E3", s, excl, allow)        # same-set pool, as E1w and E3
        return super().pool(est, s, excl, allow)

    def _rows8(self, s, q, excl, allow):
        xs, ys, groups = [], [], set()
        for k in self.pool("E8", s, excl, allow):
            e = self.g[k]
            eng = [r for r in e["cand"] if r["engaged"]]
            if not e["base"] or not eng:
                continue
            y = math.log(self.mean(k, "base", q))
            for r in eng:
                xs.append(math.log(r[q]))
                ys.append(y)
            groups.add(k)
        return xs, ys, groups

    def _e8_fit(self, s, q, excl, allow):
        key = (s, q, frozenset(excl), None if allow is None else frozenset(allow))
        if key not in self._fit8:
            xs, ys, groups = self._rows8(s, q, excl, allow)
            fit = None
            if len(groups) >= 3:
                x, y = np.array(xs), np.array(ys)
                xb, yb = float(x.mean()), float(y.mean())
                sxx = float(((x - xb) ** 2).sum())
                w = 0.0 if sxx < 1e-12 else float(((x - xb) * (y - yb)).sum() / sxx)
                fit = (yb, xb, min(1.0, max(0.0, w)), len(groups))
            self._fit8[key] = fit
        return self._fit8[key]

    def point(self, est, s, c, q, excl, allow=None):
        if est not in NEW:
            return super().point(est, s, c, q, excl, allow)
        if est == "E8" and not c["engaged"]:
            return c[q], len(self._rows8(s, q, excl, allow)[2])
        fit = self._e8_fit(s, q, excl, allow)
        if fit is None:
            return None, 0
        yb, xb, w, n = fit
        return float(math.exp(yb + w * (math.log(c[q]) - xb))), n


# ----------------------------------------------------------------------------- hierarchical jackknife+ (Lee, Barber, Willett, arXiv 2306.06342, eq. 20)

def wquantile_upper(vals, wts, level):
    """Smallest t with total weight of values <= t at least `level`; None (= +infinity) when the finite mass is below the level.
    The finite mass is K/(K+1) because 1/(K+1) sits at +infinity."""
    vals, wts = np.asarray(vals, float), np.asarray(wts, float)
    order = np.argsort(vals, kind="stable")
    cum = np.cumsum(wts[order])
    if cum[-1] < level - 1e-12:
        return None
    return float(vals[order][int(np.searchsorted(cum, level - 1e-12))])


def jackknife_plus(preds, resids, level=1 - ALPHA):
    """preds[k]: model without group k, at the test input (log scale). resids[k]: absolute residuals of group k under the same model.
    Weights 1/((K+1) N_k) per observation. Returns (lo, hi) on the log scale or None when a quantile is infinite."""
    K = len(preds)
    vals_hi, vals_lo, wts = [], [], []
    for p, rs in zip(preds, resids):
        for r in rs:
            vals_hi.append(p + r)
            vals_lo.append(r - p)                # negated lower values: lo = -Q_level(r - p)
            wts.append(1.0 / ((K + 1) * len(rs)))
    if not wts:
        return None
    hi, t = wquantile_upper(vals_hi, wts, level), wquantile_upper(vals_lo, wts, level)
    if hi is None or t is None:
        return None
    return -t, hi


def jk_rows(data: Data4, est, only_sets=LARGE, quantities=GATED_Q):
    """Point estimates as in be.cases, with the jackknife+ range in place of the log-t range. Rows are shaped like be.cases rows."""
    out, cache = [], {}
    for (s, g), e in sorted(data.g.items()):
        if not e["base"] or s not in only_sets:
            continue
        excl = be.exclusion(data, g)
        keys = [k for k in data.pool(est, s, excl) if data.g[k]["base"]]
        for ci, c in enumerate(e["cand"] + e["null"]):
            null = c["role"] == "null"
            for q in quantities:
                p, n = data.point(est, s, c, q, excl)
                if p is None:
                    continue
                bs = data.vals((s, g), "base", q)
                bbar = float(np.mean(bs))
                row = {"set": s, "group": g, "cid": ci, "est": est, "q": q, "null": null, "engaged": c["engaged"], "n_train": n,
                       "cand": c[q], "point": p, "base_mean": bbar, "rel_err": (p - bbar) / bbar, "s_pred": 1 - c[q] / p,
                       "s_true": 1 - c[q] / bbar, "s_unit": 1 - float(np.mean([r[q] for r in e[c["role"]]])) / bbar}
                iv = None
                if len(keys) >= 19:
                    preds, resids = [], []
                    for k in keys:
                        ex = excl | {k[1]}
                        pk, _ = data.point(est, s, c, q, ex)
                        if pk is None:
                            continue
                        ck = (g, q, k)
                        if ck not in cache:
                            ek = data.g[k]
                            inputs = ek["cand"] + ek["null"] if est != "E0" else [None]
                            rs = []
                            for ckc in inputs:
                                pp, _ = data.point(est, k[0], ckc if ckc is not None else {"group": k[1], "engaged": False}, q, ex)
                                if pp is None:
                                    continue
                                rs += [abs(math.log(b) - math.log(pp)) for b in data.vals(k, "base", q)]
                            cache[ck] = rs
                        if cache[ck]:
                            preds.append(math.log(pk))
                            resids.append(cache[ck])
                    if len(preds) >= 19:
                        iv = jackknife_plus(preds, resids)
                row["abstain"] = iv is None
                if iv:
                    lo, hi = math.exp(iv[0]), math.exp(iv[1])
                    row.update(lo=lo, hi=hi, cover=float(np.mean([lo <= b <= hi for b in bs])), s_lo=1 - c[q] / lo, s_hi=1 - c[q] / hi, ratio_width=hi / lo)
                out.append(row)
    return out


# ----------------------------------------------------------------------------- derivation check

def components(data: Data4, s, q):
    """Sample moments of the model for one set and quantity: V_B, V_T, C over (group, engaged Carpool run) pairs, the run-reliability ICC from
    baseline-like runs (baseline and repeat runs), and the predicted error variance of w = 0, w = 1 and the fitted slope."""
    xs, ys = [], []
    for k, e in data.g.items():
        if k[0] != s or not e["base"]:
            continue
        eng = [r for r in e["cand"] if r["engaged"]]
        if not eng:
            continue
        y = math.log(data.mean(k, "base", q))
        for r in eng:
            xs.append(math.log(r[q]))
            ys.append(y)
    x, y = np.array(xs), np.array(ys)
    yg = np.array([math.log(data.mean(k, "base", q)) for k, e in data.g.items() if k[0] == s and e["base"] and any(r["engaged"] for r in e["cand"])])
    vb, vt = float(np.var(yg, ddof=1)), float(np.var(x, ddof=1))
    c = float(np.cov(x, y, ddof=1)[0, 1])
    w = min(1.0, max(0.0, c / vt)) if vt > 1e-12 else 0.0
    pred = {"E0": vb, "E1w": vt + vb - 2 * c, "E8": vb - 2 * w * c + w * w * vt}
    groups = [[math.log(r[q]) for r in e["base"] + e["null"]] for k, e in data.g.items() if k[0] == s and len(e["base"] + e["null"]) >= 2]
    within = [np.var(v, ddof=1) for v in groups]
    se2 = float(np.mean(within))
    nbar = float(np.mean([len(v) for v in groups]))
    var_means = float(np.var([np.mean(v) for v in groups], ddof=1))
    sa2 = max(var_means - se2 / nbar, 0.0)
    return {"groups": int(len(yg)), "pairs": int(len(x)), "V_B": vb, "V_T": vt, "C": c, "w_moment": c / vt if vt > 1e-12 else None, "w_clipped": w,
            "predicted_error_variance": pred, "runs_per_group_for_icc": nbar, "icc_single_run": sa2 / (sa2 + se2) if sa2 + se2 > 0 else None,
            "sd_run_noise_log": math.sqrt(se2)}


def realised_msle(rows_by_est, s, q):
    out = {}
    for e, rows in rows_by_est.items():
        r = [x for x in rows if x["set"] == s and x["q"] == q and not x["null"] and x["engaged"]]
        out[e] = float(np.mean([math.log(x["point"] / x["base_mean"]) ** 2 for x in r])) if r else None
    return out


# ----------------------------------------------------------------------------- placebo

def shuffled_runs(runs, seed, sets=LARGE):
    """Within each set, give each group the Carpool and repeat runs of a different group (a shuffle with no fixed point), keeping the baseline runs in place."""
    rng = np.random.default_rng(seed)
    out = [dict(r) for r in runs]
    for s in sets:
        groups = sorted({r["group"] for r in runs if r["set"] == s and r["role"] == "base"})
        order = [int(i) for i in rng.permutation(len(groups))]       # a random cyclic shift of a random order: no group keeps its own runs
        shift = int(rng.integers(1, len(groups))) if len(groups) > 1 else 0
        remap = {groups[order[i]]: groups[order[(i + shift) % len(groups)]] for i in range(len(groups))}
        for r in out:
            if r["set"] == s and r["role"] != "base" and r["group"] in remap:
                r["group"] = remap[r["group"]]
    return out


def _clear_residual_cache():
    be.Data.residuals.__defaults__[-1].clear()


def savings_err(rows, q):
    r = [x for x in rows if x["q"] == q]
    return 100 * float(np.mean([abs(x["s_pred"] - x["s_true"]) for x in r])) if r else None


def placebo(runs, shuffles=SHUFFLES):
    diffs = {q: [] for q in GATED_Q}
    for i in range(shuffles):
        _clear_residual_cache()
        d = Data4(shuffled_runs(runs, be.SEED + i), be.task_features())
        r0, r8 = be.cases(d, "E0", only_sets=LARGE), be.cases(d, "E8", only_sets=LARGE)
        for q in GATED_Q:
            diffs[q].append(savings_err(r8, q) - savings_err(r0, q))
        del d
    _clear_residual_cache()
    return {q: {"mean_E8_minus_E0_pts": float(np.mean(v)), "per_shuffle": [round(x, 3) for x in v],
                "passes": bool(np.mean(v) >= -P2_MARGIN_PTS)} for q, v in diffs.items()}


# ----------------------------------------------------------------------------- scoring

def by_set(rows, q):
    return {s: savings_err([x for x in rows if x["set"] == s], q) for s in LARGE if any(x["set"] == s and x["q"] == q for x in rows)}


def claim_s(q, sc, tests, groups):
    e0, e1, e8 = (sc[k] for k in ("E0", "E1w", "E8"))
    per0, per1, per8 = by_set(e0, q), by_set(e1, q), by_set(e8, q)
    s1_detail = {s: {"E8": per8[s], "E0": per0[s], "E1w": per1[s], "limit": S1_FACTOR * min(per0[s], per1[s])} for s in per8}
    ok = {"S1_tracking": all(v["E8"] <= v["limit"] for v in s1_detail.values()) and set(per8) == set(LARGE)}
    p8, p0 = savings_err(e8, q), savings_err(e0, q)
    ok["S2_not_worse_than_E0"] = p8 - p0 <= S2_MARGIN_PTS
    iv = [x for x in e8 if x["q"] == q and not x["abstain"]]
    cov = float(np.mean([x["cover"] for x in iv])) if iv else None
    ok["S3_coverage"] = cov is not None and cov >= S3_COVER
    nul = [x for x in sc["E8u"] if x["q"] == q and x["null"] and not x["abstain"]]
    fs = float(np.mean([x["s_lo"] > 0 for x in nul])) if nul else None
    ok["S4_silent_on_null"] = len(nul) >= 10 and fs is not None and fs <= S4_FALSE
    ok["S5_groups"] = groups >= 20
    core = ok["S1_tracking"] and ok["S2_not_worse_than_E0"] and ok["S3_coverage"] and ok["S5_groups"]
    verdict = "SUPPORTED" if core and ok["S4_silent_on_null"] else "CANDIDATE" if core else "NOT SUPPORTED"
    return {"gates": ok, "verdict": verdict, "savings_err_pts_by_set": s1_detail, "pooled_savings_err_pts": {"E8": p8, "E0": p0, "E1w": savings_err(e1, q)},
            "E8_coverage": cov, "E8u_null_cases_with_range": len(nul), "E8u_false_savings_rate": fs}


def claim_j(q, logt_rows, jk):
    a = {(x["set"], x["group"], x["cid"]): x for x in logt_rows if x["q"] == q and not x["abstain"]}
    iv = [x for x in jk if x["q"] == q and not x["abstain"]]
    total = [x for x in jk if x["q"] == q]
    cov = float(np.mean([x["cover"] for x in iv])) if iv else None
    ratios = [math.log(x["ratio_width"]) / math.log(a[(x["set"], x["group"], x["cid"])]["ratio_width"]) for x in iv
              if (x["set"], x["group"], x["cid"]) in a and a[(x["set"], x["group"], x["cid"])]["ratio_width"] > 1.0000001]
    ratio = float(np.median(ratios)) if ratios else None
    groups = len({x["group"] for x in iv})
    ok = {"J2_coverage": cov is not None and cov >= J2_COVER, "J3_width_vs_logt": ratio is not None and ratio <= J3_RATIO, "groups_with_range": groups >= J_MIN_GROUPS}
    return {"gates": ok, "verdict": "USABLE" if all(ok.values()) else "NOT USABLE", "J1_share_of_cases_with_range": len(iv) / len(total) if total else None,
            "coverage": cov, "median_log_width_ratio_vs_logt": ratio, "groups_with_range": groups, "sets_with_range": sorted({x["set"] for x in iv}),
            "median_savings_width_pts": 100 * float(np.median([x["s_hi"] - x["s_lo"] for x in iv])) if iv else None}


def score(runs: list[dict], placebo_shuffles=SHUFFLES):
    data = Data4(runs, be.task_features())
    ests = ("E0", "E1w", "E3", "E8", "E8u")
    sc = {e: be.cases(data, e, only_sets=LARGE) for e in ests}
    groups = len({x["group"] for x in sc["E0"]})
    tests = {}
    for label, q, key in TESTS:
        d, p, g = be.cluster_p([x for x in sc["E8"] if x["q"] == q], [x for x in sc["E0"] if x["q"] == q], key)
        tests[f"E8|{label}"] = {"mean_diff": d, "p": p, "groups": g}
    sig = be.bh({k: v["p"] for k, v in tests.items()})
    for k in tests:
        tests[k]["bh_significant"] = bool(sig[k])
        tests[k]["superior"] = bool(sig[k] and tests[k]["mean_diff"] < 0)
    claim = {q: claim_s(q, sc, tests, groups) for q in GATED_Q}
    jk = {e: jk_rows(data, e) for e in ("E0", "E8")}
    cj = {e: {q: claim_j(q, sc[e], jk[e]) for q in GATED_Q} for e in jk}
    comp = {s: {q: components(data, s, q) for q in ("usd", "total", "output")} for s in LARGE}
    p1 = {}
    for q in ("usd", "total", "output"):
        agree, detail = 0, {}
        for s in LARGE:
            real = realised_msle({e: sc[e] for e in ("E0", "E1w", "E8")}, s, q)
            pred = comp[s][q]["predicted_error_variance"]
            pb, rb = min(pred, key=pred.get), min(real, key=real.get)
            detail[s] = {"predicted_best": pb, "realised_best": rb, "predicted": pred, "realised_msle": real}
            agree += pb == rb
        p1[q] = {"sets_agreeing": agree, "of": len(LARGE), "passes": agree >= P1_MIN_SETS, "by_set": detail}
    metrics = {e: {q: {s: be.summarize([x for x in sc[e] if x["set"] == s], q) for s in LARGE} | {"ALL": be.summarize(sc[e], q)} for q in ("output", "total", "usd")}
               for e in ests}
    return {"groups": groups, "sets": list(LARGE), "claim_S_E8": claim, "tests_E8_vs_E0": tests, "claim_J": cj,
            "derivation_check_P1": p1, "variance_components": comp, "placebo_P2": placebo(runs, placebo_shuffles) if placebo_shuffles else None,
            "metrics": metrics}


def load_all():
    rows = json.loads(r3.RUNS_FILE.read_text())["per_run"]
    fresh, _ = r3.load_fresh(rows)
    return be.load_runs() + fresh


def run(out_path: Path | None, shuffles=SHUFFLES):
    result = score(load_all(), shuffles)
    plan = be.HERE / "PLAN-baseline-estimate.md"
    result |= {"plan": "bench/optimizer_lab/PLAN-baseline-estimate.md (addendum E)", "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
               "runs_file_sha256": hashlib.sha256(r3.RUNS_FILE.read_bytes()).hexdigest(),
               "code_sha256": {n: hashlib.sha256((be.HERE / n).read_bytes()).hexdigest()
                               for n in ("baseline_estimate.py", "baseline_estimate_r2.py", "baseline_estimate_r3.py", "baseline_estimate_r4.py")}}
    if out_path:
        out_path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--shuffles", type=int, default=SHUFFLES)
    a = ap.parse_args(argv)
    r = run(a.out, a.shuffles)
    if not a.out:
        print(json.dumps({k: r[k] for k in ("claim_S_E8", "claim_J")}, indent=1)[:4000])


if __name__ == "__main__":
    main()
