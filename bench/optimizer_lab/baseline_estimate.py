"""Offline estimate of one session's no-Carpool baseline (rules: PLAN-baseline-estimate.md).

Reads only the aggregate run records committed in results/ and the fixture files. No model calls, no prompts or replies.

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate --out bench/optimizer_lab/results/baseline-estimate.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIXTURES = HERE / "fixtures"
QUANTITIES = ("output", "cache_read", "uncached", "total", "usd")
GATED = ("total", "usd")
SETS = ("PUB-HELP", "PUB-NULL", "FIX-1T", "FIX-SEQ", "FIX-1RUN")
ESTIMATORS = ("E0", "E1w", "E1x", "E2", "E3", "E4")
SEED = 20261210
DRAWS = 20000
T95 = {2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812, 11: 1.796,
       12: 1.782, 13: 1.771, 14: 1.761, 15: 1.753, 16: 1.746, 17: 1.740, 18: 1.734, 19: 1.729, 20: 1.725,
       21: 1.721, 22: 1.717, 23: 1.714, 24: 1.711, 25: 1.708, 26: 1.706, 27: 1.703, 28: 1.701, 29: 1.699,
       30: 1.697, 40: 1.684, 60: 1.671, 120: 1.658}
GRID = (1, 2, 3, 4, 6, 8, 12, 20)


def t95(df: int) -> float:
    """Student's t, 0.95 quantile, from the fixed table (df rounded down); 1.645 beyond 120."""
    if df > 120:
        return 1.645
    return T95[max(k for k in T95 if k <= max(df, 2))]


# ----------------------------------------------------------------------------- data

def _run(set_, group, family, role, rep, output, cache_read, u, usd, engaged=False, calls=None):
    return {"set": set_, "group": group, "family": family, "role": role, "rep": rep, "output": output,
            "cache_read": cache_read, "uncached": u - output, "total": u + cache_read, "usd": usd,
            "engaged": engaged, "calls": calls}


def _fixture_usd(u, output, cache_read):
    return 4e-6 * (1.25 * (u - output) + 0.05 * cache_read + 5 * output)


def u_calls(session: dict) -> int:
    return session["usage"]["calls"]


def load_runs(res: Path = RES) -> list[dict]:
    runs = []
    for name, set_ in (("public-helper-schedule.json", "PUB-HELP"), ("public-plugin-test.json", "PUB-NULL")):
        for s in json.loads((res / name).read_text())["full_run"]["sessions"]:
            u = s["usage"]
            role = {"off": "base", "on": "cand"}[s["arm"]]
            engaged = role == "cand" and (s["messages"] >= 1 or len(s["skills"]) >= 1)
            runs.append(_run(set_, s["batch"], "public", role, s["index"], u["output"], u["cache_read"], u["U"],
                             s["cost_usd"], engaged, u_calls(s)))
    for name, family in (("one-task-sessions.json", "bugfix"), ("one-task-implement.json", "implement")):
        seen = {}
        for r in json.loads((res / name).read_text())["per_run"]:
            role = {"default": "base", "low": "cand"}[r["arm"]]
            rep = seen[(r["task"], role)] = seen.get((r["task"], role), -1) + 1
            runs.append(_run("FIX-1T", r["task"], family, role, rep, r["output"], r["cache_read"], r["U"],
                             _fixture_usd(r["U"], r["output"], r["cache_read"]), role == "cand", r["calls"]))
    for r in json.loads((res / "seq-sessions-implement.json").read_text())["per_task_run"]:
        role = {"default": "base", "low": "cand"}[r["arm"]]
        runs.append(_run("FIX-SEQ", r["task"], "implement", role, int(r["session"][1:]), r["output"], r["cache_read"],
                         r["U"], _fixture_usd(r["U"], r["output"], r["cache_read"]), role == "cand", r["calls"]))
    for name, family in (("live-effort-seq.json", "bugfix"), ("live-effort-confirm-implement.json", "implement"),
                         ("live-effort-confirm-bugfix_large.json", "bugfix"), ("setup-live.json", "bugfix")):
        for r in json.loads((res / name).read_text())["per_task"]:
            role = {"default": "base", "low": "cand", "repeat": "null"}[r["arm"]]
            runs.append(_run("FIX-1RUN", r["task"], family, role, 0, r["output"], r["cache_read"], r["U"],
                             _fixture_usd(r["U"], r["output"], r["cache_read"]), role == "cand", r["calls"]))
    return runs


def task_features(fixtures: Path = FIXTURES) -> dict[str, tuple[float, float]]:
    """(log source lines, log test functions) per fixture task, from the committed fixture files."""
    out = {}
    for d in sorted(fixtures.iterdir()):
        if not d.is_dir():
            continue
        for t in sorted(d.iterdir()):
            sol, tst = t / "solution.py", t / "test_solution.py"
            if sol.is_file() and tst.is_file():
                lines = len(sol.read_text().splitlines())
                tests = tst.read_text().count("def test_")
                out[t.name] = (math.log(max(lines, 1)), math.log(max(tests, 1)))
    return out


class Data:
    def __init__(self, runs: list[dict], features: dict | None = None):
        self.runs = runs
        self.features = features or {}
        self.g: dict[tuple, dict] = {}
        self._mean: dict[tuple, float] = {}
        self._ratio: dict[tuple, float | None] = {}
        for r in runs:
            e = self.g.setdefault((r["set"], r["group"]), {"base": [], "cand": [], "null": [], "family": r["family"]})
            e[r["role"]].append(r)

    def vals(self, key, role, q):
        return [r[q] for r in self.g[key][role]]

    def mean(self, key, role, q):
        k = (key, role, q)
        if k not in self._mean:
            self._mean[k] = float(np.mean(self.vals(key, role, q)))
        return self._mean[k]

    # -- training pools -------------------------------------------------------
    def pool(self, est, s, excl, allow=None):
        keys = []
        for key in self.g:
            ss, gid = key
            if gid in excl or (allow is not None and key not in allow):
                continue
            if est in ("E0", "E1w", "E3"):
                ok = ss == s
            elif est in ("E1x", "E4"):
                ok = ss != s
            else:  # E2
                ok = ss.startswith("FIX") and gid in self.features
            if ok:
                keys.append(key)
        return keys

    def _ratios(self, keys, q):
        out = []
        for key in keys:
            e = self.g[key]
            if e["base"] and e["cand"]:
                if (key, q) not in self._ratio:
                    self._ratio[(key, q)] = self.mean(key, "base", q) / self.mean(key, "cand", q)
                out.append((key[0], self._ratio[(key, q)]))
        return out

    # -- point estimates ------------------------------------------------------
    def point(self, est, s, c, q, excl, allow=None):
        """(estimate of the baseline, number of training groups) or (None, 0) if the estimator does not apply."""
        if est == "E0":
            keys = [k for k in self.pool("E0", s, excl, allow) if self.g[k]["base"]]
            if not keys:
                return None, 0
            return float(np.median([v for k in keys for v in self.vals(k, "base", q)])), len(keys)
        if est == "E1w":
            rs = self._ratios(self.pool("E1w", s, excl, allow), q)
            if not rs:
                return None, 0
            return float(np.median([r for _, r in rs])) * c[q], len(rs)
        if est in ("E1x", "E4"):
            if est == "E4" and not c["engaged"]:
                keys = [k for k in self.pool("E1x", s, excl, allow) if self._ratios([k], q)]
                return c[q], len(keys)
            rs = self._ratios(self.pool("E1x", s, excl, allow), q)
            if not rs:
                return None, 0
            by_set = {}
            for ss, r in rs:
                by_set.setdefault(ss, []).append(r)
            return float(np.median([np.median(v) for v in by_set.values()])) * c[q], len(rs)
        if est == "E2":
            return self._e2(c["group"], q, excl, allow)
        if est == "E3":
            p0, n0 = self.point("E0", s, c, q, excl, allow)
            p1, n1 = self.point("E1w", s, c, q, excl, allow)
            if p0 is None or p1 is None:
                return None, 0
            w0 = self.e3_weight(s, q, excl, allow)
            return math.exp(w0 * math.log(p0) + (1 - w0) * math.log(p1)), n1
        raise ValueError(est)

    def _e2(self, group, q, excl, allow):
        if group not in self.features:
            return None, 0
        keys = self.pool("E2", "FIX", excl, allow)
        keys = [k for k in keys if self.g[k]["base"]]
        if len(keys) < 2:
            return None, 0
        X, y, seen = [], [], []
        for k in keys:
            for v in self.vals(k, "base", q):
                X.append(self.features[k[1]])
                y.append(math.log(v))
        X, y = np.array(X), np.array(y)
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-9] = 1.0
        Z = (X - mu) / sd
        Zc = np.hstack([np.ones((len(Z), 1)), Z])
        pen = np.eye(Zc.shape[1])
        pen[0, 0] = 0.0
        beta = np.linalg.solve(Zc.T @ Zc + 1.0 * pen, Zc.T @ y)
        z = (np.array(self.features[group]) - mu) / sd
        return float(math.exp(beta[0] + z @ beta[1:])), len({k for k in keys})

    def e3_weight(self, s, q, excl, allow=None):
        keys = [k for k in self.pool("E3", s, excl, allow) if self.g[k]["base"] and self.g[k]["cand"]]
        if len(keys) < 2:
            return 0.5
        e0, e1 = [], []
        for k in keys:
            ex = excl | {k[1]}
            c = {q: self.mean(k, "cand", q)}
            b = self.mean(k, "base", q)
            p0, _ = self.point("E0", s, c, q, ex, allow)
            p1, _ = self.point("E1w", s, c, q, ex, allow)
            if p0 is None or p1 is None:
                continue
            e0.append(math.log(b / p0) ** 2)
            e1.append(math.log(b / p1) ** 2)
        if not e0:
            return 0.5
        m0, m1 = max(np.mean(e0), 1e-12), max(np.mean(e1), 1e-12)
        return (1 / m0) / (1 / m0 + 1 / m1)

    # -- intervals ------------------------------------------------------------
    def residuals(self, est, s, q, excl, allow=None, _cache={}):
        """Run-level nested leave-one-group-out log residuals, and the number of training groups."""
        key = (id(self), est, s, q, frozenset(excl), None if allow is None else frozenset(allow))
        if key in _cache:
            return _cache[key]
        keys = self.pool(est, s, excl, allow)
        res, n = [], 0
        for v in keys:
            e = self.g[v]
            if not e["base"]:
                continue
            ex = excl | {v[1]}
            n += 1
            cands = e["cand"] + e["null"] if est not in ("E0", "E2") else [None]
            for c in cands:
                p, _ = self.point(est, v[0], c if c is not None else {"group": v[1], "engaged": False}, q, ex, allow)
                if p is None:
                    continue
                for b in self.vals(v, "base", q):
                    res.append(math.log(b) - math.log(p))
        _cache[key] = (res, n)
        return res, n


def interval(data: Data, est, s, q, excl, point, n, allow=None):
    """90% interval for the baseline, or None when the estimator abstains (fewer than 3 training groups)."""
    if n < 3:
        return None
    res, _ = data.residuals(est, s, q, excl, allow)
    if len(res) < 2:
        return None
    h = t95(n - 1) * float(np.std(res, ddof=1)) * math.sqrt(1 + 1 / n)
    return point * math.exp(-h), point * math.exp(h)


# ----------------------------------------------------------------------------- evaluation

def exclusion(data: Data, group, family_split=False):
    excl = {group}
    if family_split:
        fam = next(v["family"] for (s, g), v in data.g.items() if g == group)
        excl |= {g for (s, g), v in data.g.items() if v["family"] == fam}
    return excl


def cases(data: Data, est, family_split=False, allow_fn=None, only_sets=None):
    """Evaluate every held-out case for one estimator; returns a list of dicts (one per case and quantity).
    `only_sets` (round 3) scores only the groups of those sets; the training pools still see every group."""
    out = []
    for (s, g), e in sorted(data.g.items()):
        if not e["base"] or (only_sets is not None and s not in only_sets):
            continue
        excl = exclusion(data, g, family_split)
        allow = allow_fn(est, s, g, excl) if allow_fn else None
        for ci, c in enumerate(e["cand"] + e["null"]):
            null = s == "PUB-NULL" or c["role"] == "null"
            for q in QUANTITIES:
                p, n = data.point(est, s, c, q, excl, allow)
                if p is None:
                    continue
                bs = data.vals((s, g), "base", q)
                bbar = float(np.mean(bs))
                same = [r[q] for r in e[c["role"]]]
                s_unit = 1 - float(np.mean(same)) / bbar
                iv = interval(data, est, s, q, excl, p, n, allow)
                row = {"set": s, "group": g, "cid": ci, "est": est, "q": q, "null": null, "engaged": c["engaged"], "n_train": n,
                       "cand": c[q], "point": p, "base_mean": bbar, "rel_err": (p - bbar) / bbar,
                       "s_pred": 1 - c[q] / p, "s_true": 1 - c[q] / bbar, "s_unit": s_unit, "abstain": iv is None}
                if iv:
                    lo, hi = iv
                    row.update(lo=lo, hi=hi, cover=float(np.mean([lo <= b <= hi for b in bs])),
                               s_lo=1 - c[q] / lo, s_hi=1 - c[q] / hi, ratio_width=hi / lo)
                out.append(row)
    return out


def summarize(rows, q):
    r = [x for x in rows if x["q"] == q]
    if not r:
        return None
    iv = [x for x in r if not x["abstain"]]
    nn = [x for x in r if not x["null"] and abs(x["s_unit"]) >= 0.10]
    nul = [x for x in iv if x["null"]]
    return {
        "cases": len(r), "groups": len({x["group"] for x in r}),
        "rel_err_mean_abs": float(np.mean([abs(x["rel_err"]) for x in r])),
        "rel_err_median_abs": float(np.median([abs(x["rel_err"]) for x in r])),
        "rel_err_mean_signed": float(np.mean([x["rel_err"] for x in r])),
        "savings_err_mean_abs_pts": 100 * float(np.mean([abs(x["s_pred"] - x["s_true"]) for x in r])),
        "savings_err_mean_signed_pts": 100 * float(np.mean([x["s_pred"] - x["s_true"] for x in r])),
        "abstain_rate": 1 - len(iv) / len(r),
        "coverage": float(np.mean([x["cover"] for x in iv])) if iv else None,
        "coverage_cases": len(iv),
        "ratio_width_median": float(np.median([x["ratio_width"] for x in iv])) if iv else None,
        "savings_width_median_pts": 100 * float(np.median([x["s_hi"] - x["s_lo"] for x in iv])) if iv else None,
        "null_cases_with_interval": len(nul),
        "false_savings_rate": float(np.mean([x["s_lo"] > 0 for x in nul])) if nul else None,
        "false_savings_count": int(sum(x["s_lo"] > 0 for x in nul)) if nul else None,
        "wrong_sign_cases": len(nn),
        "wrong_sign_rate": float(np.mean([np.sign(x["s_pred"]) != np.sign(x["s_unit"]) for x in nn])) if nn else None,
    }


def cluster_p(a_rows, b_rows, key, draws=DRAWS, seed=SEED):
    """One-sided p that estimator A is NOT better than B: mean of (err_A - err_B) >= 0, groups resampled."""
    idx = {(x["set"], x["group"], x["cid"]): x for x in b_rows}
    sums, cnts = {}, {}
    for x in a_rows:
        y = idx.get((x["set"], x["group"], x["cid"]))
        if y is None:
            continue
        d = key(x) - key(y)
        sums[x["group"]] = sums.get(x["group"], 0.0) + d
        cnts[x["group"]] = cnts.get(x["group"], 0) + 1
    ids = sorted(sums)
    s = np.array([sums[i] for i in ids])
    c = np.array([cnts[i] for i in ids], float)
    rng = np.random.default_rng(seed)
    m = np.empty(draws)
    for a in range(0, draws, 2000):
        ii = rng.integers(0, len(ids), (min(2000, draws - a), len(ids)))
        m[a:a + 2000] = s[ii].sum(1) / c[ii].sum(1)
    return float(s.sum() / c.sum()), (1 + int((m >= 0).sum())) / (draws + 1), len(ids)


def bh(pvals: dict, q=0.05):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    kmax = max([i for i, (_, p) in enumerate(items, 1) if p <= q * i / m] or [0])
    return {k: (i <= kmax) for i, (k, _) in enumerate(items, 1)}


# ----------------------------------------------------------------------------- history size, reproduction, descriptive

def _history_row(rows):
    iv = [r for r in rows if not r["abstain"]]
    return {"cases": len(rows), "abstain_rate": 1 - len(iv) / len(rows),
            "coverage": float(np.mean([r["cover"] for r in iv])) if iv else None,
            "median_width_over_point": float(np.median([r["width"] for r in iv])) if iv else None,
            "median_savings_width_pts": 100 * float(np.median([r["swidth"] for r in iv])) if iv else None,
            "savings_err_mean_abs_pts": 100 * float(np.mean([r["err"] for r in rows]))}


def history_curve(data: Data, est, q="total", draws=200, seed=SEED):
    rng = np.random.default_rng(seed)
    fix = [(s, g) for (s, g) in sorted(data.g) if s.startswith("FIX") and data.g[(s, g)]["base"]]
    out = {}
    for n in GRID:
        rows = []
        for (s, g) in fix:
            excl = {g}
            for _ in range(draws):
                pool = data.pool(est, s, excl)
                if len(pool) < n:
                    break
                pick = [pool[i] for i in rng.choice(len(pool), n, replace=False)]
                allow = frozenset(pick)
                for c in data.g[(s, g)]["cand"] + data.g[(s, g)]["null"]:
                    p, k = data.point(est, s, c, q, excl, allow)
                    if p is None:
                        continue
                    bs = data.vals((s, g), "base", q)
                    bbar = float(np.mean(bs))
                    iv = interval(data, est, s, q, excl, p, k, allow)
                    row = {"set": s, "abstain": iv is None, "err": abs((1 - c[q] / p) - (1 - c[q] / bbar))}
                    if iv:
                        row.update(cover=float(np.mean([iv[0] <= b <= iv[1] for b in bs])),
                                   width=(iv[1] - iv[0]) / p, swidth=c[q] / iv[0] - c[q] / iv[1])
                    rows.append(row)
        if not rows:
            out[n] = None
            continue
        out[n] = _history_row(rows)
        out[n]["by_set"] = {k: _history_row([r for r in rows if r["set"] == k]) for k in sorted({r["set"] for r in rows})}
    return out


def noise_floor(data: Data):
    """Exploratory: error of predicting one run of a group from the mean of the group's other runs (groups with >= 3 runs)."""
    out = {}
    for role in ("base", "cand"):
        for q in QUANTITIES:
            errs = []
            for key, e in data.g.items():
                v = data.vals(key, role, q)
                if len(v) >= 3:
                    errs += [abs(np.mean(v[:i] + v[i + 1:]) - x) / x for i, x in enumerate(v)]
            if errs:
                out.setdefault(role, {})[q] = {"runs": len(errs), "mean_abs_rel_err": float(np.mean(errs)),
                                               "median_abs_rel_err": float(np.median(errs))}
    return out


def reproduction(data: Data):
    """Ratio learned on the other repo's four pairs, applied to the held-out repo, paired by run index."""
    out = {}
    for s in ("PUB-HELP", "PUB-NULL"):
        errs, wrong_full, wrong_out, n = [], 0, 0, 0
        repos = sorted(g for (ss, g) in data.g if ss == s)
        for h in repos:
            o = next(x for x in repos if x != h)
            def by_rep(key, role, q):
                return {r["rep"]: r[q] for r in data.g[key][role]}
            rho_out = float(np.median([by_rep((s, o), "base", "output")[i] / by_rep((s, o), "cand", "output")[i]
                                        for i in by_rep((s, o), "base", "output")]))
            rho_tot = float(np.median([by_rep((s, o), "base", "total")[i] / by_rep((s, o), "cand", "total")[i]
                                        for i in by_rep((s, o), "base", "total")]))
            for i in by_rep((s, h), "cand", "output"):
                c_out, c_tot = by_rep((s, h), "cand", "output")[i], by_rep((s, h), "cand", "total")[i]
                b_out, b_tot = by_rep((s, h), "base", "output")[i], by_rep((s, h), "base", "total")[i]
                errs.append(abs(rho_out * c_out - b_out) / b_out)
                true = np.sign(b_tot - c_tot)
                wrong_full += np.sign(rho_tot * c_tot - c_tot) != true
                wrong_out += np.sign((c_tot - c_out + rho_out * c_out) - c_tot) != true
                n += 1
        out[s] = {"cases": n, "output_mean_abs_rel_err": float(np.mean(errs)),
                  "direction_wrong_total_ratio": int(wrong_full), "direction_wrong_output_only_ratio": int(wrong_out)}
    return out


def dataset_summary(data: Data):
    out = {}
    for s in SETS:
        keys = [k for k in data.g if k[0] == s]
        rec = {"groups": len(keys), "runs": sum(len(v) for k in keys for v in (data.g[k]["base"], data.g[k]["cand"], data.g[k]["null"]))}
        for q in QUANTITIES:
            b = [data.mean(k, "base", q) for k in keys if data.g[k]["base"] and data.g[k]["cand"]]
            c = [data.mean(k, "cand", q) for k in keys if data.g[k]["base"] and data.g[k]["cand"]]
            rec[f"saving_{q}_pct"] = 100 * (1 - sum(c) / sum(b))
        cv = []
        for k in keys:
            v = data.vals(k, "base", "total")
            if len(v) > 1:
                cv.append(float(np.std(v, ddof=1) / np.mean(v)))
        rec["base_total_cv_median"] = float(np.median(cv)) if cv else None
        rep = [(k, data.g[k]["null"][0]["total"], data.mean(k, "base", "total")) for k in keys if data.g[k]["null"]]
        if rep:
            rec["repeat_vs_default_total_diff_pct"] = sorted(round(100 * (b - r) / b, 1) for _, r, b in rep)
        out[s] = rec
    return out


# ----------------------------------------------------------------------------- gates

def gates(summ: dict, by_set: dict, p_adj: dict, groups: int, q: str):
    """The pass rule of the plan for one estimator and one quantity. summ: pooled; by_set: per-set summaries."""
    ok = {}
    cov, cases_iv = summ["coverage"], summ["coverage_cases"]
    ok["a_coverage"] = cov is not None and cov >= 0.85 and all(
        v["coverage"] >= 0.70 for v in by_set.values() if v and v["coverage_cases"] >= 8)
    ok["b_savings_error"] = summ["savings_err_mean_abs_pts"] <= 8 and all(
        v["savings_err_mean_abs_pts"] <= 12 for v in by_set.values() if v and v["cases"] >= 8)
    fs = summ["false_savings_rate"]
    ok["c_false_savings"] = fs is not None and fs <= 0.05
    ok["d_beats_E0_bh"] = bool(p_adj.get("sig"))
    ok["d_beats_E0_point"] = bool(p_adj.get("better"))
    w = summ["savings_width_median_pts"]
    ok["e_width"] = w is not None and w <= 30
    ws = summ["wrong_sign_rate"]
    ok["f_direction"] = ws is not None and ws <= 0.10
    ok["g_abstain"] = summ["abstain_rate"] <= 0.5
    ok["h_groups"] = groups >= 20
    core = all(v for k, v in ok.items() if k not in ("d_beats_E0_bh",))
    if not ok["h_groups"]:
        verdict = "INCONCLUSIVE"
    elif core and ok["d_beats_E0_bh"]:
        verdict = "PASS"
    elif core:
        verdict = "CANDIDATE"
    else:
        verdict = "FAIL"
    return ok, verdict


def run(out_path: Path | None, history=True):
    runs = load_runs()
    data = Data(runs, task_features())
    all_rows = {e: cases(data, e) for e in ESTIMATORS}
    fam_rows = {e: cases(data, e, family_split=True) for e in ("E1x", "E4", "E2")}
    # tests against E0 (BH family of 15)
    tests = {}
    for e in ("E1w", "E1x", "E2", "E3", "E4"):
        for label, q, key in (("rel_err_output", "output", lambda x: abs(x["rel_err"])),
                              ("savings_err_total", "total", lambda x: abs(x["s_pred"] - x["s_true"])),
                              ("savings_err_usd", "usd", lambda x: abs(x["s_pred"] - x["s_true"]))):
            a = [x for x in all_rows[e] if x["q"] == q]
            b = [x for x in all_rows["E0"] if x["q"] == q]
            if e == "E2":
                keep = {(x["set"], x["group"], x["cid"]) for x in a}
                b = [x for x in b if (x["set"], x["group"], x["cid"]) in keep]
            d, p, g = cluster_p(a, b, key)
            tests[f"{e}|{label}"] = {"mean_diff": d, "p": p, "groups": g}
    sig = bh({k: v["p"] for k, v in tests.items()})
    for k in tests:
        tests[k]["bh_significant"] = bool(sig[k])
    metrics, verdicts = {}, {}
    for e in ESTIMATORS:
        metrics[e], verdicts[e] = {}, {}
        for q in QUANTITIES:
            pooled = summarize(all_rows[e], q)
            if pooled is None:
                continue
            by_set = {s: summarize([x for x in all_rows[e] if x["set"] == s], q) for s in SETS}
            metrics[e][q] = {"pooled": pooled, "by_set": by_set}
            if e == "E0" and q in GATED:
                ok, _ = gates(pooled, by_set, {"sig": True, "better": True}, pooled["groups"], q)
                other = {k: v for k, v in ok.items() if not k.startswith("d_")}
                verdicts[e][q] = {"verdict": "COMPARATOR", "gates": other, "all_other_gates_ok": all(other.values())}
            if e != "E0" and q in GATED:
                t = tests[f"{e}|savings_err_{q}"]
                adj = {"sig": t["bh_significant"], "better": t["mean_diff"] < 0}
                ok, verdict = gates(pooled, by_set, adj, pooled["groups"], q)
                verdicts[e][q] = {"verdict": verdict, "gates": ok}
    result = {
        "plan": "bench/optimizer_lab/PLAN-baseline-estimate.md",
        "plan_sha256": hashlib.sha256((HERE / "PLAN-baseline-estimate.md").read_bytes()).hexdigest(),
        "dataset": dataset_summary(data),
        "tests_vs_E0": tests,
        "metrics": metrics,
        "verdicts": verdicts,
        "family_split": {e: {q: summarize(fam_rows[e], q) for q in QUANTITIES} for e in fam_rows},
        "reproduction": reproduction(data),
        "noise_floor": noise_floor(data),
        "history": {e: {q: history_curve(data, e, q) for q in GATED} for e in ("E0", "E1x")} if history else None,
        "cases": [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in x.items()}
                  for e in ESTIMATORS for x in all_rows[e] if x["q"] in ("total", "usd", "output")],
    }
    if out_path:
        out_path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-history", action="store_true", help="skip the (slow) history-size subsampling")
    a = ap.parse_args(argv)
    r = run(a.out, history=not a.no_history)
    if not a.out:
        print(json.dumps({k: r[k] for k in ("dataset", "verdicts", "reproduction")}, indent=1))


if __name__ == "__main__":
    main()
