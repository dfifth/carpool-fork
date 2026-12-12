"""Round 2 of the offline baseline estimate (addendum B of PLAN-baseline-estimate.md).

New estimators that use the number of model calls in the one Carpool run (E5, E6, E7), a second claim (a floor on the bill saving), and the
BH family of 24 tests. Round 1 (baseline_estimate.py) is not changed and its result file is only read.

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r2 --out bench/optimizer_lab/results/baseline-estimate-r2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate as be

NEW = ("E5", "E6", "E7")
UNGATED = ("E5u", "E6u", "E7u")      # the same models without the engagement rule, reported for the null cases only
OLD = ("E0", "E1w", "E1x", "E3", "E4")
FLOOR_ESTIMATORS = OLD + NEW
# ungated stand-ins used by floor gate F2 (a rule that returns the run itself when Carpool did not act is silent on null cases by construction)
STANDIN = {"E0": "E0", "E1w": "E1w", "E1x": "E1x", "E3": "E3", "E4": "E1x", "E5": "E5u", "E6": "E6u", "E7": "E7u"}
NAMES = {"E0": "E0 historical median", "E1w": "E1w paired ratio (same set)", "E1x": "E1x paired ratio (other sets)",
         "E3": "E3 hybrid E0+E1w", "E4": "E4 engagement-gated ratio", "E5": "E5 call-aware regression",
         "E6": "E6 stack of E0, E1w, E5, E7", "E7": "E7 per-call scale",
         "E5u": "E5 without the engagement rule", "E6u": "E6 without the engagement rule", "E7u": "E7 without the engagement rule"}
RIDGE = 1.0
MEMBERS = ("E0", "E1w", "E5u", "E7u")
TESTS = (("rel_err_output", "output", lambda x: abs(x["rel_err"])),
         ("savings_err_total", "total", lambda x: abs(x["s_pred"] - x["s_true"])),
         ("savings_err_usd", "usd", lambda x: abs(x["s_pred"] - x["s_true"])))


def mech(set_: str) -> float:
    """1 for the public helper sets, 0 for the fixture sets: which Carpool feature acted (known to the product)."""
    return 1.0 if set_.startswith("PUB") else 0.0


class Data2(be.Data):
    def __init__(self, runs, features=None):
        super().__init__(runs, features)
        self._fit: dict = {}

    @staticmethod
    def _base(est):
        return est[:-1] if est in UNGATED else est

    # -- training pools -------------------------------------------------------
    def pool(self, est, s, excl, allow=None):
        b = self._base(est)
        if b == "E5":
            return [k for k in self.g if k[1] not in excl and (allow is None or k in allow)]
        if b in ("E6", "E7"):
            b = "E3"                      # same-set pool, as E1w and E3
        return super().pool(b, s, excl, allow)

    def _n_groups(self, b, s, excl, allow):
        keys = self.pool(b, s, excl, allow)
        if b == "E5":
            return sum(1 for k in keys if self.g[k]["base"] and any(r["engaged"] for r in self.g[k]["cand"]))
        return sum(1 for k in keys if self.g[k]["base"] and self.g[k]["cand"])

    # -- E5 -------------------------------------------------------------------
    def _e5_fit(self, q, excl, allow):
        key = (q, frozenset(excl), None if allow is None else frozenset(allow))
        if key in self._fit:
            return self._fit[key]
        rows, ys, groups = [], [], set()
        for k in self.pool("E5", None, excl, allow):
            e = self.g[k]
            if not e["base"]:
                continue
            engaged = [r for r in e["cand"] if r["engaged"]]
            if not engaged:
                continue
            y = math.log(self.mean(k, "base", q))
            for r in engaged:
                rows.append([math.log(r[q]), math.log(r["calls"]), mech(k[0])])
                ys.append(y)
            groups.add(k)
        fit = None
        if len(groups) >= 2:
            X, y = np.array(rows), np.array(ys)
            mu, sd = X.mean(0), X.std(0)
            sd[sd < 1e-9] = 1.0
            Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
            pen = np.eye(4)
            pen[0, 0] = 0.0
            beta = np.linalg.solve(Z.T @ Z + RIDGE * pen, Z.T @ y)
            fit = (beta, mu, sd, len(groups))
        self._fit[key] = fit
        return fit

    # -- E6 -------------------------------------------------------------------
    def e6_weights(self, s, q, excl, allow=None):
        equal = np.full(len(MEMBERS), 1 / len(MEMBERS))
        keys = [k for k in self.pool("E3", s, excl, allow) if self.g[k]["base"] and self.g[k]["cand"]]
        if len(keys) < 2:
            return equal
        errs = [[] for _ in MEMBERS]
        for k in keys:
            ex = excl | {k[1]}
            c = {q: self.mean(k, "cand", q), "calls": self.mean(k, "cand", "calls"), "engaged": True, "group": k[1]}
            b = self.mean(k, "base", q)
            ps = [self.point(m, k[0], c, q, ex, allow)[0] for m in MEMBERS]
            if any(p is None for p in ps):
                continue
            for i, p in enumerate(ps):
                errs[i].append(math.log(b / p) ** 2)
        if not errs[0]:
            return equal
        inv = np.array([1 / max(float(np.mean(e)), 1e-12) for e in errs])
        return inv / inv.sum()

    # -- point estimates ------------------------------------------------------
    def point(self, est, s, c, q, excl, allow=None):
        if est not in NEW + UNGATED:
            return super().point(est, s, c, q, excl, allow)
        b = self._base(est)
        if est in NEW and not c["engaged"]:
            return c[q], self._n_groups(b, s, excl, allow)
        if b == "E5":
            fit = self._e5_fit(q, excl, allow)
            if fit is None:
                return None, 0
            beta, mu, sd, n = fit
            z = (np.array([math.log(c[q]), math.log(c["calls"]), mech(s)]) - mu) / sd
            return float(math.exp(beta[0] + z @ beta[1:])), n
        if b == "E7":
            keys = [k for k in self.pool("E7", s, excl, allow) if self.g[k]["base"] and self.g[k]["cand"]]
            if not keys:
                return None, 0
            m = float(np.median([self.mean(k, "base", q) / self.mean(k, "cand", "calls") for k in keys]))
            return m * c["calls"], len(keys)
        # E6: log-blend of the four members
        ps = [self.point(m, s, c, q, excl, allow) for m in MEMBERS]
        if any(p[0] is None for p in ps):
            return None, 0
        w = self.e6_weights(s, q, excl, allow)
        return float(math.exp(sum(wi * math.log(p[0]) for wi, p in zip(w, ps)))), ps[1][1]


# ----------------------------------------------------------------------------- the floor claim

def floor_eval(rows, null_rows, groups_pooled, min_sets=2, min_shown_groups=8, label="FLOOR-CANDIDATE"):
    """Gates F1-F5 for the bill. rows: the estimator's own usd rows; null_rows: the usd rows used for gate F2.
    min_sets and label are the round-3 knobs (addendum D: one set, verdict FLOOR-CONFIRMED); the defaults are round 2."""
    cases = [x for x in rows if x["q"] == "usd"]
    iv = [x for x in cases if not x["abstain"]]
    shown = [x for x in iv if not x["null"] and x["s_lo"] > 0]
    savers = [x for x in cases if not x["null"] and x["s_true"] >= 0.10]
    savers_shown = [x for x in savers if not x["abstain"] and x["s_lo"] > 0]
    nul = [x for x in null_rows if x["q"] == "usd" and x["null"] and not x["abstain"]]
    valid = float(np.mean([x["s_true"] >= x["s_lo"] for x in shown])) if shown else None
    null_shown = sum(x["s_lo"] > 0 for x in nul)
    med_floor = 100 * float(np.median([x["s_lo"] for x in shown])) if shown else None
    ok = {
        "F1_valid": len(shown) >= 10 and valid is not None and valid >= 0.90,
        "F2_silent_on_null": len(nul) >= 10 and null_shown / len(nul) <= 0.05,
        "F3_informative": bool(savers) and len(savers_shown) / len(savers) >= 0.25
                          and len({x["group"] for x in savers_shown}) >= min_shown_groups and len({x["set"] for x in savers_shown}) >= min_sets
                          and med_floor is not None and med_floor >= 5,
        "F4_abstain": (1 - len(iv) / len(cases)) <= 0.5,
        "F5_groups": groups_pooled >= 20,
    }
    by_set = {}
    for x in savers_shown:
        by_set[x["set"]] = by_set.get(x["set"], 0) + 1
    return {"shown_nonnull": len(shown), "valid_fraction": valid, "real_savers": len(savers),
            "real_savers_shown": len(savers_shown), "shown_groups": len({x["group"] for x in savers_shown}),
            "shown_by_set": by_set, "median_shown_floor_pts": med_floor, "null_with_interval": len(nul),
            "null_shown": null_shown, "abstain_rate": 1 - len(iv) / len(cases), "gates": ok,
            "verdict": label if all(ok.values()) else "FAIL"}


def null_view(rows, q):
    n = [x for x in rows if x["q"] == q and x["null"]]
    if not n:
        return None
    iv = [x for x in n if not x["abstain"]]
    return {"cases": len(n), "mean_est_saving_pts": 100 * float(np.mean([x["s_pred"] for x in n])),
            "point_above_0": int(sum(x["s_pred"] > 0 for x in n)), "point_at_least_5": int(sum(x["s_pred"] >= 0.05 for x in n)),
            "with_interval": len(iv), "floor_above_0": int(sum(x["s_lo"] > 0 for x in iv))}


def oracle_ceiling(data: be.Data, sets=None):
    """Addendum C: the narrowest 90% savings range any estimator could give at this run-to-run noise (it knows the task's true baseline mean)."""
    out = {}
    for q in be.GATED:
        per_set, all_s = {}, []
        for (s, g), e in data.g.items():
            v = data.vals((s, g), "base", q)
            if len(v) >= 3 and e["cand"] and (sets is None or s in sets):
                sd = float(np.std(np.log(v), ddof=1))
                per_set.setdefault(s, []).append(sd)
        sigma = {s: math.sqrt(float(np.mean([x * x for x in v]))) for s, v in per_set.items()}
        sigma["ALL"] = math.sqrt(float(np.mean([x * x for v in per_set.values() for x in v])))
        widths = {}
        for (s, g), e in data.g.items():
            v = data.vals((s, g), "base", q)
            if len(v) < 3 or not e["cand"] or (sets is not None and s not in sets):
                continue
            bbar = float(np.mean(v))
            lo, hi = bbar * math.exp(-1.645 * sigma[s]), bbar * math.exp(1.645 * sigma[s])
            for c in e["cand"]:
                widths.setdefault(s, []).append(100 * (c[q] / lo - c[q] / hi))
        allw = [w for v in widths.values() for w in v]
        out[q] = {"sigma_w": sigma, "median_savings_width_pts": {s: float(np.median(v)) for s, v in widths.items()} | {"ALL": float(np.median(allw))},
                  "share_at_most_30_pts": {s: float(np.mean([w <= 30 for w in v])) for s, v in widths.items()} | {"ALL": float(np.mean([w <= 30 for w in allw]))},
                  "cases": {s: len(v) for s, v in widths.items()} | {"ALL": len(allw)}}
    return out


# ----------------------------------------------------------------------------- run

def run(out_path: Path | None):
    r1 = json.loads((be.RES / "baseline-estimate.json").read_text())
    data = Data2(be.load_runs(), be.task_features())
    rows = {e: be.cases(data, e) for e in OLD + NEW + UNGATED}
    # round-1 numbers must not move because a field was added to the loader
    check = be.summarize(rows["E0"], "usd")["savings_err_mean_abs_pts"]
    assert abs(check - r1["metrics"]["E0"]["usd"]["pooled"]["savings_err_mean_abs_pts"]) < 1e-9, "round-1 number changed"
    tests = {}
    for e in NEW:
        for label, q, key in TESTS:
            a = [x for x in rows[e] if x["q"] == q]
            b = [x for x in rows["E0"] if x["q"] == q]
            d, p, g = be.cluster_p(a, b, key)
            tests[f"{e}|{label}"] = {"mean_diff": d, "p": p, "groups": g}
    family = {k: v["p"] for k, v in r1["tests_vs_E0"].items()} | {k: v["p"] for k, v in tests.items()}
    assert len(family) == 24
    sig = be.bh(family)
    for k in tests:
        tests[k]["bh_significant"] = bool(sig[k])
    metrics, verdicts = {}, {}
    for e in NEW + UNGATED:
        metrics[e], verdicts[e] = {}, {}
        for q in be.QUANTITIES:
            pooled = be.summarize(rows[e], q)
            if pooled is None:
                continue
            by_set = {s: be.summarize([x for x in rows[e] if x["set"] == s], q) for s in be.SETS}
            metrics[e][q] = {"pooled": pooled, "by_set": by_set}
            if e in NEW and q in be.GATED:
                t = tests[f"{e}|savings_err_{q}"]
                ok, verdict = be.gates(pooled, by_set, {"sig": t["bh_significant"], "better": t["mean_diff"] < 0}, pooled["groups"], q)
                verdicts[e][q] = {"verdict": verdict, "gates": ok}
    e0_pooled = be.summarize(rows["E0"], "usd")
    floors = {}
    for e in FLOOR_ESTIMATORS:
        floors[e] = floor_eval(rows[e], rows[STANDIN[e]], e0_pooled["groups"])
    result = {
        "plan": "bench/optimizer_lab/PLAN-baseline-estimate.md",
        "plan_sha256": hashlib.sha256((be.HERE / "PLAN-baseline-estimate.md").read_bytes()).hexdigest(),
        "round1_file": "bench/optimizer_lab/results/baseline-estimate.json",
        "family_size": len(family),
        "round1_tests_rebh": {k: {"p": family[k], "bh_significant": bool(sig[k])} for k in r1["tests_vs_E0"]},
        "tests_vs_E0": tests,
        "metrics": metrics,
        "verdicts": verdicts,
        "null_view": {e: {q: null_view(rows[e], q) for q in ("total", "usd")} for e in OLD + NEW + UNGATED},
        "floor": floors,
        "oracle_ceiling": oracle_ceiling(data),
        "cases": [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in x.items()}
                  for e in NEW + UNGATED for x in rows[e] if x["q"] in ("total", "usd", "output")],
    }
    if out_path:
        out_path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    r = run(a.out)
    if not a.out:
        print(json.dumps({k: r[k] for k in ("verdicts", "floor")}, indent=1))


if __name__ == "__main__":
    main()
