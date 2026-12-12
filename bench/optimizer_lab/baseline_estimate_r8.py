"""Round 8 of the baseline estimate: the same-session counterfactual for coding sessions, read from the session's first task.
Offline: no model call, no spend. Registered in addendum I of PLAN-baseline-estimate.md before this file existed.

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r8 --out bench/optimizer_lab/results/baseline-estimate-r8.json

The question: what would these same n tasks have cost as one task per session? The first task of a shared session is built like a
fresh session, so n times (first task + session launch) estimates the baseline (B1); pooling the first tasks of m sessions cuts the
noise by sqrt(m) (B2); the ratio of later-task to first-task cost detects whether anything is shared (D); a first task that needed
retries is not a usable proxy (flag). Truth: the mean of the saved one-task runs of the same tasks. Nothing is fitted on the
held-out arm: every constant below comes from the development arm or the derivation.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
from pathlib import Path
from statistics import mean, median

RESULTS = Path(__file__).resolve().parent / "results"
ONE_FILE = "one-task-implement.json"
SEQ_FILE = "seq-sessions-implement.json"
DEV_ARM, HELD_ARM = "default", "low"

RAW = ("U", "out", "cr", "calls")
KEYS = RAW + ("uncached", "total", "bill")
WEIGHTS = {"unc": 1.25, "cr": 0.05, "out": 5.0}   # fixture list-price weights, as in the earlier rounds
USD_PER_TOKEN = 4e-6

# Frozen constants (addendum I). The first three come from the development arm, the rest from the derivation.
SIGMA_R = 0.07           # sd of log fresh-run U in the development arm without its one outlier (0.069)
TRUTH_REPS = 24          # the truth is a mean of 4 repetitions of each of 6 tasks
L_CR = 76250.0           # launch cache read: median(one-task run) - median(first-task row), development arm
L_CALLS = 1.0            # launch calls, same calibration
Z90 = 1.645
DETECT_R = 0.85          # sharing detected iff mean(later U) / first U <= this
FLAG_CALLS = 3           # first task atypical iff its calls >= median(later calls) + this
NULL_DRAWS = 20000
NULL_SEED = 8
FLOOR_DRAWS = 5000

# Gates (addendum I)
H1_MED, H1_MAX, H1_D_MED, H1_D_MAX = 0.10, 0.20, 6.0, 12.0
H2_MEAN, H2_MAX, H2_POOL4 = 0.05, 0.10, 0.05
H3_FALSE = 0.05
H4_SESSIONS, H4_NULL = 3, 0.85
H5 = {"out": (0.15, 0.30), "cr": (0.10, 0.20), "total": (0.10, 0.20), "bill": (0.12, 0.25)}
H6_MIN = 0.25
H7_WITHIN, H7_COUNT = 2 * SIGMA_R * math.sqrt(1 + 1 / TRUTH_REPS), 3


# ---------------------------------------------------------------- data
def load(results: Path = RESULTS):
    return (json.loads((results / ONE_FILE).read_text()), json.loads((results / SEQ_FILE).read_text()))


def _q(row) -> dict:
    return {"U": float(row["U"]), "out": float(row["output"]), "cr": float(row["cache_read"]), "calls": float(row["calls"])}


def derive(q: dict) -> dict:
    d = {k: float(q[k]) for k in RAW}
    d["uncached"] = d["U"] - d["out"]
    d["total"] = d["U"] + d["cr"]
    d["bill"] = USD_PER_TOKEN * (WEIGHTS["unc"] * d["uncached"] + WEIGHTS["cr"] * d["cr"] + WEIGHTS["out"] * d["out"])
    return d


def one_task_runs(one, arm):
    """{task: [raw quantities of each one-task run]} of an arm."""
    by: dict = {}
    for r in one["per_run"]:
        if r["arm"] == arm:
            by.setdefault(r["task"], []).append(_q(r))
    return by


def sessions(seq, arm):
    """{label: [raw quantities per task row, in position order]}, labels in session order."""
    by: dict = {}
    for r in seq["per_task_run"]:
        if r["arm"] == arm:
            by.setdefault(r["session"], []).append((r["position"], _q(r)))
    key = lambda s: (int(re.sub(r"\D", "", s) or 0), s)
    return {s: [q for _, q in sorted(by[s], key=lambda t: t[0])] for s in sorted(by, key=key)}


def launch(seq, arm) -> dict:
    lu = float(seq["per_arm"][arm]["launch_U_per_session"])
    return {"U": lu, "out": lu, "cr": L_CR, "calls": L_CALLS}


def truth(by_task, stat=mean) -> dict:
    """Expected one-task cost of the arm's tasks: the sum over tasks of the mean (or median) of their repetitions."""
    return derive({k: sum(stat([x[k] for x in v]) for v in by_task.values()) for k in RAW})


# ---------------------------------------------------------------- estimators
def actual(rows, L) -> dict:
    return derive({k: L[k] + sum(r[k] for r in rows) for k in RAW})


def b1(rows, L, n=None) -> dict:
    """n times (first task + launch)."""
    n = n or len(rows)
    return derive({k: n * (rows[0][k] + L[k]) for k in RAW})


def b2(firsts, L, n) -> dict:
    """B1 with the first task replaced by the mean over m sessions' first tasks."""
    return derive({k: n * (mean(f[k] for f in firsts) + L[k]) for k in RAW})


def b3(history, rows, L, n=None) -> dict:
    """Additive size-adjusted: n L + sum of the session's task costs + (n - 1) times the history mean of (first - mean later)."""
    n = n or len(rows)
    o = {k: mean(h[0][k] - mean(x[k] for x in h[1:]) for h in history) for k in RAW}
    return derive({k: n * L[k] + sum(r[k] for r in rows) + (n - 1) * o[k] for k in RAW})


def p1(rows, L, n=None) -> dict:
    """Placebo: a later task (the second) as the baseline proxy."""
    n = n or len(rows)
    return derive({k: n * (rows[1][k] + L[k]) for k in RAW})


def p2(rows, L, n=None) -> dict:
    """Placebo: the mean task cost of the session as the baseline proxy."""
    n = n or len(rows)
    return derive({k: n * (mean(r[k] for r in rows) + L[k]) for k in RAW})


def ratio(rows) -> float:
    return mean(r["U"] for r in rows[1:]) / rows[0]["U"]


def detected(rows) -> bool:
    return ratio(rows) <= DETECT_R


def flagged(rows) -> bool:
    return rows[0]["calls"] >= median(r["calls"] for r in rows[1:]) + FLAG_CALLS


def sigma_m(m: int) -> float:
    return SIGMA_R * math.sqrt(1 / m + 1 / TRUTH_REPS)


def interval(est_u: float, m: int):
    c = Z90 * sigma_m(m)
    return est_u * math.exp(-c), est_u * math.exp(c)


def saving(act_u: float, base_u: float) -> float:
    return 1 - act_u / base_u


# ---------------------------------------------------------------- cases
def rel(est: dict, T: dict) -> dict:
    return {k: est[k] / T[k] - 1 for k in KEYS}


def session_case(label, rows, L, T, T_med, history):
    n = len(rows)
    act, est = actual(rows, L), b1(rows, L, n)
    e = rel(est, T)
    s_true, s_est = saving(act["U"], T["U"]), saving(act["U"], est["U"])
    lo, hi = interval(est["U"], 1)
    det, flag = detected(rows), flagged(rows)
    out = {"session": label, "n": n, "est": est, "actual": act, "e": e, "e_med_truth": rel(est, T_med),
           "saving_true": s_true, "saving_est": s_est, "d_points": 100 * (s_est - s_true),
           "saving_shown": s_est if det and not flag else 0.0,
           "ratio": ratio(rows), "detected": det, "flagged": flag,
           "interval_baseline_u": [lo, hi], "interval_saving": [saving(act["U"], lo), saving(act["U"], hi)],
           "covered": lo <= T["U"] <= hi,
           "b3_e": rel(b3(history, rows, L, n), T), "b2_pool_all_e": rel(b2([h[0] for h in history], L, n), T)}
    for name, fn in (("p1", p1), ("p2", p2)):
        out[name + "_e"] = rel(fn(rows, L, n), T)
    return out


def pooled_cases(sess, L, T, n):
    """B2 over every subset of m of the arm's sessions, m = 1..all."""
    labels = list(sess)
    out = {}
    for m in range(1, len(labels) + 1):
        cases = []
        for sub in itertools.combinations(labels, m):
            est = b2([sess[s][0] for s in sub], L, n)
            lo, hi = interval(est["U"], m)
            cases.append({"sessions": list(sub), "e": rel(est, T), "covered": lo <= T["U"] <= hi})
        out[str(m)] = cases
    return out


def null_cases(by_task, T, draws=NULL_DRAWS, seed=NULL_SEED):
    """Nothing shared, true saving 0: six one-task runs (one repetition per task, random order) as a pseudo-session whose first
    task is the first run; each run already holds its own launch, so L = 0."""
    rng = random.Random(seed)
    tasks = sorted(by_task)
    zero = {k: 0.0 for k in RAW}
    shown, falses, covered, nflag, ndet, flagged_total, abs_est = [], 0, 0, 0, 0, 0, []
    for _ in range(draws):
        runs = [rng.choice(by_task[t]) for t in tasks]
        rng.shuffle(runs)
        n = len(runs)
        act, est = actual(runs, zero), b1(runs, zero, n)
        s_est = saving(act["U"], est["U"])
        det, flag = detected(runs), flagged(runs)
        flagged_total += flag
        if flag:
            continue
        nflag += 1
        ndet += det
        falses += det and s_est >= 0.10
        lo, hi = interval(est["U"], 1)
        covered += lo <= T["U"] <= hi
        abs_est.append(abs(s_est if det else 0.0))
    return {"draws": draws, "flagged": flagged_total, "unflagged": nflag, "detected_unflagged": ndet,
            "false_saving_rate": falses / nflag if nflag else None,
            "false_saving_rate_all_draws": falses / draws, "coverage_unflagged": covered / nflag if nflag else None,
            "median_abs_shown_saving_points": 100 * median(abs_est) if abs_est else None}


def direct_floor(by_task, T, draws=FLOOR_DRAWS, seed=NULL_SEED + 1):
    """What an A/B would give: one extra fresh run per task, summed. Relative error of its U against the truth."""
    rng = random.Random(seed)
    errs = []
    for _ in range(draws):
        total = sum(rng.choice(v)["U"] for v in by_task.values())
        errs.append(abs(total / T["U"] - 1))
    return {"draws": draws, "median_abs_e": median(errs), "p90_abs_e": sorted(errs)[int(0.9 * draws)]}


def evaluate_arm(one, seq, arm, draws=NULL_DRAWS):
    by_task = one_task_runs(one, arm)
    sess = sessions(seq, arm)
    L = launch(seq, arm)
    T, T_med = truth(by_task), truth(by_task, median)
    hist = list(sess.values())
    cases = [session_case(s, rows, L, T, T_med, hist) for s, rows in sess.items()]
    n = len(next(iter(sess.values())))
    return {"arm": arm, "truth": T, "truth_median": T_med, "launch": L, "n_tasks": n,
            "sessions": cases, "pooled": pooled_cases(sess, L, T, n),
            "null": null_cases(by_task, T, draws), "floor": direct_floor(by_task, T)}


# ---------------------------------------------------------------- claims
def _stats(vals):
    a = [abs(v) for v in vals]
    return {"median_abs": median(a), "max_abs": max(a), "mean_abs": mean(a), "n": len(a)}


def claim_h1(ev):
    e = [c["e"]["U"] for c in ev["sessions"]]
    d = [c["d_points"] for c in ev["sessions"]]
    se, sd = _stats(e), _stats(d)
    ok = se["median_abs"] <= H1_MED and se["max_abs"] <= H1_MAX and sd["median_abs"] <= H1_D_MED and sd["max_abs"] <= H1_D_MAX
    return {"holds": ok, "e": se, "d_points": sd, "per_session_e": e, "per_session_d_points": d}


def claim_h2(ev):
    m3 = [c["e"]["U"] for c in ev["pooled"].get("3", [])]
    m4 = [c["e"]["U"] for c in ev["pooled"].get("4", [])]
    s3 = _stats(m3) if m3 else None
    ok = bool(m3 and m4) and s3["mean_abs"] <= H2_MEAN and s3["max_abs"] <= H2_MAX and abs(m4[0]) <= H2_POOL4
    by_m = {m: _stats([c["e"]["U"] for c in cs]) for m, cs in ev["pooled"].items()}
    return {"holds": ok, "m3": s3, "m4_e": m4[0] if m4 else None, "by_m": by_m}


def claim_h3(ev):
    s = ev["sessions"]
    nu = ev["null"]
    det = sum(c["detected"] for c in s)
    fl = sum(c["flagged"] for c in s)
    fr = nu["false_saving_rate"]
    return {"holds": det == len(s) and fl == 0 and fr is not None and fr <= H3_FALSE, "detected": det, "flagged": fl,
            "sessions": len(s), "null_false_saving_rate": fr, "null_flagged": nu["flagged"], "null_draws": nu["draws"],
            "ratios": [c["ratio"] for c in s]}


def claim_h4(ev):
    cov = sum(c["covered"] for c in ev["sessions"])
    nc = ev["null"]["coverage_unflagged"]
    return {"holds": cov >= H4_SESSIONS and nc is not None and nc >= H4_NULL, "sessions_covered": cov,
            "sessions": len(ev["sessions"]), "null_coverage": nc,
            "mean_half_width_saving_points": 100 * mean((c["interval_saving"][1] - c["interval_saving"][0]) / 2 for c in ev["sessions"])}


def claim_h5(ev):
    out = {}
    for k, (med, mx) in H5.items():
        st = _stats([c["e"][k] for c in ev["sessions"]])
        out[k] = {"holds": st["median_abs"] <= med and st["max_abs"] <= mx, **st, "gate": [med, mx],
                  "per_session_e": [c["e"][k] for c in ev["sessions"]]}
    out["uncached"] = {"holds": None, **_stats([c["e"]["uncached"] for c in ev["sessions"]]), "gate": None}
    out["calls"] = {"holds": None, **_stats([c["e"]["calls"] for c in ev["sessions"]]), "gate": None}
    return out


def claim_h6(ev):
    meds = {p: median(abs(c[p + "_e"]["U"]) for c in ev["sessions"]) for p in ("p1", "p2")}
    return {"holds": all(v >= H6_MIN for v in meds.values()), "median_abs_e": meds}


def claim_h7(ev):
    w = sum(abs(c["e"]["U"]) <= H7_WITHIN for c in ev["sessions"])
    return {"holds": w >= H7_COUNT, "within": w, "of": len(ev["sessions"]), "bound": H7_WITHIN}


def descriptive(ev):
    return {"b3_e_u": [c["b3_e"]["U"] for c in ev["sessions"]], "b2_pool_all_e_u": [c["b2_pool_all_e"]["U"] for c in ev["sessions"]],
            "b1_e_u_median_truth": [c["e_med_truth"]["U"] for c in ev["sessions"]],
            "b1_e_total_median_truth": [c["e_med_truth"]["total"] for c in ev["sessions"]],
            "saving_true": [c["saving_true"] for c in ev["sessions"]], "saving_est": [c["saving_est"] for c in ev["sessions"]],
            "saving_shown": [c["saving_shown"] for c in ev["sessions"]], "direct_measurement_floor": ev["floor"]}


def verdict(h):
    core = h["h1"]["holds"] and h["h2"]["holds"] and h["h3"]["holds"] and h["h4"]["holds"] and h["h6"]["holds"]
    if core:
        return "SUPPORTED AND USABLE (uncached tokens, this fixture)"
    if h["h1"]["holds"]:
        return "CANDIDATE (H1 holds; one of H2, H3, H4, H6 fails)"
    return "NOT SUPPORTED"


def claims(ev):
    h = {"h1": claim_h1(ev), "h2": claim_h2(ev), "h3": claim_h3(ev), "h4": claim_h4(ev), "h5": claim_h5(ev),
         "h6": claim_h6(ev), "h7": claim_h7(ev)}
    h["verdict"] = verdict(h)
    h["descriptive"] = descriptive(ev)
    return h


def score(results: Path = RESULTS, draws=NULL_DRAWS):
    one, seq = load(results)
    held = evaluate_arm(one, seq, HELD_ARM, draws)
    dev = evaluate_arm(one, seq, DEV_ARM, draws)
    return {"label": "offline scoring of saved live runs (Claude Code subagents); no model call, no spend; held-out arm gated, development arm in-sample",
            "constants": {"sigma_r": SIGMA_R, "l_cr": L_CR, "l_calls": L_CALLS, "detect_r": DETECT_R, "flag_calls": FLAG_CALLS,
                          "null_draws": draws, "null_seed": NULL_SEED, "held_out_arm": HELD_ARM, "development_arm": DEV_ARM},
            "claims": claims(held), "heldout": held, "development_in_sample": {"claims": claims(dev), **dev}}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return o


def run(out=None, results: Path = RESULTS, draws=NULL_DRAWS):
    res = _clean(score(results, draws))
    if out:
        Path(out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    res = run(a.out)
    print(json.dumps({k: v for k, v in res["claims"].items() if k != "descriptive"}, indent=1))


if __name__ == "__main__":
    main()
