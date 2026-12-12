"""Round 14 (addendum O): development diagnostics on the exposed round-13 batch A and two public datasets.

No gate and no verdict: batch A was scored in round 13, so everything here is development. The module answers three
questions from aggregates only:

1. How many model calls does a task make in a grouped session against a one-task session (the call ratio rho), on the
   public arsentev, m-peker and kenseii data and on batch A?
2. What does the round-13 replay cost estimate become if the fresh call count is priced as (grouped calls) / rho with an
   outside rho (E8), against the replay (E2) and a constant fresh call count (E7c, not available to a product)?
3. How close is the replay (E2) to fresh runs that made the same number of calls (the launch part of the saving)?

Run: PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r14 --arsentev <runs_ucurve.csv> \
        --mpeker <runs.jsonl> --kenseii <runs.csv> --runs bench/optimizer_lab/results/baseline-estimate-r13-runs.json --out <result.json>
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab.baseline_estimate_r11 import load_d1

BOOT = 4000
BOOT_SEED = 14
RHO_GRID = (0.69, 0.775, 0.86, 1.0)      # public range of the call ratio, its midpoint, and "no change" (E8 at 1.0)
LAMBDA_K = 0.2                          # intraclass correlation of calls in the fresh arm (round 13 addendum), rounded
QUANTS = ("unc", "cr", "total", "usd")
KENSEII_PATTERN = re.compile(r"^N(05|15|30)-(clear|continue)-([123])q(\d+)-r\d+$")


# --- the call ratio ---------------------------------------------------------------------------------------------
def later_ratio(p: int, calls_p: list[float], calls_1: list[float]) -> float:
    """Ratio of calls per later task (tasks 2..p of a session) to calls per one-task session, assuming the first task of a
    session costs what a one-task session costs: mean calls per task c(p) = (c1 + (p - 1) rho c1) / p."""
    return (p * float(np.mean(calls_p)) / float(np.mean(calls_1)) - 1.0) / (p - 1.0)


def u_curve_ratio(rows: list[dict], boot: int = BOOT, seed: int = BOOT_SEED) -> dict:
    """Per session length p >= 2 and pooled (mean over p) later-task call ratio of runs that did the same total work
    (rows of load_d1: p tasks per session, calls per run), with a percentile bootstrap over replicates."""
    by: dict[int, list[float]] = {}
    for r in rows:
        by.setdefault(int(r["p"]), []).append(float(r["calls"]))
    if 1 not in by:
        raise ValueError("no one-task-per-session rows")
    ps = sorted(p for p in by if p > 1)
    per_p = {p: later_ratio(p, by[p], by[1]) for p in ps}
    pooled = float(np.mean(list(per_p.values())))
    rng = random.Random(seed)
    pool_draws, per_draws = [], {p: [] for p in ps}
    for _ in range(boot):
        b1 = [rng.choice(by[1]) for _ in by[1]]
        vals = []
        for p in ps:
            v = later_ratio(p, [rng.choice(by[p]) for _ in by[p]], b1)
            per_draws[p].append(v)
            vals.append(v)
        pool_draws.append(float(np.mean(vals)))

    def ci(x: list[float]) -> list[float]:
        return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]

    return {"calls_per_run": {str(p): float(np.mean(v)) for p, v in sorted(by.items())},
            "per_p": {str(p): per_p[p] for p in ps}, "per_p_ci95": {str(p): ci(per_draws[p]) for p in ps},
            "pooled": pooled, "pooled_ci95": ci(pool_draws), "n_boot": boot, "seed": seed}


def mpeker_ratio(rows: list[dict]) -> dict:
    """Later-task call ratio on the public m-peker rows: per task, the mean calls of the `baseline` condition (one task per
    session) against the mean per-task increment of the `long_session` conditions (six tasks in one session, cumulative
    api_calls). The task that ran first in each session is treated as a one-task session and left out of the later set."""
    fresh: dict[str, list[float]] = {}
    for r in rows:
        if r.get("condition") == "baseline" and r.get("status") == "ok":
            fresh.setdefault(r["task"], []).append(float(r["api_calls"]))
    fresh_mean = {t: float(np.mean(v)) for t, v in fresh.items()}
    sessions: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("condition") == "long_session" and r.get("status") == "ok":
            sessions.setdefault(r["session_id"], []).append(r)
    grouped_later, fresh_later, grouped_first, fresh_first = [], [], [], []
    for rs in sessions.values():
        rs = sorted(rs, key=lambda r: r["ts"])
        prev = 0.0
        for i, r in enumerate(rs):
            inc = float(r["api_calls"]) - prev
            prev = float(r["api_calls"])
            (grouped_first if i == 0 else grouped_later).append(inc)
            (fresh_first if i == 0 else fresh_later).append(fresh_mean[r["task"]])
    return {"sessions": len(sessions), "tasks_later": len(grouped_later),
            "grouped_later_mean": float(np.mean(grouped_later)), "fresh_later_mean": float(np.mean(fresh_later)),
            "ratio": float(np.mean(grouped_later) / np.mean(fresh_later)),
            "first_task_grouped_mean": float(np.mean(grouped_first)), "first_task_fresh_mean": float(np.mean(fresh_first))}


def kenseii_ratio(rows: list[dict]) -> dict:
    """Agent turns of a question asked after N earlier chat turns ("continue") against the same question in a cleared
    session ("clear"), on the public kenseii rows (run names N<05|15|30>-<clear|continue>-<chain>q<k>-r<rep>). A turn is one
    model call. Pooled and per (N, question) cell."""
    cells: dict[tuple[str, str], dict[str, list[float]]] = {}
    for r in rows:
        mt = KENSEII_PATTERN.match(r.get("run", ""))
        if mt:
            cells.setdefault((mt.group(1), r["question"]), {"clear": [], "continue": []})[mt.group(2)].append(float(r["turns"]))
    cells = {k: v for k, v in cells.items() if v["clear"] and v["continue"]}
    if not cells:
        raise ValueError("no clear/continue pairs")
    allc = [x for v in cells.values() for x in v["clear"]]
    allk = [x for v in cells.values() for x in v["continue"]]
    return {"clear_mean": float(np.mean(allc)), "continue_mean": float(np.mean(allk)),
            "ratio": float(np.mean(allk) / np.mean(allc)), "n_clear": len(allc), "n_continue": len(allk),
            "by_cell": {f"N{n}-{q}": float(np.mean(v["continue"]) / np.mean(v["clear"])) for (n, q), v in sorted(cells.items())}}


def fresh_call_means(rows: list[dict]) -> dict[str, float]:
    out: dict[str, list[float]] = {}
    for r in rows:
        if r["kind"] == "fresh":
            out.setdefault(r["task"], []).append(float(r["k"]))
    return {t: float(np.mean(v)) for t, v in out.items()}


def batch_ratio(rows: list[dict]) -> dict:
    """Paired later-task call ratio on batch A: the grouped task's calls against the mean calls of the same task's fresh runs."""
    fk = fresh_call_means(rows)
    sess = r13.session_rows(rows)

    def pair(cases):
        g = [float(r["k"]) for r in cases]
        f = [fk[r["task"]] for r in cases]
        return {"n": len(cases), "grouped_mean": float(np.mean(g)), "fresh_mean": float(np.mean(f)),
                "ratio": float(np.mean(g) / np.mean(f))}

    later = [r for rs in sess.values() for r in rs if r["pos"] >= 2]
    return {"pooled": pair(later),
            "by_session": {s: pair([r for r in rs if r["pos"] >= 2]) for s, rs in sess.items()},
            "by_position": {str(p): pair([r for r in later if r["pos"] == p]) for p in sorted({r["pos"] for r in later})},
            "fresh_k_mean": float(np.mean([r["k"] for r in rows if r["kind"] == "fresh"])),
            "first_task_k": {s: rs[0]["k"] for s, rs in sess.items()}}


# --- pricing a fresh run with a prior call count ------------------------------------------------------------------
def fresh_cr(k: float, L1: float, W1: float, L2: float, g: float) -> float:
    """Cache reads of a fresh one-task run with k calls (k may be fractional: linear interpolation between integers).
    Call 1 reads L1 - W1, call 2 reads L1, call i >= 3 reads L2 + g (i - 3) (g: the task's growth per call)."""
    def f(n: int) -> float:
        if n <= 1:
            return (L1 - W1) if n == 1 else 0.0
        if n == 2:
            return (L1 - W1) + L1
        return (L1 - W1) + L1 + sum(L2 + g * (i - 3) for i in range(3, n + 1))

    lo = int(np.floor(k))
    w = k - lo
    return (1.0 - w) * f(lo) + w * f(lo + 1) if w > 0 else f(lo)


def khat(k_task: float, k_later_mean: float, rho: float, lam: float = LAMBDA_K) -> float:
    """Fresh call count of a later task: the task's grouped calls and the session's later-task mean, shrunk by lam (the
    fresh arm's intraclass correlation of calls) and divided by the call ratio."""
    if rho <= 0:
        raise ValueError("rho must be positive")
    return (lam * k_task + (1.0 - lam) * k_later_mean) / rho


def e8_components(row: dict, launch: dict, k_fresh: float) -> dict:
    """Uncached and output as in E2; cache reads of a fresh run with k_fresh calls."""
    comp = r13.row_components(row)
    g = comp["unc"] / row["k"]
    return {"unc": comp["unc"] + launch["W1"] + launch["W2"],
            "cr": fresh_cr(k_fresh, launch["L1"], launch["W1"], launch["L2"], g), "out": comp["out"]}


# --- scoring on batch A (exposed) ---------------------------------------------------------------------------------
def _stats(errs: list[float]) -> dict:
    a = np.abs(errs)
    return {"n": len(errs), "median": float(np.median(a)), "p90": float(np.quantile(a, 0.9)), "max": float(np.max(a)),
            "signed_median": float(np.median(errs))}


def estimators(rows: list[dict], rho_grid: tuple = RHO_GRID, lam: float = LAMBDA_K) -> dict:
    """Per estimator name: a function (session, row) -> assembled components, for grouped tasks at positions >= 2."""
    sess = r13.session_rows(rows)
    firsts = {s: rs[0] for s, rs in sess.items()}
    later = {s: float(np.mean([r["k"] for r in rs if r["pos"] >= 2])) for s, rs in sess.items()}
    kfresh = float(np.mean([r["k"] for r in rows if r["kind"] == "fresh"]))

    def e2(s, r):
        return r13.assemble(r13.e2_components(r, sess[s][r["pos"] - 2]["ctx_last"], r13.launch_of(firsts[s])))

    out = {"E2": e2,
           "E7c": lambda s, r: r13.assemble(e8_components(r, r13.launch_of(firsts[s]), kfresh))}
    for rho in rho_grid:
        out[f"E8@{rho:g}"] = (lambda s, r, rho=rho: r13.assemble(
            e8_components(r, r13.launch_of(firsts[s]), khat(r["k"], later[s], rho, lam))))
    return out


def dev_scores(rows: list[dict], rho_grid: tuple = RHO_GRID, lam: float = LAMBDA_K) -> dict:
    sess = r13.session_rows(rows)
    truth = {t: r13.mean_quantities(v) for t, v in r13.fresh_groups(rows).items()}
    ests = estimators(rows, rho_grid, lam)
    cases = [(s, r) for s, rs in sess.items() for r in rs if r["pos"] >= 2]
    task, session = {}, {}
    for name, est in ests.items():
        task[name] = {q: _stats([est(s, r)[q] / truth[r["task"]][q] - 1.0 for s, r in cases]) for q in QUANTS}
        ses = {q: [] for q in QUANTS}
        for s, rs in sess.items():
            tot = {q: 0.0 for q in QUANTS}
            tru = {q: 0.0 for q in QUANTS}
            for r in rs:
                v = r13.assemble(r13.row_components(r)) if r["pos"] == 1 else est(s, r)
                for q in QUANTS:
                    tot[q] += v[q]
                    tru[q] += truth[r["task"]][q]
            for q in QUANTS:
                ses[q].append(tot[q] / tru[q] - 1.0)
        session[name] = {q: _stats(ses[q]) | {"signed": [float(x) for x in ses[q]]} for q in QUANTS}
    return {"task_level": task, "session_level": session, "n_task_cases": len(cases), "n_sessions": len(sess),
            "lambda": lam, "rho_grid": list(rho_grid)}


def same_call_count(rows: list[dict]) -> dict:
    """E2 against the mean of the fresh runs of the same task that made the same number of calls (cases without such a run
    are counted, not scored)."""
    fresh = [r for r in rows if r["kind"] == "fresh"]
    sess = r13.session_rows(rows)
    errs = {q: [] for q in QUANTS}
    n = skipped = 0
    for s, rs in sess.items():
        launch = r13.launch_of(rs[0])
        for r in rs:
            if r["pos"] < 2:
                continue
            same = [f for f in fresh if f["task"] == r["task"] and f["k"] == r["k"]]
            if not same:
                skipped += 1
                continue
            n += 1
            est = r13.assemble(r13.e2_components(r, rs[r["pos"] - 2]["ctx_last"], launch))
            tru = [r13.assemble(r13.row_components(f)) for f in same]
            for q in QUANTS:
                errs[q].append(est[q] / float(np.mean([t[q] for t in tru])) - 1.0)
    return {"cases_scored": n, "cases_without_match": skipped, "by_calls": _calls_split(rows),
            **{q: _stats(e) for q, e in errs.items() if e}}


def _calls_split(rows: list[dict]) -> dict:
    return {str(k): int(sum(1 for r in rows if r["kind"] == "grouped" and r["pos"] >= 2 and r["k"] == k))
            for k in sorted({r["k"] for r in rows if r["kind"] == "grouped" and r["pos"] >= 2})}


def run(arsentev: Path, mpeker: Path, kenseii: Path, runs: Path) -> dict:
    rows = json.loads(Path(runs).read_text())["rows"]
    mp = [json.loads(line) for line in Path(mpeker).read_text().splitlines() if line.strip()]
    with open(kenseii, newline="") as fh:
        ke = list(csv.DictReader(fh))
    return {"label": "baseline-estimate-r14", "status": "development on exposed batch A; no gate, no verdict",
            "call_ratio": {"arsentev": u_curve_ratio(load_d1(arsentev)), "mpeker": mpeker_ratio(mp),
                           "kenseii": kenseii_ratio(ke), "batch_a": batch_ratio(rows)},
            "scores": dev_scores(rows), "same_call_count": same_call_count(rows)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arsentev", required=True)
    ap.add_argument("--mpeker", required=True)
    ap.add_argument("--kenseii", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = run(Path(a.arsentev), Path(a.mpeker), Path(a.kenseii), Path(a.runs))
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"pooled_ratios": [res["call_ratio"]["arsentev"]["pooled"], res["call_ratio"]["mpeker"]["ratio"],
                                        res["call_ratio"]["kenseii"]["ratio"],
                                        res["call_ratio"]["batch_a"]["pooled"]["ratio"]]}))


if __name__ == "__main__":
    main()
