"""Round 29: does the holdout's range hold when the saving is real and varies by session, and what can the product say about one session?

Gated in the diary entry written before this code (23:11:36 UTC). Offline, stored data only. The pools are the real paired sessions of items 15 and 18
(judged turns, with the solo runs of the same tasks): confirm3 (34 sessions), spread20 (12), packages (the 6 sessions of pkgs25 and the worked example's).

E1 (the range of the average): holdouts of n sessions drawn with replacement from a pool (one kind = one user, or the three kinds as three users); a coin
per draw (``carpool.saving_holdout.assign``); a Carpool draw logs the session's measured cost, a solo draw the sum over its tasks of one random solo run.
Three ranges: ``randomization`` and ``bootstrap`` as shipped, and ``fieller`` (valid when the saving varies by session). Truth: 1 - mean(g / m) /
mean(f / m) over the pool, g the Carpool cost, f the mean solo cost of the session's tasks, m the task count (users averaged first).
E2 (a range for one session from the two arms): log cost per task, difference of the arm means and of the arm variances. E3 (descriptive): spreads
borrowed from other kinds or other sessions, and the worked example's session against them.

    python -m bench.optimizer_lab.baseline_estimate_r29_real --out results/baseline-estimate-r29-real.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from bench.optimizer_lab import baseline_estimate_r25_real as real
from bench.optimizer_lab import worked_example_r26 as w
from carpool import saving_holdout as sh

RES = Path(__file__).resolve().parent / "results"
SEED = 29001
DRAWS = 300
PERMS = 99
BOOT = 200
LEVEL = 0.90
CURRENCIES = ("calls", "total", "usd")
KINDS = ("confirm3", "spread20", "packages")
METHODS = ("randomization", "bootstrap", "fieller")
SINGLE_TOTALS = (12, 48, 192)
THREE_TOTALS = (48, 192)
GATED_TOTALS = (48, 192)
E2_TOTALS = (48, 192)
E2_GATED_TOTAL = 192
COVERAGE_FLOOR = 0.85
REFUSED_CEILING = 0.10
WIDTH_FACTOR = 1.3
E2_FLOOR = 0.80
Z90 = 1.645
DEMO_PREFIX = "demo26:"
THREE = "three_users"


# --- pools -----------------------------------------------------------------------------------------------------
def demo_pool(rows: list[dict]) -> dict:
    """The worked example as a pool of one session (judged turns) with its solo runs; its tasks are renamed so they do not meet pkgs25's."""
    fresh: dict = {}
    for r in rows:
        if r["kind"] == "fresh":
            c = w.cost(r)
            fresh.setdefault(DEMO_PREFIX + r["task"], []).append({k: c[k] for k in CURRENCIES})
    turns = [r for r in w.session_turns(rows) if r["pos"] >= 2]
    grouped = {k: float(sum(w.cost(r)[k] for r in turns)) for k in CURRENCIES}
    return {"fresh": fresh, "sessions": [{"tasks": [DEMO_PREFIX + r["task"] for r in turns], "grouped": grouped}]}


def load_pools(res_dir: Path = RES) -> dict:
    kinds = real.load_kinds(res_dir)
    demo = demo_pool(json.loads((res_dir / w.OUT_NAME).read_text())["rows"])
    packages = {"fresh": {**kinds["pkgs25"]["fresh"], **demo["fresh"]}, "sessions": kinds["pkgs25"]["sessions"] + demo["sessions"]}
    return {"confirm3": kinds["confirm3"], "spread20": kinds["spread20"], "packages": packages}


def arrays(pool: dict, currency: str) -> tuple:
    """Per session: the measured Carpool cost g, the expected solo cost f (sum of the mean solo run of each task), the task count m."""
    sess = pool["sessions"]
    g = np.array([s["grouped"][currency] for s in sess], float)
    f = np.array([sum(real.fresh_mean(pool, t, currency) for t in s["tasks"]) for s in sess], float)
    m = np.array([len(s["tasks"]) for s in sess], float)
    return g, f, m


def true_saving(pools: list, currency: str) -> float:
    """The saving the holdout estimates, in percent: 1 - (mean over users of mean g / m) / (mean over users of mean f / m)."""
    t, c = [], []
    for pool in pools:
        g, f, m = arrays(pool, currency)
        t.append(np.mean(g / m))
        c.append(np.mean(f / m))
    return 100.0 * (1.0 - np.mean(t) / np.mean(c))


def session_savings(pool: dict, currency: str) -> np.ndarray:
    """1 - g / f for each session of the pool, in percent."""
    g, f, _ = arrays(pool, currency)
    return 100.0 * (1.0 - g / f)


# --- one holdout -----------------------------------------------------------------------------------------------
def draw_records(rng: np.random.Generator, pools: list, per_user: int, salt: str) -> list:
    recs = []
    for u, pool in enumerate(pools):
        name = f"u{u}"
        for k, i in enumerate(rng.integers(0, len(pool["sessions"]), per_user)):
            s = pool["sessions"][i]
            if sh.assign(salt, f"{name}:{k}"):
                g = s["grouped"]
                recs.append(sh.record("carpool", len(s["tasks"]), calls=g["calls"], uncached=g["total"], usd=g["usd"], user=name))
            else:
                runs = [pool["fresh"][t][int(rng.integers(0, len(pool["fresh"][t])))] for t in s["tasks"]]
                recs.append(sh.record("solo", len(s["tasks"]), calls=sum(x["calls"] for x in runs), uncached=sum(x["total"] for x in runs),
                                      usd=sum(x["usd"] for x in runs), user=name))
    return recs


def fieller_range(records: list, currency: str, level: float = LEVEL) -> dict:
    """The saving range from Fieller's set for the ratio of the user-averaged arm means, with the Neyman variance of each mean (valid when the
    saving varies by session). Each user needs two sessions in each arm."""
    cells = sh._cells(records, currency)
    if any(len(a[0]) < 2 or len(a[1]) < 2 for a in cells):
        raise ValueError("a user needs two sessions in each arm")
    u = len(cells)
    t = float(np.mean([a[0].mean() for a in cells]))
    c = float(np.mean([a[1].mean() for a in cells]))
    if c <= 0:
        raise ValueError("the solo arm has no cost")
    v_t = float(sum(a[0].var(ddof=1) / len(a[0]) for a in cells)) / u ** 2
    v_c = float(sum(a[1].var(ddof=1) / len(a[1]) for a in cells)) / u ** 2
    df = max(1, min(sum(len(a[0]) - 1 for a in cells), sum(len(a[1]) - 1 for a in cells)))
    q = float(stats.t.ppf(1.0 - (1.0 - level) / 2.0, df))
    r_min, r_max = sh.RATIO_GRID[0], sh.RATIO_GRID[-1]
    a = c * c - q * q * v_c
    if a <= 0:
        r_lo, r_hi = r_min, r_max
    else:
        root = q * float(np.sqrt(v_t * c * c + v_c * t * t - q * q * v_t * v_c))
        r_lo = min(max((t * c - root) / a, r_min), r_max)
        r_hi = max(min((t * c + root) / a, r_max), r_min)
    s = 100.0 * (1.0 - t / c)
    lo, hi = 100.0 * (1.0 - r_hi), 100.0 * (1.0 - r_lo)
    return {"saving_pct": s, "low_pct": lo, "high_pct": hi, "u_pct": max(s - lo, hi - s)}


def session_range(records: list, currency: str) -> dict:
    """A 90% range for the saving of one session from the two arms of one user: log cost per task, mu the difference of the arm means and sigma
    the square root of the difference of the arm variances (zero when negative); needs log rho independent of log y."""
    cells = sh._cells(records, currency)
    if len(cells) != 1:
        raise ValueError("one user only")
    tr, co = cells[0]
    if len(tr) < 2 or len(co) < 2 or np.any(tr <= 0) or np.any(co <= 0):
        raise ValueError("two positive costs in each arm are needed")
    lt, lc = np.log(tr), np.log(co)
    mu = float(lt.mean() - lc.mean())
    sigma = float(np.sqrt(max(0.0, lt.var(ddof=1) - lc.var(ddof=1))))
    return {"low_pct": 100.0 * (1.0 - float(np.exp(mu + Z90 * sigma))), "high_pct": 100.0 * (1.0 - float(np.exp(mu - Z90 * sigma))),
            "mu": mu, "sigma": sigma, "flat": bool(sigma == 0.0)}


def oracle_range(pool: dict, currency: str) -> dict:
    """The same form of range from the pool's true per-session log ratios (what the arms would give with no noise)."""
    g, f, _ = arrays(pool, currency)
    lr = np.log(g / f)
    mu, sigma = float(lr.mean()), float(lr.std(ddof=1))
    return {"low_pct": 100.0 * (1.0 - float(np.exp(mu + Z90 * sigma))), "high_pct": 100.0 * (1.0 - float(np.exp(mu - Z90 * sigma))),
            "mu": mu, "sigma": sigma}


def share_inside(values: np.ndarray, lo: float, hi: float) -> float:
    return float(np.mean((values >= lo) & (values <= hi)))


# --- cells -----------------------------------------------------------------------------------------------------
def cell_summary(rows: list, truth: float, refused: int) -> dict:
    """Coverage of the truth, widths and error of the point estimate over the used draws (rows of saving, low, high in percent)."""
    ok = np.asarray(rows, float).reshape(-1, 3)
    if len(ok) == 0:
        return {"draws_used": 0, "refused": refused, "coverage": 0.0, "median_u": float("nan"), "error_p90": float("nan"),
                "median_error": float("nan"), "excludes_zero": 0.0}
    sav, lo, hi = ok[:, 0], ok[:, 1], ok[:, 2]
    return {"draws_used": int(len(ok)), "refused": refused, "coverage": float(np.mean((lo <= truth) & (truth <= hi))),
            "median_u": float(np.median(np.maximum(sav - lo, hi - sav))), "error_p90": float(np.percentile(np.abs(sav - truth), 90)),
            "median_error": float(np.median(sav - truth)), "excludes_zero": float(np.mean((lo > 0) | (hi < 0)))}


def estimate(recs: list, currency: str, method: str, rng: np.random.Generator) -> tuple | None:
    """(saving, low, high) in percent, or None when the method refuses the draw."""
    try:
        if method == "fieller":
            r = fieller_range(recs, currency)
        else:
            r = sh.estimate_saving(recs, currency, LEVEL, PERMS if method == "randomization" else BOOT, int(rng.integers(0, 2 ** 31)), method=method)
    except ValueError:
        return None
    return r["saving_pct"], r["low_pct"], r["high_pct"]


def run_design(plist: list, totals: tuple, rng: np.random.Generator, draws: int, e2_totals: tuple = ()) -> dict:
    """E1 (and, for one pool, E2) over the totals. Every draw is one holdout, scored in all currencies."""
    out = {"e1": {}, "e2": {}}
    truth = {c: true_saving(plist, c) for c in CURRENCIES}
    for total in totals:
        per_user = max(2, total // len(plist))
        got = {m: {c: [] for c in CURRENCIES} for m in METHODS}
        e2 = {c: {"cov": [], "flat": 0, "refused": 0, "width": []} for c in CURRENCIES}
        for _ in range(draws):
            salt = str(int(rng.integers(0, 2 ** 62)))
            recs = draw_records(rng, plist, per_user, salt)
            for c in CURRENCIES:
                for m in METHODS:
                    g = estimate(recs, c, m, rng)
                    if g is not None:
                        got[m][c].append(g)
                if len(plist) == 1 and total in e2_totals:
                    try:
                        sr = session_range(recs, c)
                    except ValueError:
                        e2[c]["refused"] += 1
                        continue
                    e2[c]["cov"].append(share_inside(session_savings(plist[0], c), sr["low_pct"], sr["high_pct"]))
                    e2[c]["flat"] += int(sr["flat"])
                    e2[c]["width"].append(sr["high_pct"] - sr["low_pct"])
        out["e1"][str(total)] = {c: {m: cell_summary(got[m][c], truth[c], draws - len(got[m][c])) for m in METHODS} for c in CURRENCIES}
        if len(plist) == 1 and total in e2_totals:
            out["e2"][str(total)] = {c: {"coverage": float(np.mean(e2[c]["cov"])) if e2[c]["cov"] else 0.0, "draws_used": len(e2[c]["cov"]),
                                         "refused": e2[c]["refused"], "flat_share": e2[c]["flat"] / max(1, len(e2[c]["cov"])),
                                         "median_width": float(np.median(e2[c]["width"])) if e2[c]["width"] else float("nan")} for c in CURRENCIES}
    out["truth_pct"] = truth
    return out


# --- E3: spreads borrowed from elsewhere -----------------------------------------------------------------------
def leave_kind_out(pools: dict) -> dict:
    """The 5th to 95th percentile of the other kinds' per-session savings, and its coverage of the held-out kind's sessions."""
    out = {}
    for held in KINDS:
        out[held] = {}
        for c in CURRENCIES:
            others = np.concatenate([session_savings(pools[k], c) for k in KINDS if k != held])
            lo, hi = np.percentile(others, [5, 95])
            out[held][c] = {"low_pct": float(lo), "high_pct": float(hi), "coverage": share_inside(session_savings(pools[held], c), lo, hi)}
    return out


def t_range(others: np.ndarray) -> tuple:
    """mean +- t(0.95, k - 1) sd sqrt(1 + 1 / k) of k sessions: the range for one new session."""
    k = len(others)
    h = float(stats.t.ppf(1.0 - (1.0 - LEVEL) / 2.0, k - 1)) * float(others.std(ddof=1)) * float(np.sqrt(1.0 + 1.0 / k))
    return float(others.mean() - h), float(others.mean() + h)


def leave_session_out(pools: dict) -> dict:
    out = {}
    for kind in KINDS:
        out[kind] = {}
        for c in CURRENCIES:
            x = session_savings(pools[kind], c)
            inside = []
            for i in range(len(x)):
                lo, hi = t_range(np.delete(x, i))
                inside.append(lo <= x[i] <= hi)
            out[kind][c] = {"coverage": float(np.mean(inside)), "sessions": int(len(x))}
    return out


def example_check(pools: dict, seed: int = w.SEED) -> dict:
    """The worked example's session (the last of `packages`) against the ranges built without it."""
    pk = pools["packages"]
    six = {"fresh": pk["fresh"], "sessions": pk["sessions"][:-1]}
    recs = w.holdout_records(six, seed)
    out = {}
    for c in CURRENCIES:
        s = float(session_savings(pk, c)[-1])
        t_lo, t_hi = t_range(session_savings(six, c))
        o_all = np.concatenate([session_savings(pools[k], c) for k in ("confirm3", "spread20")])
        o_all6 = np.concatenate([o_all, session_savings(six, c)])
        a_lo, a_hi = np.percentile(o_all, [5, 95])
        b_lo, b_hi = np.percentile(o_all6, [5, 95])
        try:
            arms = session_range(recs, c)
        except ValueError:
            arms = None
        out[c] = {"example_pct": s,
                  "t_range_six": {"low_pct": t_lo, "high_pct": t_hi, "inside": bool(t_lo <= s <= t_hi)},
                  "other_kinds": {"low_pct": float(a_lo), "high_pct": float(a_hi), "inside": bool(a_lo <= s <= a_hi)},
                  "other_kinds_and_six": {"low_pct": float(b_lo), "high_pct": float(b_hi), "inside": bool(b_lo <= s <= b_hi)},
                  "arms_range_six_vs_six": None if arms is None else {"low_pct": arms["low_pct"], "high_pct": arms["high_pct"], "sigma": arms["sigma"],
                                                                      "inside": bool(arms["low_pct"] <= s <= arms["high_pct"])}}
    return out


def diagnostics(pools: dict) -> dict:
    """Per kind and currency: the oracle range, its coverage, the independence the derivation needs (correlation of log f / m with log rho), spread."""
    out = {}
    for kind in KINDS:
        out[kind] = {}
        for c in CURRENCIES:
            g, f, m = arrays(pools[kind], c)
            x = session_savings(pools[kind], c)
            o = oracle_range(pools[kind], c)
            corr = float(np.corrcoef(np.log(f / m), np.log(g / f))[0, 1]) if len(g) > 2 and np.std(np.log(f / m)) > 0 and np.std(np.log(g / f)) > 0 else float("nan")
            out[kind][c] = {"sessions": int(len(g)), "saving_mean_pct": float(x.mean()), "saving_sd_points": float(x.std(ddof=1)), "oracle_low_pct": o["low_pct"],
                            "oracle_high_pct": o["high_pct"], "oracle_coverage": share_inside(x, o["low_pct"], o["high_pct"]), "corr_logcost_logratio": corr}
    return out


# --- the whole round ---------------------------------------------------------------------------------------------
def analyse(pools: dict, seed: int = SEED, draws: int = DRAWS, single_totals: tuple = SINGLE_TOTALS, three_totals: tuple = THREE_TOTALS,
            e2_totals: tuple = E2_TOTALS) -> dict:
    rng = np.random.default_rng(seed)
    res = {"level": LEVEL, "draws": draws, "permutations": PERMS, "bootstrap": BOOT, "single_totals": list(single_totals), "three_totals": list(three_totals),
           "sessions": {k: len(pools[k]["sessions"]) for k in KINDS}, "e1": {}, "e2": {}, "truth_pct": {}}
    for kind in KINDS:
        d = run_design([pools[kind]], single_totals, rng, draws, e2_totals)
        res["e1"][kind], res["e2"][kind], res["truth_pct"][kind] = d["e1"], d["e2"], d["truth_pct"]
    d = run_design([pools[k] for k in KINDS], three_totals, rng, draws)
    res["e1"][THREE], res["truth_pct"][THREE] = d["e1"], d["truth_pct"]
    res["e3"] = {"leave_kind_out": leave_kind_out(pools), "leave_session_out": leave_session_out(pools), "example": example_check(pools)}
    res["diagnostics"] = diagnostics(pools)
    return res


def verdict(res: dict, gated_totals: tuple = GATED_TOTALS, draws: int | None = None) -> dict:
    """G1 and G2 per method over the gated cells, G3 for the per-session range, as in the diary entry."""
    draws = res["draws"] if draws is None else draws
    fails = {m: [] for m in METHODS}
    for design, by_total in res["e1"].items():
        for total in gated_totals:
            for c in CURRENCIES:
                for m in METHODS:
                    cell = by_total[str(total)][c][m]
                    if cell["coverage"] < COVERAGE_FLOOR or cell["refused"] > REFUSED_CEILING * draws:
                        fails[m].append(f"G1 {design} {total} {c}")
                    if not cell["median_u"] <= WIDTH_FACTOR * cell["error_p90"]:
                        fails[m].append(f"G2 {design} {total} {c}")
    e2_fails = [f"G3 {kind} {c}" for kind in KINDS for c in CURRENCIES if res["e2"][kind][str(E2_GATED_TOTAL)][c]["coverage"] < E2_FLOOR]
    return {"e1": {m: {"verdict": "SUPPORTED" if not f else "NOT SUPPORTED", "failed_cells": f} for m, f in fails.items()},
            "e2": {"verdict": "SUPPORTED" if not e2_fails else "NOT SUPPORTED", "failed_cells": e2_fails}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = analyse(load_pools())
    res["verdict"] = verdict(res)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    v = res["verdict"]
    print(json.dumps({"e1": {m: x["verdict"] for m, x in v["e1"].items()}, "e2": v["e2"]["verdict"]}))


if __name__ == "__main__":
    main()
