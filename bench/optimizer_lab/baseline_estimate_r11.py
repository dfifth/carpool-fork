"""Round 11 (addendum L): public paired data on a Claude model.

One fixed suite of 12 tasks run under six session-length policies (a fresh session every
1, 2, 3, 4, 6 or 12 tasks), six replicates each (D1), plus one small task run five times
under seven Claude Code settings (D2). Offline, counters only; no text, no model call.

Claims (all frozen in addendum L before this module existed):
  L0  integrity of the recomputed cost against the dataset card;
  L1  single-run floor: pairs of runs of the same policy (a, b);
  L2  direction of the saving per counter (descriptive);
  L3  a shipped ratio kappa calibrated on three replicates, applied to one grouped run
      from the other three (the best case: a matched suite);
  L4  the launch identity on the uncached counter, launch size fitted on other policies.

Run:  PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r11 \
          --arsentev <runs_ucurve.csv> --harness <claude-code-harness-cost.csv> --out <json>
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

# --- frozen constants (addendum L) ---------------------------------------------------
PRICES = {"in": 2.00, "out": 10.00, "cr": 0.20, "cw": 4.00}   # USD per million tokens
N_TASKS = 12
BASELINE = 1
GROUPED = (2, 3, 4, 6, 12)
N_REPS = 6
N_CALIB = 3
CARD_COST = {1: 2.17, 2: 1.85, 3: 1.62, 4: 1.70, 6: 1.68, 12: 1.78}
L0_TOL = 0.01
L1A_MAX = 0.13            # median |log ratio| of usd
SAVE_RATIO = 0.85         # x_a <= 0.85 x_b prints a 15% saving
L1B_MAX = 0.10
L3_LIMITS = {             # (median, p90)
    "unc": (0.10, 0.20),
    "out": (0.15, 0.30),
    "cr": (0.10, 0.20),
    "total": (0.10, 0.20),
    "usd": (0.12, 0.25),
}
L4_MEDIAN = 0.10
L4_P90 = 0.20
L4_PLACEBO_MIN = 0.25
NEAR_ZERO = 0.02
RANGE_LEVEL = 0.90
D1_QUANTITIES = ("usd", "total", "unc", "out", "cr", "calls")
D2_QUANTITIES = ("usd", "total", "out")


# --- loading -------------------------------------------------------------------------
def usd_of(inp: float, out: float, cr: float, cw: float) -> float:
    """List-price equivalent in USD from the four counters (corrected prices)."""
    return (PRICES["in"] * inp + PRICES["out"] * out + PRICES["cr"] * cr + PRICES["cw"] * cw) / 1e6


def load_d1(path: str | Path) -> list[dict]:
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            inp = int(r["input_tokens"])
            out = int(r["output_tokens"])
            cw = int(r["cache_write_tokens"])
            cr = int(r["cache_read_tokens"])
            total = inp + out + cw + cr
            if "total_tokens" in r and r["total_tokens"] != "" and int(r["total_tokens"]) != total:
                raise ValueError("total_tokens is not the sum of the four counters")
            rows.append({
                "p": int(r["tasks_per_session"]), "rep": int(r["replicate"]),
                "sessions": int(r["sessions"]), "calls": int(r["model_calls"]),
                "out": float(out), "cr": float(cr), "unc": float(inp + cw),
                "total": float(total), "usd": usd_of(inp, out, cr, cw),
            })
    return rows


def load_d2(path: str | Path) -> list[dict]:
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            inp = int(r["input_tokens"])      # already includes cache reads and writes
            out = int(r["output_tokens"])
            rows.append({
                "cond": r["condition"], "run": int(r["run"]),
                "out": float(out), "total": float(inp + out),
                "usd": float(r["api_cost_usd"]),
            })
    return rows


def by_policy(rows: list[dict], q: str) -> dict[int, np.ndarray]:
    """Values of quantity q per policy, ordered by replicate number."""
    out: dict[int, np.ndarray] = {}
    for p in sorted({r["p"] for r in rows}):
        rs = sorted((r for r in rows if r["p"] == p), key=lambda r: r["rep"])
        out[p] = np.array([r[q] for r in rs], dtype=float)
    return out


def check_design(rows: list[dict]) -> None:
    for p in (BASELINE,) + GROUPED:
        n = sum(1 for r in rows if r["p"] == p)
        if n != N_REPS:
            raise ValueError(f"policy {p} has {n} runs, expected {N_REPS}")


# --- L0 ------------------------------------------------------------------------------
def l0(rows: list[dict]) -> dict:
    usd = by_policy(rows, "usd")
    per = {}
    for p, card in CARD_COST.items():
        m = float(np.mean(usd[p]))
        per[str(p)] = {"computed": round(m, 4), "card": card, "ok": abs(m - card) <= L0_TOL}
    return {"per_policy": per, "all_ok": all(v["ok"] for v in per.values())}


# --- L1 ------------------------------------------------------------------------------
def pair_stats(values: np.ndarray) -> tuple[list[float], list[bool]]:
    """Unordered |log(a/b)| and, over ordered pairs, whether a <= SAVE_RATIO b."""
    logs, flags = [], []
    for i, j in itertools.combinations(range(len(values)), 2):
        logs.append(abs(math.log(values[i] / values[j])))
    for i, j in itertools.permutations(range(len(values)), 2):
        flags.append(bool(values[i] <= SAVE_RATIO * values[j]))
    return logs, flags


def floor_of(groups: dict) -> dict:
    """groups: key -> array. Returns pooled and per-group floor statistics."""
    all_logs, all_flags, per = [], [], {}
    for k, v in groups.items():
        logs, flags = pair_stats(v)
        all_logs += logs
        all_flags += flags
        per[str(k)] = {
            "median_abs_log": round(float(np.median(logs)), 6),
            "false_saving_share": round(float(np.mean(flags)), 6),
            "cv": round(float(np.std(v, ddof=1) / np.mean(v)), 6),
        }
    return {
        "pairs": len(all_logs), "ordered_pairs": len(all_flags),
        "median_abs_log": round(float(np.median(all_logs)), 6),
        "median_ratio_error": round(float(math.expm1(np.median(all_logs))), 6),
        "false_saving_share": round(float(np.mean(all_flags)), 6),
        "by_group": per,
    }


def l1_d1(rows: list[dict]) -> dict:
    res = {}
    for q in D1_QUANTITIES:
        res[q] = floor_of(by_policy(rows, q))
    return res


def l1_d2(rows: list[dict]) -> dict:
    res = {}
    for q in D2_QUANTITIES:
        groups = {}
        for c in sorted({r["cond"] for r in rows}):
            groups[c] = np.array([r[q] for r in sorted((r for r in rows if r["cond"] == c),
                                                       key=lambda r: r["run"])], dtype=float)
        res[q] = floor_of(groups)
    return res


def l1_verdict(d1: dict) -> dict:
    a = d1["usd"]["median_abs_log"] <= L1A_MAX
    b_usd = d1["usd"]["false_saving_share"] <= L1B_MAX
    b_tot = d1["total"]["false_saving_share"] <= L1B_MAX
    return {"L1a": "SUPPORTED" if a else "NOT SUPPORTED",
            "L1b": "SUPPORTED" if (b_usd and b_tot) else "NOT SUPPORTED",
            "usd_median_abs_log": d1["usd"]["median_abs_log"],
            "usd_false_saving_share": d1["usd"]["false_saving_share"],
            "total_false_saving_share": d1["total"]["false_saving_share"]}


# --- L2 ------------------------------------------------------------------------------
def ratio_range(base: np.ndarray, grp: np.ndarray, level: float = RANGE_LEVEL) -> dict:
    """Ratio of means grouped / baseline with a Student-t range on the log ratio."""
    nb, ng = len(base), len(grp)
    mb, mg = float(np.mean(base)), float(np.mean(grp))
    logr = math.log(mg / mb)
    vb = (np.std(base, ddof=1) / mb) ** 2 / nb
    vg = (np.std(grp, ddof=1) / mg) ** 2 / ng
    se = math.sqrt(vb + vg)
    if se == 0.0:
        lo = hi = math.exp(logr)
    else:
        df = (vb + vg) ** 2 / (vb ** 2 / (nb - 1) + vg ** 2 / (ng - 1))
        t = float(stats.t.ppf(0.5 + level / 2, df))
        lo, hi = math.exp(logr - t * se), math.exp(logr + t * se)
    r = math.exp(logr)
    return {"ratio": r, "lo": lo, "hi": hi, "saving": 1 - r, "saving_lo": 1 - hi, "saving_hi": 1 - lo}


def l2(rows: list[dict]) -> dict:
    out = {}
    series = {q: by_policy(rows, q) for q in D1_QUANTITIES}
    for g in GROUPED:
        cell = {}
        for q in D1_QUANTITIES:
            rr = ratio_range(series[q][BASELINE], series[q][g])
            cell[q] = {k: round(v, 6) for k, v in rr.items()}
        sv_total, sv_usd = cell["total"]["saving"], cell["usd"]["saving"]
        cell["sign_total_vs_usd_differ"] = bool(sv_total * sv_usd < 0)
        cell["usd_near_zero"] = bool(abs(sv_usd) <= NEAR_ZERO)
        out[str(g)] = cell
    return out


# --- L3 ------------------------------------------------------------------------------
def next_policy(g: int) -> int:
    i = GROUPED.index(g)
    return GROUPED[(i + 1) % len(GROUPED)]


def l3_errors(series: dict[int, np.ndarray]) -> dict:
    """series: policy -> values by replicate. Returns the error lists of L3 and its placebos."""
    errs, p1, p2, by = [], [], [], {g: [] for g in GROUPED}
    idx = range(N_REPS)
    for g in GROUPED:
        for calib in itertools.combinations(idx, N_CALIB):
            test = [i for i in idx if i not in calib]
            c = list(calib)
            kappa = float(np.mean(series[BASELINE][c]) / np.mean(series[g][c]))
            nxt = next_policy(g)
            kappa_next = float(np.mean(series[BASELINE][c]) / np.mean(series[nxt][c]))
            truth = float(np.mean(series[BASELINE][test]))
            for r in test:
                x = float(series[g][r])
                e = kappa * x / truth - 1
                errs.append(e)
                by[g].append(e)
                p1.append(x / truth - 1)
                p2.append(kappa_next * x / truth - 1)
    return {"e": errs, "placebo1": p1, "placebo2": p2, "by_policy": by}


def summarize_abs(errs) -> dict:
    a = np.abs(np.asarray(errs, dtype=float))
    return {"n": int(a.size), "median": round(float(np.median(a)), 6),
            "p90": round(float(np.percentile(a, 90, method="linear")), 6),
            "max": round(float(np.max(a)), 6)}


def gate_l3(est: dict, placebo1: dict, lim_med: float, lim_p90: float) -> tuple[bool, bool, str]:
    """(informative, passes, verdict): the placebo kappa = 1 must miss the median limit
    (strictly), else the quantity is NOT INFORMATIVE; the estimator needs median and p90."""
    informative = placebo1["median"] > lim_med
    passes = est["median"] <= lim_med and est["p90"] <= lim_p90
    verdict = "NOT INFORMATIVE" if not informative else ("SUPPORTED" if passes else "NOT SUPPORTED")
    return informative, passes, verdict


def l3(rows: list[dict]) -> dict:
    res = {}
    for q, (lim_med, lim_p90) in L3_LIMITS.items():
        s = by_policy(rows, q)
        e = l3_errors(s)
        est, pl1, pl2 = summarize_abs(e["e"]), summarize_abs(e["placebo1"]), summarize_abs(e["placebo2"])
        informative, passes, verdict = gate_l3(est, pl1, lim_med, lim_p90)
        res[q] = {
            "limit_median": lim_med, "limit_p90": lim_p90,
            "estimator": est, "placebo_kappa_1": pl1, "placebo_other_policy": pl2,
            "gate_passes": bool(passes), "placebo_informative": bool(informative), "verdict": verdict,
            "by_policy_median": {str(g): round(float(np.median(np.abs(v))), 6) for g, v in e["by_policy"].items()},
        }
    return res


# --- L4 ------------------------------------------------------------------------------
def fit_launch(rows: list[dict], q: str, leave_out: int) -> tuple[float, float]:
    """OLS slope and intercept of quantity q on sessions over grouped policies other than
    leave_out. The baseline policy is never used."""
    xs, ys = [], []
    for r in rows:
        if r["p"] == BASELINE or r["p"] == leave_out:
            continue
        xs.append(r["sessions"])
        ys.append(r[q])
    slope, intercept = np.polyfit(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), 1)
    return float(slope), float(intercept)


def l4_for(rows: list[dict], q: str) -> dict:
    base_runs = [r for r in rows if r["p"] == BASELINE]
    truth = float(np.mean([r[q] for r in base_runs]))
    n_base_sessions = base_runs[0]["sessions"]
    errs, plc, by, slopes, intercepts = [], [], {}, {}, {}
    for g in GROUPED:
        slope, intercept = fit_launch(rows, q, g)
        slopes[str(g)] = round(slope, 3)
        intercepts[str(g)] = round(intercept, 3)
        by[g] = []
        for r in (r for r in rows if r["p"] == g):
            pred = r[q] + slope * (n_base_sessions - r["sessions"])
            e = pred / truth - 1
            errs.append(e)
            by[g].append(e)
            plc.append(r[q] / truth - 1)
    return {"estimator": summarize_abs(errs), "placebo_no_launch": summarize_abs(plc),
            "slope_by_leave_out": slopes, "intercept_by_leave_out": intercepts,
            "by_policy_median": {str(g): round(float(np.median(np.abs(v))), 6) for g, v in by.items()}}


def gate_l4(est: dict, placebo: dict) -> tuple[bool, bool, str]:
    """The no-launch placebo must have a median error of at least 25% (round 8 H6)."""
    informative = placebo["median"] >= L4_PLACEBO_MIN
    passes = est["median"] <= L4_MEDIAN and est["p90"] <= L4_P90
    verdict = "NOT INFORMATIVE" if not informative else ("SUPPORTED" if passes else "NOT SUPPORTED")
    return informative, passes, verdict


def l4(rows: list[dict]) -> dict:
    main = l4_for(rows, "unc")
    informative, passes, verdict = gate_l4(main["estimator"], main["placebo_no_launch"])
    return {"unc": main, "gate_passes": bool(passes), "placebo_informative": bool(informative),
            "verdict": verdict,
            "reported_not_gated": {"cr": l4_for(rows, "cr"), "calls": l4_for(rows, "calls")}}


# --- verdict -------------------------------------------------------------------------
def overall(l3_res: dict, l4_res: dict) -> str:
    full = (l3_res["usd"]["verdict"] == "SUPPORTED" and l3_res["total"]["verdict"] == "SUPPORTED"
            and l4_res["verdict"] == "SUPPORTED")
    if full:
        return "SUPPORTED AND USABLE ON THIS SUITE"
    if l4_res["verdict"] == "SUPPORTED" or l3_res["unc"]["verdict"] == "SUPPORTED":
        return "CANDIDATE"
    return "NOT SUPPORTED"


def run(d1_path, d2_path) -> dict:
    d1 = load_d1(d1_path)
    check_design(d1)
    d2 = load_d2(d2_path)
    res = {"addendum": "L", "data": {"d1_runs": len(d1), "d2_runs": len(d2)}}
    res["l0"] = l0(d1)
    res["l1"] = {"d1": l1_d1(d1), "d2": l1_d2(d2)}
    res["l1"]["verdict"] = l1_verdict(res["l1"]["d1"])
    res["l2"] = l2(d1)
    if res["l0"]["all_ok"]:
        res["l3"] = l3(d1)
        res["l4"] = l4(d1)
        res["verdict"] = overall(res["l3"], res["l4"])
    else:
        res["verdict"] = "NOT SCORED: L0 failed"
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arsentev", required=True)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = run(a.arsentev, a.harness)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(res["verdict"])


if __name__ == "__main__":
    main()
