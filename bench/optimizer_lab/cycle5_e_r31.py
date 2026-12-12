"""Cycle 5: candidate E for dollars (total tokens under the same gate). Each part of a solo run's cost from its own source.

Registered in the diary on 2026-12-12 (cycle 5 entry), before any round-31 row was extracted. For a session with launch W1, W2, L1, L2 (its first
turn) and history H (the f1 solo runs of its package's tasks outside its judged tasks): u = mean non-launch writes (inp + cw - cw1 - cw2) over H,
o = mean output over H, gamma = mean non-launch writes per call over H; call counts k~_t = lambda K6_t with lambda = F_C,calls / sum K6_t
(candidate C frozen, s0 = 0.320874, V_R = 0.023220). Per judged turn: uncached W1 + W2 + u, cache reads `r14.fresh_cr(k~_t, L1, W1, L2, gamma)`,
output o. Log variance V_E = eps^2 V_C,calls + V_S, eps = d log F_E / d log lambda (central difference, step 0.05), V_S = mean squared session log
error of E at the true call counts over `pkgs30`'s 12 sessions. Range: [1 - g exp(z sqrt V_E) / F_E, 1 - g exp(-z sqrt V_E) / F_E].

    python -m bench.optimizer_lab.cycle5_e_r31 --out results/cycle5-e-r31.json

Free test: the 8 sessions of round 31 (scored once, only if round 31's M0 holds). Zero model calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r14 as r14
from bench.optimizer_lab import confirm_r30 as c30
from bench.optimizer_lab import cycle3_c_r30 as c3
from bench.optimizer_lab import cycle4_d_r30 as c4

CURRENCIES = ("total", "usd")
STEP = 0.05
Z = c3.Z
LIMITS = {"total": 25.0, "usd": 15.0}
COVERAGE_FLOOR = 0.85
S0, V_R = 0.320874, 0.023220             # candidate C's calls parameters, frozen at round 31's registration


def package(task: str) -> str:
    return task.split("_")[0]


def history_parts(rows: list[dict], judged_tasks: set, pkg: str) -> dict[str, float]:
    """u, o and gamma from the f1 solo runs of the package's tasks outside the judged tasks."""
    h = [r for r in rows if r["kind"] == "fresh" and r["label"] == "f1" and package(r["task"]) == pkg and r["task"] not in judged_tasks]
    if not h:
        raise ValueError(f"no history for package {pkg}")
    nl = np.array([r["inp"] + r["cw"] - r["cw1"] - r["cw2"] for r in h], dtype=float)
    k = np.array([r["k"] for r in h], dtype=float)
    return {"u": float(nl.mean()), "o": float(np.mean([r["out"] for r in h])), "gamma": float(np.mean(nl / k)), "n": len(h)}


def priced(launch: dict, parts: dict, ks) -> dict[str, float]:
    """Total tokens and dollars of solo runs with the given call counts, built from the launch and the history parts."""
    out = {q: 0.0 for q in CURRENCIES}
    for kk in ks:
        a = r13.assemble({"unc": launch["W1"] + launch["W2"] + parts["u"],
                          "cr": r14.fresh_cr(float(kk), launch["L1"], launch["W1"], launch["L2"], parts["gamma"]), "out": parts["o"]})
        for q in CURRENCIES:
            out[q] += a[q]
    return out


def inputs(family: str, rows: list[dict]) -> list[dict]:
    """Per session: g, F and C's inputs (from candidate C's builder), the judged turns' K6 and true calls, the launch and the history parts."""
    sess = {s["session"]: s for s in c3.batch_sessions(family, rows, package)}
    out = []
    for t in c4.batch_turns(family, rows):
        s = sess[t["session"]]
        parts = history_parts(rows, {r["task"] for r in t["judged"]}, s["package"])
        out.append({"session": t["session"], "package": s["package"], "launch": t["launch"], "k6": t["k6"], "k_true": t["k_true"], "parts": parts,
                    "g": s["g"], "f": s["f"], "n_j": s["n_j"], "h_calls": s["h"]["calls"], "f_replay_calls": s["f_replay"]["calls"]})
    return out


def structural_var(cal: list[dict]) -> dict[str, float]:
    """V_S per currency: mean squared log(F / F_E*) over the calibration sessions, F_E* priced at the true call counts."""
    err = {q: [] for q in CURRENCIES}
    for s in cal:
        star = priced(s["launch"], s["parts"], s["k_true"])
        for q in CURRENCIES:
            err[q].append(np.log(s["f"][q] / star[q]))
    return {q: float(np.mean(np.square(v))) for q, v in err.items()}


def estimate(s: dict, v_s: dict[str, float], step: float = STEP) -> dict[str, dict]:
    c = c3.estimate(s["n_j"], s["h_calls"], s["f_replay_calls"], S0, V_R)
    lam = c["f_c"] / float(np.sum(s["k6"]))
    mid = priced(s["launch"], s["parts"], lam * s["k6"])
    up = priced(s["launch"], s["parts"], lam * np.exp(step) * s["k6"])
    dn = priced(s["launch"], s["parts"], lam * np.exp(-step) * s["k6"])
    out = {}
    for q in CURRENCIES:
        eps = float((np.log(up[q]) - np.log(dn[q])) / (2 * step))
        out[q] = {"f_e": mid[q], "eps": eps, "v_e": eps ** 2 * c["v_c"] + v_s[q], "lambda": lam}
    return out


def score(test: list[dict], v_s: dict[str, float]) -> dict:
    res = {"sessions": len(test), "v_s": v_s, "currencies": {}}
    for q in CURRENCIES:
        rows = []
        for s in test:
            e = estimate(s, v_s)[q]
            point, lo, hi = c3.saving_range(s["g"][q], e["f_e"], e["v_e"])
            truth = 100.0 * (1.0 - s["g"][q] / s["f"][q])
            rows.append({"session": s["session"], "package": s["package"], "truth_pct": truth, "point_pct": point, "low_pct": lo, "high_pct": hi,
                         "inside": bool(lo <= truth <= hi), "half_width": max(point - lo, hi - point), "eps": e["eps"]})
        res["currencies"][q] = {"rows": rows, "inside": int(sum(r["inside"] for r in rows)), "coverage": float(np.mean([r["inside"] for r in rows])),
                                "median_half_width": float(np.median([r["half_width"] for r in rows])),
                                "median_abs_point_error": float(np.median([abs(r["point_pct"] - r["truth_pct"]) for r in rows]))}
    return res


def verdict(res: dict, valid: bool) -> dict:
    if not valid:
        return {"valid": False, "go": [], "failed": sorted(CURRENCIES)}
    go, failed = [], []
    for q, v in res["currencies"].items():
        bad = [f"coverage {q}"] * (v["coverage"] < COVERAGE_FLOOR) + [f"width {q}"] * (not v["median_half_width"] <= LIMITS[q])
        (failed.extend(bad) if bad else go.append(q))
    return {"valid": True, "go": sorted(go), "failed": sorted(failed)}


def main() -> None:
    from bench.optimizer_lab import confirm_r31 as cr
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows31 = cr.load()
    valid = cr.m0(rows31)["all_ok"]
    v_s = structural_var(inputs("pkgs30", c30.load()))
    res = score(inputs("pkgs31", rows31), v_s)
    res["verdict"] = verdict(res, valid)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res["verdict"]))


if __name__ == "__main__":
    main()
