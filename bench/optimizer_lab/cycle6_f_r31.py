"""Cycle 6: candidate F for dollars (total tokens under the same gate). The replay with each turn's own second-call write and an estimated harness bias.

Registered in the diary on 2026-12-12 (cycle 6 entry), before F was computed on any round-31 session. For a session with first turn giving
W1 = cw1 and L1 = ctx1, per judged turn t (grouped row r): w2_t = r.cw2, n_t = max(0, r.inp + r.cw - r.cw1 - r.cw2), uncached W1 + w2_t + n_t,
cache reads `r14.fresh_cr(k~_t, L1, W1, L1 + w2_t, n_t / r.k)`, output r.out. Call counts k~_t = lambda K6_t with lambda = F_C,calls / sum K6_t
(candidate C frozen, s0 = 0.320874, V_R = 0.023220). Bias b_q and spread V_S,q from the calibration family at the true call counts:
log F_F = log F*(lambda K6) + b_q, V_F = eps^2 V_C,calls + V_S,q (1 + 1 / n_cal), eps a central difference in log lambda (step 0.05).

    python -m bench.optimizer_lab.cycle6_f_r31 --out bench/optimizer_lab/results/cycle6-f-r31.json

Free test: calibration `pkgs30` (12 sessions), test `pkgs31` (8 sessions), scored once. Zero model calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r14 as r14
from bench.optimizer_lab import cycle3_c_r30 as c3
from bench.optimizer_lab import cycle4_d_r30 as c4

CURRENCIES = ("total", "usd")
STEP = 0.05
Z = c3.Z
LIMITS = {"total": 25.0, "usd": 15.0}
COVERAGE_FLOOR = 0.85
MIN_INSIDE = 7                           # of the 8 test sessions
S0, V_R = 0.320874, 0.023220             # candidate C's calls parameters, frozen at round 31's registration


def package(task: str) -> str:
    return task.split("_")[0]


def turn_parts(r: dict) -> tuple[float, float]:
    """(w2, n): the turn's second-call write and its writes after the first two calls."""
    w2 = float(r["cw2"] or 0.0)
    return w2, max(0.0, float(r["inp"] + r["cw"] - r["cw1"] - w2))


def priced(judged: list[dict], launch: dict, ks) -> dict[str, float]:
    """F*: total tokens and dollars of solo runs of the judged tasks with call counts ks."""
    out = {q: 0.0 for q in CURRENCIES}
    for r, kk in zip(judged, ks):
        w2, n = turn_parts(r)
        a = r13.assemble({"unc": launch["W1"] + w2 + n,
                          "cr": r14.fresh_cr(float(kk), launch["L1"], launch["W1"], launch["L1"] + w2, n / float(r["k"])), "out": float(r["out"])})
        for q in CURRENCIES:
            out[q] += a[q]
    return out


def inputs(family: str, rows: list[dict]) -> list[dict]:
    """Per session: g, F and C's inputs (candidate C's builder), the judged rows, K6, true calls and the launch (W1, L1 from the first turn)."""
    sess = {s["session"]: s for s in c3.batch_sessions(family, rows, package)}
    out = []
    for t in c4.batch_turns(family, rows):
        s = sess[t["session"]]
        out.append({"session": t["session"], "package": s["package"], "judged": t["judged"], "launch": {"W1": t["launch"]["W1"], "L1": t["launch"]["L1"]},
                    "k6": t["k6"], "k_true": t["k_true"], "g": s["g"], "f": s["f"], "n_j": s["n_j"], "h_calls": s["h"]["calls"],
                    "f_replay_calls": s["f_replay"]["calls"]})
    return out


def calibrate(cal: list[dict]) -> dict:
    """b_q and V_S,q: mean and mean squared deviation of log(F / F*(k_true)) over the calibration sessions."""
    err = {q: [] for q in CURRENCIES}
    for s in cal:
        star = priced(s["judged"], s["launch"], s["k_true"])
        for q in CURRENCIES:
            err[q].append(float(np.log(s["f"][q] / star[q])))
    b = {q: float(np.mean(v)) for q, v in err.items()}
    return {"b": b, "v_s": {q: float(np.mean(np.square(np.array(v) - b[q]))) for q, v in err.items()}, "n_cal": len(cal)}


def estimate(s: dict, cal: dict, step: float = STEP) -> dict[str, dict]:
    c = c3.estimate(s["n_j"], s["h_calls"], s["f_replay_calls"], S0, V_R)
    lam = c["f_c"] / float(np.sum(s["k6"]))
    mid = priced(s["judged"], s["launch"], lam * s["k6"])
    up = priced(s["judged"], s["launch"], lam * np.exp(step) * s["k6"])
    dn = priced(s["judged"], s["launch"], lam * np.exp(-step) * s["k6"])
    out = {}
    for q in CURRENCIES:
        eps = float((np.log(up[q]) - np.log(dn[q])) / (2 * step))
        out[q] = {"f_f": float(mid[q] * np.exp(cal["b"][q])), "eps": eps, "lambda": lam,
                  "v_f": eps ** 2 * c["v_c"] + cal["v_s"][q] * (1.0 + 1.0 / cal["n_cal"])}
    return out


def score(test: list[dict], cal: dict) -> dict:
    res = {"sessions": len(test), "calibration": cal, "currencies": {}}
    for q in CURRENCIES:
        rows = []
        for s in test:
            e = estimate(s, cal)[q]
            point, lo, hi = c3.saving_range(s["g"][q], e["f_f"], e["v_f"])
            truth = 100.0 * (1.0 - s["g"][q] / s["f"][q])
            rows.append({"session": s["session"], "package": s["package"], "truth_pct": truth, "point_pct": point, "low_pct": lo, "high_pct": hi,
                         "inside": bool(lo <= truth <= hi), "half_width": max(point - lo, hi - point), "eps": e["eps"]})
        res["currencies"][q] = {"rows": rows, "inside": int(sum(r["inside"] for r in rows)), "coverage": float(np.mean([r["inside"] for r in rows])),
                                "median_half_width": float(np.median([r["half_width"] for r in rows])),
                                "median_abs_point_error": float(np.median([abs(r["point_pct"] - r["truth_pct"]) for r in rows]))}
    return res


def verdict(res: dict) -> dict:
    go, failed = [], []
    for q, v in res["currencies"].items():
        bad = [f"coverage {q}"] * (v["coverage"] < COVERAGE_FLOOR) + [f"width {q}"] * (not v["median_half_width"] <= LIMITS[q])
        (failed.extend(bad) if bad else go.append(q))
    return {"go": sorted(go), "failed": sorted(failed)}


def main() -> None:
    from bench.optimizer_lab import confirm_r30 as c30
    from bench.optimizer_lab import confirm_r31 as cr
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cal = calibrate(inputs("pkgs30", c30.load()))
    res = score(inputs("pkgs31", cr.load()), cal)
    res["verdict"] = verdict(res)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res["verdict"]))


if __name__ == "__main__":
    main()
