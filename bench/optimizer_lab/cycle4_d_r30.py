"""Round 30, cycle 4: candidate D for total tokens and dollars. The replay's price structure evaluated at candidate C's call count.

Registered in the diary at 2026-12-12 09:44:01 UTC, before this code. For a session: C's call estimate F_C,calls with log variance V_C,calls
(C as frozen, a family left out); lambda = F_C,calls / sum of the judged turns' K6 counts; each judged turn's call count k~_t = lambda K6_t;
F_D,q = sum over judged turns of the cost in currency q of `r14.e8_components(row, launch, k~_t)`. Log variance V_D,q = eps_q^2 V_C,calls + V_S,q,
eps_q = d log F_D,q / d log lambda (central difference, step 0.05), V_S,q = mean squared session log error log(F_q / F_q*) of the other families,
F_q* the replay priced at the true call counts. Range for the saving: [1 - g exp(z sqrt V_D) / F_D, 1 - g exp(-z sqrt V_D) / F_D].

    python -m bench.optimizer_lab.cycle4_d_r30 --out results/cycle4-d-r30.json

Stored rows only, zero model calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r14 as r14
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r23 as r23
from bench.optimizer_lab import baseline_estimate_r24 as r24
from bench.optimizer_lab import baseline_estimate_r25 as r25
from bench.optimizer_lab import confirm_r30 as c30
from bench.optimizer_lab import cycle3_c_r30 as c3

CURRENCIES = ("total", "usd")
FAMILIES = c3.FAMILIES
Z = c3.Z
STEP = 0.05
COVERAGE_FLOOR = 0.85
LIMITS = {q: c3.LIMITS[q] for q in CURRENCIES}


def priced(judged: list[dict], launch: dict, ks) -> dict[str, float]:
    """Total tokens and dollars of the judged turns replayed with the given call counts."""
    out = {q: 0.0 for q in CURRENCIES}
    for r, kk in zip(judged, ks):
        a = r13.assemble(r14.e8_components(r, launch, float(kk)))
        for q in CURRENCIES:
            out[q] += a[q]
    return out


def batch_turns(family: str, rows: list[dict]) -> list[dict]:
    """Per session: its judged rows, launch, K6 counts and the true call counts of its judged tasks."""
    truth = r21.truth_calls(rows)
    out = []
    for s, rs in sorted(r13.session_rows(rows).items()):
        judged = [r for r in rs if r["pos"] >= 2]
        k6 = r25.k6(np.array([float(r["k"]) for r in judged]), np.array([float(r["carried"]) for r in judged]))
        out.append({"family": family, "session": s, "judged": judged, "launch": r13.launch_of(rs[0]), "k6": k6,
                    "k_true": np.array([truth[r["task"]] for r in judged])})
    return out


def collect_turns() -> list[dict]:
    out = []
    for b, rows in r23.load().items():
        out += batch_turns(c3.BATCH_FAMILY[b], rows)
    out += batch_turns("confirm3", r24.load()) + batch_turns("packages", r25.load()) + batch_turns("pkgs30", c30.load())
    return out


def structural_var(sessions: dict, turns: dict, held: str) -> dict[str, float]:
    """V_S per currency: mean squared log(F / F*) over the sessions of the families other than `held`, F* the replay at the true call counts."""
    err = {q: [] for q in CURRENCIES}
    for key, t in turns.items():
        if t["family"] == held:
            continue
        star = priced(t["judged"], t["launch"], t["k_true"])
        for q in CURRENCIES:
            err[q].append(np.log(sessions[key]["f"][q] / star[q]))
    return {q: float(np.mean(np.square(v))) for q, v in err.items()}


def estimate(t: dict, f_c: float, v_c: float, v_s: dict[str, float], step: float = STEP) -> dict[str, dict]:
    """F_D, eps and V_D per currency for one session, from C's call estimate (f_c, v_c)."""
    lam = f_c / float(np.sum(t["k6"]))
    mid = priced(t["judged"], t["launch"], lam * t["k6"])
    up = priced(t["judged"], t["launch"], lam * np.exp(step) * t["k6"])
    dn = priced(t["judged"], t["launch"], lam * np.exp(-step) * t["k6"])
    out = {}
    for q in CURRENCIES:
        eps = (np.log(up[q]) - np.log(dn[q])) / (2 * step)
        out[q] = {"f_d": mid[q], "eps": float(eps), "v_d": float(eps ** 2 * v_c + v_s[q]), "lambda": lam}
    return out


def score(sessions: list[dict], logs: dict, turns: list[dict]) -> dict:
    sess = {(s["family"], s["session"]): s for s in sessions}
    tur = {(t["family"], t["session"]): t for t in turns}
    if set(sess) != set(tur):
        raise ValueError("sessions and turns differ")
    par = {fam: c3.params(sessions, logs, fam)["calls"] for fam in FAMILIES}
    vs = {fam: structural_var(sess, tur, fam) for fam in FAMILIES}
    rows = {q: [] for q in CURRENCIES}
    for key in sorted(sess):
        s, t = sess[key], tur[key]
        p = par[s["family"]]
        c = c3.estimate(s["n_j"], s["h"]["calls"], s["f_replay"]["calls"], p["s0"], p["v_r"])
        est = estimate(t, c["f_c"], c["v_c"], vs[s["family"]])
        for q in CURRENCIES:
            point, lo, hi = c3.saving_range(s["g"][q], est[q]["f_d"], est[q]["v_d"])
            truth = 100.0 * (1.0 - s["g"][q] / s["f"][q])
            rows[q].append({"family": s["family"], "session": s["session"], "truth_pct": truth, "point_pct": point, "low_pct": lo, "high_pct": hi,
                            "inside": bool(lo <= truth <= hi), "half_width": max(point - lo, hi - point), "eps": est[q]["eps"],
                            "lambda": est[q]["lambda"]})
    out = {"sessions": len(sess), "per_family": {f: sum(k[0] == f for k in sess) for f in FAMILIES},
           "params": {f: {"calls": par[f], "v_s": vs[f]} for f in FAMILIES}, "currencies": {}}
    for q, rs in rows.items():
        out["currencies"][q] = {
            "coverage": float(np.mean([r["inside"] for r in rs])), "inside": int(sum(r["inside"] for r in rs)),
            "median_half_width": float(np.median([r["half_width"] for r in rs])),
            "coverage_by_family": {f: float(np.mean([r["inside"] for r in rs if r["family"] == f])) for f in FAMILIES},
            "median_half_width_by_family": {f: float(np.median([r["half_width"] for r in rs if r["family"] == f])) for f in FAMILIES},
            "median_abs_point_error": float(np.median([abs(r["point_pct"] - r["truth_pct"]) for r in rs])), "rows": rs}
    return out


def verdict(res: dict) -> dict:
    go, failed = [], []
    for q, v in res["currencies"].items():
        bad = [f"coverage {q}"] * (v["coverage"] < COVERAGE_FLOOR) + [f"width {q}"] * (not v["median_half_width"] <= LIMITS[q])
        (failed.extend(bad) if bad else go.append(q))
    return {"go": sorted(go), "failed": sorted(failed)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sessions, logs = c3.collect()
    res = score(sessions, logs, collect_turns())
    res["verdict"] = verdict(res)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res["verdict"]))


if __name__ == "__main__":
    main()
