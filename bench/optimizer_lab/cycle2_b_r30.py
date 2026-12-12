"""Round 30, cycle 2: candidate B for one session. The session's own record replayed (K6 call count, launch identity, pricing), with a relative-error range.

For a session with measured cost g (judged turns) and the replayed no-Carpool estimate fhat, the range for the saving 1 - g / f is
[1 - g (1 + e) / fhat, 1 - g (1 - e) / fhat], e the 90th percentile of |fhat / f - 1| over the sessions of the other families. f is the sum of the mean
fresh runs of the judged tasks (the stored truth of rounds 23 to 25). Stored sessions, no model call.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r23 as r23
from bench.optimizer_lab import baseline_estimate_r24 as r24
from bench.optimizer_lab import baseline_estimate_r25 as r25

CURRENCIES = ("calls", "total", "usd")
FAMILIES = ("confirm3", "spread20", "packages")
E_PERCENTILE = 90
COVERAGE_FLOOR = 0.85
LIMITS = {"usd": 15.0, "total": 25.0, "calls": 20.0}
FAMILY_OF = {"G1": "confirm3", "G2": "confirm3", "H": "spread20"}


def _session(family: str, rec: dict, rows: list[dict]) -> dict:
    """g, f and fhat of one session in the three currencies, from its record and the stored rows of its batch."""
    fresh = r21.fresh_by_task(rows)
    sess = r13.session_rows(rows)[rec["session"]]
    judged = [r for r in sess if r["pos"] >= 2]
    g = {q: 0.0 for q in ("total", "usd")}
    f = {q: 0.0 for q in g}
    for r in judged:
        a = r13.assemble(r13.row_components(r))
        mq = r13.mean_quantities([r13.assemble(r13.row_components(x)) for x in fresh[r["task"]]])
        for q in g:
            g[q] += a[q]
            f[q] += mq[q]
    out = {"family": family, "session": rec["session"],
           "g": {"calls": float(np.sum(rec["k"])), **g}, "f": {"calls": float(np.sum(rec["truth_t"])), **f}}
    out["fhat"] = {"calls": float(np.sum(rec["f_hat"])), **{q: f[q] * (1.0 + rec["priced"][q]) for q in g}}
    return out


def collect() -> list[dict]:
    out = []
    for batch, rows in r23.load().items():
        out += [_session(FAMILY_OF[batch], rec, rows) for rec in r23.session_records(rows)]
    rows24 = r24.load()
    out += [_session("confirm3", rec, rows24) for rec in r24.session_records(rows24)]
    rows25 = r25.load()
    out += [_session("packages", rec, rows25) for rec in r25.session_records(rows25)]
    return out


def saving(g: float, f: float) -> float:
    return 100.0 * (1.0 - g / f)


def error_bound(sessions: list, held: str, currency: str) -> float:
    """The 90th percentile of |fhat / f - 1| over the sessions of the families other than the held-out one."""
    err = [abs(s["fhat"][currency] / s["f"][currency] - 1.0) for s in sessions if s["family"] != held]
    return float(np.percentile(err, E_PERCENTILE))


def session_range(g: float, fhat: float, e: float) -> tuple:
    """(low, high) saving in percent; an error bound of 1 or more puts the upper end of f at infinity, so the lower saving end is minus infinity."""
    lo = -np.inf if e >= 1.0 else 100.0 * (1.0 - g * (1.0 + e) / fhat)
    hi = 100.0 * (1.0 - g * (1.0 - e) / fhat)
    return float(lo), float(hi)


def score(sessions: list) -> dict:
    out = {"sessions": len(sessions), "per_family": {f: sum(s["family"] == f for s in sessions) for f in FAMILIES}, "currencies": {}}
    for c in CURRENCIES:
        inside, half, rows = [], [], []
        for s in sessions:
            e = error_bound(sessions, s["family"], c)
            lo, hi = session_range(s["g"][c], s["fhat"][c], e)
            point = saving(s["g"][c], s["fhat"][c])
            truth = saving(s["g"][c], s["f"][c])
            inside.append(lo <= truth <= hi)
            half.append(max(point - lo, hi - point))
            rows.append({"family": s["family"], "session": s["session"], "truth_pct": truth, "point_pct": point, "low_pct": lo, "high_pct": hi, "e": e})
        fam = {f: float(np.mean([i for i, s in zip(inside, sessions) if s["family"] == f])) for f in FAMILIES}
        out["currencies"][c] = {"coverage": float(np.mean(inside)), "coverage_by_family": fam, "median_half_width": float(np.median(half)),
                                "max_half_width": float(np.max(half)), "rows": rows}
    return out


def verdict(res: dict) -> dict:
    fails, ok = [], []
    for c, v in res["currencies"].items():
        bad = []
        if v["coverage"] < COVERAGE_FLOOR:
            bad.append(f"coverage {c}")
        if not v["median_half_width"] <= LIMITS[c]:
            bad.append(f"width {c}")
        (fails if bad else ok).extend(bad if bad else [c])
    return {"go": sorted(ok), "failed": sorted(fails)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = score(collect())
    res["verdict"] = verdict(res)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res["verdict"]))


if __name__ == "__main__":
    main()
