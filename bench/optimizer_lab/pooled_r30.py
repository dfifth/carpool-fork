"""Round 30, descriptive table after the confirmation: the error of the replayed cost over all 36 stored sessions (24 older ones in three families and
the 12 sessions of `pkgs30`), by family, and the largest error bound that the width limits of gate GA allow. Nothing here is a candidate and nothing is
scored against a gate: it shows what a bound estimated on seen sessions would have to be (a rescue variant on seen data is not allowed by the loop).

    python -m bench.optimizer_lab.pooled_r30 --out results/pooled-r30.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import confirm_r30 as c
from bench.optimizer_lab import cycle2_b_r30 as c2

PERCENTILES = (50, 75, 85, 90)


def all_sessions() -> list[dict]:
    new = c.sessions_of(c.load())
    for s in new:
        s["family"] = "pkgs30"
    return c2.collect() + new


def table(sessions: list[dict]) -> dict:
    out = {"n_sessions": len(sessions), "families": sorted({s["family"] for s in sessions}), "currencies": {}}
    for cur in c.CURRENCIES:
        err = lambda ss: np.array([abs(s["fhat"][cur] / s["f"][cur] - 1.0) for s in ss])
        ratio = float(np.median([s["g"][cur] / s["fhat"][cur] for s in sessions]))
        elim = c.LIMITS[cur] / (100.0 * ratio)
        fam = {}
        for f in out["families"]:
            ss = [s for s in sessions if s["family"] == f]
            e = err(ss)
            fam[f] = {"n": len(ss), "percentiles": {str(p): float(np.percentile(e, p)) for p in PERCENTILES}, "share_within_width_limit": float(np.mean(e <= elim))}
        out["currencies"][cur] = {"median_g_over_fhat": ratio, "e_allowed_by_the_width_limit": elim,
                                  "pooled_percentiles": {str(p): float(np.percentile(err(sessions), p)) for p in PERCENTILES},
                                  "pooled_share_within_width_limit": float(np.mean(err(sessions) <= elim)), "families": fam}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).write_text(json.dumps(table(all_sessions()), indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
