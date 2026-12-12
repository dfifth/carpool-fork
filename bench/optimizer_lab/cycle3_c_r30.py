"""Round 30, cycle 3: candidate C for one session. The replay of candidate B shrunk toward the package's solo history level, with a range from both errors.

Registered in the diary at 2026-12-12 09:28:41 UTC, before this code. For a session with measured cost g of its judged turns (positions 2 on), n_J judged
turns and no-Carpool cost F (the sum of the judged tasks' solo means):

- level  F_L = n_J * mean(h), h the solo-equivalent costs the user has at print time: one run of each other task of the package (not among the judged
  tasks) and the session's own first turn; log variance V_L = s^2 (1 / n_J + 1 / m), m = len(h), s^2 = (nu s_h^2 + NU0 s0^2) / (nu + NU0),
  s_h^2 the sample variance of log h (nu = m - 1), s0 the pooled within-package SD of log solo cost of the other families;
- replay F_R = candidate B's replay (K6 call count, launch identity, pricing), log variance V_R = mean squared session log error of the other families;
- log F_C = w log F_L + (1 - w) log F_R, w = V_R / (V_L + V_R), V_C = V_L V_R / (V_L + V_R);
- range for the saving 1 - g / F: [1 - g exp(Z sqrt V_C) / F_C, 1 - g exp(-Z sqrt V_C) / F_C].

    python -m bench.optimizer_lab.cycle3_c_r30 --out results/cycle3-c-r30.json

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
from bench.optimizer_lab import cycle2_b_r30 as c2

CURRENCIES = c2.CURRENCIES
FAMILIES = ("confirm3", "spread20", "packages", "pkgs30")
Z = 1.645
NU0 = 4
COVERAGE_FLOOR = 0.85
LIMITS = c2.LIMITS
BATCH_FAMILY = {"G1": "confirm3", "G2": "confirm3", "H": "spread20"}


def cost(row: dict) -> dict[str, float]:
    a = r13.assemble(r13.row_components(row))
    return {"calls": float(row["k"]), "total": a["total"], "usd": a["usd"]}


def solo_truth(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Per task, the mean of its fresh runs in the three currencies."""
    out = {}
    for t, v in r21.fresh_by_task(rows).items():
        cs = [cost(x) for x in v]
        out[t] = {q: float(np.mean([c[q] for c in cs])) for q in CURRENCIES}
    return out


def history_runs(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Per task, its first stored fresh run (by label): what one holdout run of the task would show."""
    out = {}
    for t, v in r21.fresh_by_task(rows).items():
        out[t] = cost(sorted(v, key=lambda x: str(x["label"]))[0])
    return out


def batch_sessions(family: str, rows: list[dict], package=lambda task: "one") -> list[dict]:
    """Per session of one batch: g, F, the replay F_R, n_J and the history values h (other tasks of the package, then the first turn)."""
    truth, hist = solo_truth(rows), history_runs(rows)
    out = []
    for s, rs in sorted(r13.session_rows(rows).items()):
        first, judged = rs[0], [r for r in rs if r["pos"] >= 2]
        launch = r13.launch_of(first)
        k6 = r25.k6(np.array([float(r["k"]) for r in judged]), np.array([float(r["carried"]) for r in judged]))
        g = {q: 0.0 for q in CURRENCIES}
        f = {q: 0.0 for q in CURRENCIES}
        fr = {q: 0.0 for q in CURRENCIES}
        for r, kk in zip(judged, k6):
            a = r13.assemble(r14.e8_components(r, launch, float(kk)))
            rep = {"calls": float(kk), "total": a["total"], "usd": a["usd"]}
            for q in CURRENCIES:
                g[q] += cost(r)[q]
                f[q] += truth[r["task"]][q]
                fr[q] += rep[q]
        jt = {r["task"] for r in judged}
        pkg = package(first["task"])
        others = sorted(t for t in hist if t not in jt and package(t) == pkg)
        h = {q: [hist[t][q] for t in others] + [cost(first)[q]] for q in CURRENCIES}
        out.append({"family": family, "session": s, "package": pkg, "n_j": len(judged), "g": g, "f": f, "f_replay": fr, "h": h,
                    "history_tasks": len(others)})
    return out


def group_logs(family_truths: list[tuple[str, dict, object]]) -> dict[str, dict[str, list[float]]]:
    """Per family, the log solo costs of its tasks grouped by package and currency; a task seen in several batches (G1, G2 and r24 share
    the fresh rows of batch A) counts once."""
    seen: dict[tuple, float] = {}
    for fam, truth, pkg in family_truths:
        for t, v in truth.items():
            for q in CURRENCIES:
                seen[(fam, pkg(t), q, t)] = float(np.log(v[q]))
    logs: dict[str, dict[str, list[float]]] = {f: {} for f in FAMILIES}
    for (fam, p, q, t), x in sorted(seen.items()):
        logs[fam].setdefault(f"{p}:{q}", []).append(x)
    return logs


def collect() -> tuple[list[dict], dict[str, dict[str, list[float]]]]:
    """All 36 stored sessions and, per family, the log solo costs of its tasks grouped by package for s0."""
    one, first_word = (lambda t: "one"), (lambda t: t.split("_")[0])
    batches = [(BATCH_FAMILY[b], rows, one) for b, rows in r23.load().items()]
    batches += [("confirm3", r24.load(), one), ("packages", r25.load(), first_word), ("pkgs30", c30.load(), first_word)]
    sessions = [s for fam, rows, pkg in batches for s in batch_sessions(fam, rows, pkg)]
    return sessions, group_logs([(fam, solo_truth(rows), pkg) for fam, rows, pkg in batches])


def pooled_sd(groups: list[list[float]]) -> float:
    """Pooled within-group SD (groups of one value add nothing)."""
    ss = sum(float(np.sum((np.array(x) - np.mean(x)) ** 2)) for x in groups if len(x) > 1)
    df = sum(len(x) - 1 for x in groups if len(x) > 1)
    return float(np.sqrt(ss / df))


def params(sessions: list[dict], logs: dict, held: str) -> dict[str, dict[str, float]]:
    """s0 and V_R per currency from the families other than `held`."""
    out = {}
    for q in CURRENCIES:
        groups = [v for fam, d in logs.items() if fam != held for key, v in d.items() if key.split(":")[1] == q]
        err = [np.log(s["f"][q] / s["f_replay"][q]) for s in sessions if s["family"] != held]
        out[q] = {"s0": pooled_sd(groups), "v_r": float(np.mean(np.square(err)))}
    return out


def estimate(n_j: int, h: list[float], f_replay: float, s0: float, v_r: float, nu0: int = NU0) -> dict:
    """F_C and V_C from the level and the replay."""
    lh = np.log(np.asarray(h, dtype=float))
    m = len(lh)
    nu = m - 1
    sh2 = float(np.var(lh, ddof=1)) if m > 1 else 0.0
    s2 = (nu * sh2 + nu0 * s0 ** 2) / (nu + nu0)
    f_level = n_j * float(np.mean(h))
    v_l = s2 * (1.0 / n_j + 1.0 / m)
    w = v_r / (v_l + v_r)
    f_c = float(np.exp(w * np.log(f_level) + (1 - w) * np.log(f_replay)))
    return {"f_level": f_level, "v_l": v_l, "w": w, "f_c": f_c, "v_c": v_l * v_r / (v_l + v_r)}


def saving_range(g: float, f_c: float, v_c: float, z: float = Z) -> tuple[float, float, float]:
    """(point, low, high) of the saving in percent."""
    sd = float(np.sqrt(v_c))
    return 100.0 * (1 - g / f_c), 100.0 * (1 - g * np.exp(z * sd) / f_c), 100.0 * (1 - g * np.exp(-z * sd) / f_c)


def score(sessions: list[dict], logs: dict) -> dict:
    par = {fam: params(sessions, logs, fam) for fam in FAMILIES}
    out = {"sessions": len(sessions), "per_family": {f: sum(s["family"] == f for s in sessions) for f in FAMILIES},
           "params": par, "currencies": {}}
    for q in CURRENCIES:
        rows, inside, half = [], [], []
        for s in sessions:
            p = par[s["family"]][q]
            est = estimate(s["n_j"], s["h"][q], s["f_replay"][q], p["s0"], p["v_r"])
            point, lo, hi = saving_range(s["g"][q], est["f_c"], est["v_c"])
            truth = c2.saving(s["g"][q], s["f"][q])
            inside.append(bool(lo <= truth <= hi))
            half.append(max(point - lo, hi - point))
            rows.append({"family": s["family"], "session": s["session"], "package": s["package"], "history_tasks": s["history_tasks"],
                         "truth_pct": truth, "point_pct": point, "low_pct": lo, "high_pct": hi, "inside": inside[-1], "w_level": est["w"]})
        fam = {f: float(np.mean([i for i, s in zip(inside, sessions) if s["family"] == f])) for f in FAMILIES}
        hw = {f: float(np.median([h for h, s in zip(half, sessions) if s["family"] == f])) for f in FAMILIES}
        out["currencies"][q] = {"coverage": float(np.mean(inside)), "inside": int(sum(inside)), "coverage_by_family": fam,
                                "median_half_width": float(np.median(half)), "median_half_width_by_family": hw,
                                "median_abs_point_error": float(np.median([abs(r["point_pct"] - r["truth_pct"]) for r in rows])), "rows": rows}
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
    sessions, logs = collect()
    res = score(sessions, logs)
    res["verdict"] = verdict(res)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res["verdict"]))


if __name__ == "__main__":
    main()
