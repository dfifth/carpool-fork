"""Round 25, post hoc: the range of a holdout built on real Carpool-style sessions instead of an injected saving.

Development only (design and predictions are in the diary entry written before the run). Part A, all data real: the stored paired sessions of three kinds of
work (confirm3: tiny tasks; spread20: tasks cut from standard-library modules; pkgs25: three real packages). A holdout of n sessions in two equal arms:
treated = a stored grouped session (the judged turns, positions 2 and later, with their measured cost), control = a solo session made of one randomly chosen
fresh run for each task of a randomly chosen stored session. The truth is the pooled measured saving of the same data (1 - grouped / mean fresh), per
currency (calls, total tokens = uncached + cache writes + cache reads + output, dollars at the list-price weights of round 13). Written: the median
error, the 5th and 95th percentiles and the 90th percentile of the absolute error (the u of S +- u). Part B, hybrid: the round-17 real users' cost per task,
pooled over users with the randomization inside each user (item 14), each treated session's cost multiplied by (1 - s) with s drawn from the measured
per-session savings of a kind; the saving ratio is applied independently of the user's cost, so this part is partly an injection. Only aggregates are written.

    python -m bench.optimizer_lab.baseline_estimate_r25_real --data <train.parquet> --out results/baseline-estimate-r25-real.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r17 as r17
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r25 as m25
from bench.optimizer_lab import baseline_estimate_r25_posthoc as ph

RES = Path(__file__).resolve().parent / "results"
SEED = 25033
DRAWS_A = 2000
DRAWS_B = 400
TOTALS_A = (4, 8, 16, 32, 64, 128, 256)
TOTALS_B = (120, 480, 1920, 7680)
MIN_SESSIONS = 10
CURRENCIES_A = ("calls", "total", "usd")
CURRENCIES_B = ("total", "usd")
KINDS = ("confirm3", "spread20", "pkgs25")


def run_cost(r: dict) -> dict:
    """Calls, total tokens and dollars of one run or turn row."""
    unc = r["inp"] + r["cw"]
    return {"calls": float(r["k"]), "total": float(unc + r["cr"] + r["out"]), "usd": float(r13.usd_of(unc, r["cr"], r["out"]))}


def load_kinds(res_dir: Path = RES) -> dict:
    """Per kind: the fresh runs by task and the stored grouped sessions (judged turns: tasks and measured cost)."""
    seen = r21.load_batches(res_dir)
    fresh_rows = {"confirm3": [r for r in seen["A"] if r["kind"] == "fresh"], "spread20": [r for r in seen["D"] if r["kind"] == "fresh"],
                  "pkgs25": [r for r in m25.load(res_dir) if r["kind"] == "fresh"]}
    out = {fx: {"fresh": {}, "sessions": []} for fx in KINDS}
    for fx, rows in fresh_rows.items():
        for r in rows:
            out[fx]["fresh"].setdefault(r["task"], []).append(run_cost(r))
    bysess: dict = {}
    for name, (fx, rows) in ph._session_batches(res_dir).items():
        for r in rows:
            if r["pos"] >= 2:
                bysess.setdefault((fx, name, r["session"]), []).append(r)
    for (fx, _, _), turns in sorted(bysess.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), str(kv[0][2]))):
        costs = [run_cost(r) for r in turns]
        out[fx]["sessions"].append({"tasks": [r["task"] for r in turns], "grouped": {c: float(sum(x[c] for x in costs)) for c in CURRENCIES_A}})
    return out


def fresh_mean(kind: dict, task: str, currency: str) -> float:
    return float(np.mean([x[currency] for x in kind["fresh"][task]]))


def population_saving(kind: dict, currency: str) -> float:
    """1 - total grouped cost / total expected fresh cost of the same tasks, over the stored sessions (the measured pooled saving, as a fraction)."""
    g = sum(s["grouped"][currency] for s in kind["sessions"])
    f = sum(fresh_mean(kind, t, currency) for s in kind["sessions"] for t in s["tasks"])
    return 1.0 - g / f


def session_savings(kind: dict, currency: str) -> np.ndarray:
    """1 - grouped / expected fresh cost, one value per stored session."""
    return np.array([1.0 - s["grouped"][currency] / sum(fresh_mean(kind, t, currency) for t in s["tasks"]) for s in kind["sessions"]])


def holdout_draw(rng: np.random.Generator, kind: dict, n_total: int, currency: str) -> float:
    """Printed saving of one holdout: n_total // 2 treated stored sessions against the rest as solo sessions built from fresh runs."""
    n_t = n_total // 2
    n_c = n_total - n_t
    sess = kind["sessions"]
    treated = float(np.mean([sess[i]["grouped"][currency] for i in rng.integers(0, len(sess), n_t)]))
    control = []
    for i in rng.integers(0, len(sess), n_c):
        control.append(sum(kind["fresh"][t][int(rng.integers(0, len(kind["fresh"][t])))][currency] for t in sess[i]["tasks"]))
    return 1.0 - treated / float(np.mean(control))


def _row(errs: np.ndarray) -> dict:
    return {"bias_median": float(np.median(errs)), "error_p5": float(np.percentile(errs, 5)), "error_p95": float(np.percentile(errs, 95)),
            "u_abs_error_p90": float(np.percentile(np.abs(errs), 90))}


def analyse_real(res_dir: Path = RES, seed: int = SEED, draws: int = DRAWS_A, totals: tuple = TOTALS_A) -> dict:
    rng = np.random.default_rng(seed)
    kinds = load_kinds(res_dir)
    out = {}
    for fx in KINDS:
        kind = kinds[fx]
        out[fx] = {"stored_sessions": len(kind["sessions"]), "fresh_runs": int(sum(len(v) for v in kind["fresh"].values())), "currencies": {}}
        for cur in CURRENCIES_A:
            s = population_saving(kind, cur)
            rows = {}
            for n in totals:
                est = np.array([holdout_draw(rng, kind, n, cur) for _ in range(draws)])
                rows[str(n)] = _row(100.0 * (est - s))
            out[fx]["currencies"][cur] = {"measured_saving_points": 100.0 * s, "per_session_saving_sd_points": 100.0 * float(session_savings(kind, cur).std()), "rows": rows}
    return out


def session_frame(tasks: pd.DataFrame) -> pd.DataFrame:
    s = tasks.groupby(["user", "session_id"]).agg(total=("total", "sum"), usd=("usd", "sum"), m=("task", "size")).reset_index()
    s = s[s["total"] > 0].copy()
    s["total_per_task"] = s["total"] / s["m"]
    s["usd_per_task"] = s["usd"] / s["m"]
    return s


def hybrid_draw(rng: np.random.Generator, arrays: list, savings: np.ndarray, per_user: int) -> float:
    """Printed saving of one pooled holdout on real users' costs: per user per_user sessions, half treated with the cost times (1 - s_i), s_i drawn from `savings`."""
    t_means, c_means = [], []
    for a in arrays:
        y = a[rng.integers(0, len(a), per_user)]
        treated = rng.permutation(per_user) < per_user // 2
        t = y[treated] * (1.0 - savings[rng.integers(0, len(savings), int(treated.sum()))])
        t_means.append(t.mean()); c_means.append(y[~treated].mean())
    return 1.0 - float(np.mean(t_means)) / float(np.mean(c_means))


def analyse_hybrid(sessions: pd.DataFrame, kinds: dict, seed: int = SEED, draws: int = DRAWS_B, totals: tuple = TOTALS_B, minimum_tasks: tuple = (("all", 1), ("6_plus_tasks", 6))) -> dict:
    rng = np.random.default_rng(seed + 1)
    out = {}
    for name, lo in minimum_tasks:
        sub = sessions[sessions["m"] >= lo]
        cnt = sub.groupby("user").size()
        users = sorted(cnt[cnt >= MIN_SESSIONS].index)
        out[name] = {"users": len(users), "kinds": {}}
        for fx in KINDS:
            out[name]["kinds"][fx] = {}
            for cur in CURRENCIES_B:
                col = "total_per_task" if cur == "total" else "usd_per_task"
                arrays = [sub.loc[sub["user"] == u, col].values.astype(float) for u in users]
                sav = session_savings(kinds[fx], cur)
                truth = float(sav.mean())
                rows = {}
                for n in totals:
                    per_user = max(2, round(n / len(users)))
                    est = np.array([hybrid_draw(rng, arrays, sav, per_user) for _ in range(draws)])
                    rows[str(n)] = _row(100.0 * (est - truth))
                out[name]["kinds"][fx][cur] = {"measured_saving_points": 100.0 * truth, "rows": rows}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the round-17 rounds parquet (not in the repository)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    calls = pd.read_parquet(a.data, columns=r17.CALL_COLUMNS)
    kinds = load_kinds()
    d = {"part_a_real_sessions": analyse_real(), "part_b_real_users_with_measured_savings": analyse_hybrid(session_frame(r17.build_tasks(calls)), kinds)}
    Path(a.out).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    print(json.dumps({fx: v["stored_sessions"] for fx, v in d["part_a_real_sessions"].items()}))


if __name__ == "__main__":
    main()
