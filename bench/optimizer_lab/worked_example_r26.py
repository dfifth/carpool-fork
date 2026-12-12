"""Round 26, worked example (demonstration, nothing gated): one Carpool session of six tasks and its measured saving.

Six new bug-fix tasks (fixture `demo26`: the engine and runner of `pkgs25`, a new seed) were run twice alone (repetitions f1 and f2, fresh one-task
agents) and once as one session of six task-turns with one agent. The truth of a task is the mean of its two solo runs. Reported, in six currencies
(model calls, total tokens, cache reads, uncached input, output, dollars at the list-price weights of round 13): the saving of the judged turns
(positions 2 to 6) and of the whole session against that truth, the saving task by task, the run-to-run noise of the two solo repetitions, and what the
product would have printed for this session from the six earlier sessions of the same kind (item 15, real packages): the paired saving of those
sessions with a bootstrap over whole sessions, the cost without Carpool that follows, C / (1 - S), against the measured one, and, as an addition, the
range of `carpool.saving_holdout.estimate_saving` on a holdout built from those six sessions. Only counts are written (no prompt, reply, path or id).

    python -m bench.optimizer_lab.worked_example_r26 --runmap RUNMAP.json --workspace WS --fixture FIXTURE --out results/worked-example-r26.json
    python -m bench.optimizer_lab.worked_example_r26 --rows results/worked-example-r26.json   # re-derive the report from the stored counts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r25 as m25
from bench.optimizer_lab import baseline_estimate_r25_real as real
from bench.optimizer_lab import live_r25 as l25
from carpool import saving_holdout as sh

RES = Path(__file__).resolve().parent / "results"
OUT_NAME = "worked-example-r26.json"
SEED = 26002
RESAMPLES = 2000
LEVEL = 0.90
CURRENCIES = ("calls", "total", "cache_read", "uncached", "output", "usd")
KEEP = ("task", "label", "pos", "accepted", "continues", "k", "inp", "cw", "cr", "out")
FIXTURE_SEED_BASE = 26000100
FIXTURE_PACKAGE = "jsonschema"


def build_fixture(out: Path) -> dict:
    """Rebuild the six tasks (jsonschema: three in validators.py, three in cli.py) with the engine of `pkgs25` under the seed base of this example."""
    mp = l25.mp
    saved = (mp.PLAN, mp.SEED_BASE)
    mp.PLAN, mp.SEED_BASE = {FIXTURE_PACKAGE: saved[0][FIXTURE_PACKAGE]}, FIXTURE_SEED_BASE
    try:
        return mp.build(out)
    finally:
        mp.PLAN, mp.SEED_BASE = saved


def cost(r: dict) -> dict:
    """The six currencies of one run or turn row (a row holds the counters inp, cw, cr, out and the number of calls k)."""
    unc = r["inp"] + r["cw"]
    return {"calls": float(r["k"]), "total": float(unc + r["cr"] + r["out"]), "cache_read": float(r["cr"]), "uncached": float(unc),
            "output": float(r["out"]), "usd": float(r13.usd_of(unc, r["cr"], r["out"]))}


def extract(runmap: dict, workspace: Path, fixture: Path) -> list[dict]:
    """Counts-only rows of the fresh runs and of the session turns (the acceptance check runs against the demo fixture)."""
    orig = l25.check
    l25.check = lambda root, task, arm, fixture_=fixture: orig(root, task, arm, fixture_)
    try:
        rows = m25.extract_fresh(runmap, workspace, "demo") + m25.extract(runmap, workspace, "demo")
    finally:
        l25.check = orig
    return [{k: r.get(k) for k in KEEP} | {"kind": r["kind"]} for r in rows]


def truth(rows: list[dict]) -> dict:
    """Per task, per currency: the mean of the solo runs, and the runs themselves."""
    out: dict = {}
    for r in rows:
        if r["kind"] == "fresh":
            out.setdefault(r["task"], []).append(cost(r))
    return {t: {c: {"mean": float(np.mean([x[c] for x in runs])), "runs": [x[c] for x in runs]} for c in CURRENCIES} for t, runs in out.items()}


def session_turns(rows: list[dict]) -> list[dict]:
    return sorted((r for r in rows if r["kind"] == "grouped"), key=lambda r: r["pos"])


def saving(turns: list[dict], tr: dict) -> dict:
    """1 - session cost / expected solo cost of the same tasks, per currency (a fraction)."""
    out = {}
    for c in CURRENCIES:
        g = sum(cost(r)[c] for r in turns)
        f = sum(tr[r["task"]][c]["mean"] for r in turns)
        out[c] = {"session": g, "solo_mean": f, "saving": 1.0 - g / f}
    return out


def by_task(turns: list[dict], tr: dict, currency: str = "total") -> list[dict]:
    return [{"pos": r["pos"], "task": r["task"], "session": cost(r)[currency], "solo_mean": tr[r["task"]][currency]["mean"],
             "solo_f1": tr[r["task"]][currency]["runs"][0], "solo_f2": tr[r["task"]][currency]["runs"][1],
             "saving": 1.0 - cost(r)[currency] / tr[r["task"]][currency]["mean"]} for r in turns]


def noise(turns: list[dict], tr: dict) -> dict:
    """Run-to-run noise of the two solo repetitions: the saving of the judged turns against f1 alone and against f2 alone, and the per-task spread."""
    out = {}
    for c in CURRENCIES:
        g = sum(cost(r)[c] for r in turns)
        s1 = 1.0 - g / sum(tr[r["task"]][c]["runs"][0] for r in turns)
        s2 = 1.0 - g / sum(tr[r["task"]][c]["runs"][1] for r in turns)
        rel = [abs(tr[t][c]["runs"][0] - tr[t][c]["runs"][1]) / tr[t][c]["mean"] for t in tr]
        out[c] = {"saving_vs_f1": s1, "saving_vs_f2": s2, "task_gap_median": float(np.median(rel)), "task_gap_max": float(np.max(rel))}
    return out


def earlier(res_dir: Path = RES) -> dict:
    """The six stored sessions of real packages (item 15) as the product's history: judged turns and the solo runs of the same tasks."""
    return real.load_kinds(res_dir)["pkgs25"]


def paired_saving(kind: dict, currency: str, idx: np.ndarray | None = None) -> float:
    sess = kind["sessions"] if idx is None else [kind["sessions"][i] for i in idx]
    g = sum(s["grouped"][currency] for s in sess)
    f = sum(real.fresh_mean(kind, t, currency) for s in sess for t in s["tasks"])
    return 1.0 - g / f


def history_estimate(kind: dict, currency: str, seed: int = SEED, resamples: int = RESAMPLES, level: float = LEVEL) -> dict:
    """The saving of the stored sessions and its percentile range from a bootstrap over whole sessions (the solo means of the tasks stay fixed)."""
    rng = np.random.default_rng(seed)
    n = len(kind["sessions"])
    draws = np.array([paired_saving(kind, currency, rng.integers(0, n, n)) for _ in range(resamples)])
    lo, hi = np.percentile(draws, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return {"saving": paired_saving(kind, currency), "low": float(lo), "high": float(hi), "sessions": n}


def without_carpool(session_cost: float, est: dict) -> dict:
    """The cost the product would print for the session without Carpool, C / (1 - S), and the range that follows from the range of S."""
    return {"estimate": session_cost / (1.0 - est["saving"]), "low": session_cost / (1.0 - est["low"]), "high": session_cost / (1.0 - est["high"])}


def holdout_records(kind: dict, seed: int = SEED) -> list[dict]:
    """A holdout from the stored sessions: each as a Carpool session, and a solo session built from one random solo run per task of the same session.
    The stored cost is the total of the three token counters; it goes into `uncached` (the log's total is uncached + cache reads + output, so it is the same)."""
    rng = np.random.default_rng(seed)
    recs = []
    for s in kind["sessions"]:
        recs.append(sh.record("carpool", len(s["tasks"]), calls=s["grouped"]["calls"], uncached=s["grouped"]["total"], usd=s["grouped"]["usd"]))
        solo = [kind["fresh"][t][int(rng.integers(0, len(kind["fresh"][t])))] for t in s["tasks"]]
        recs.append(sh.record("solo", len(s["tasks"]), calls=sum(x["calls"] for x in solo), uncached=sum(x["total"] for x in solo),
                              usd=sum(x["usd"] for x in solo)))
    return recs


def printed(kind: dict, seed: int = SEED) -> dict:
    """What `estimate_saving` prints on that holdout, per currency (total tokens are logged in one counter: the three token counters are not split)."""
    recs = holdout_records(kind, seed)
    return {c: sh.estimate_saving(recs, currency=c, seed=seed) for c in ("calls", "total", "usd")}


def gap(meas: dict, est: dict) -> dict:
    """The measured saving of the session against what the history says, in points, and whether it lies inside the bootstrap range of the history."""
    return {c: {"measured_pct": 100 * meas[c]["saving"], "history_pct": 100 * est[c]["saving"], "gap_points": 100 * (meas[c]["saving"] - est[c]["saving"]),
                "inside_range": bool(est[c]["low"] <= meas[c]["saving"] <= est[c]["high"])} for c in est}


def report(rows: list[dict], res_dir: Path = RES) -> dict:
    tr = truth(rows)
    turns = session_turns(rows)
    judged = [r for r in turns if r["pos"] >= 2]
    kind = earlier(res_dir)
    est = {c: history_estimate(kind, c) for c in ("calls", "total", "usd")}
    meas = saving(judged, tr)
    return {
        "runs": {"fresh": sum(r["kind"] == "fresh" for r in rows), "turns": len(turns), "unaccepted": [r["task"] + "/" + str(r["label"]) for r in rows if not r["accepted"]],
                 "continues": int(sum(int(r.get("continues") or 0) for r in rows))},
        "judged": meas, "whole_session": saving(turns, tr), "by_task_total": by_task(turns, tr), "noise_judged": noise(judged, tr),
        "history": {c: est[c] for c in est}, "measured_vs_history": gap(meas, est),
        "list_price_usd": {"fresh_runs": float(sum(cost(r)["usd"] for r in rows if r["kind"] == "fresh")),
                           "session": float(sum(cost(r)["usd"] for r in rows if r["kind"] == "grouped"))},
        "without_carpool": {c: without_carpool(meas[c]["session"], est[c]) | {"measured": meas[c]["solo_mean"]} for c in est},
        "printed_by_estimate_saving": printed(kind),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runmap")
    ap.add_argument("--workspace")
    ap.add_argument("--fixture")
    ap.add_argument("--rows")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.rows:
        rows = json.loads(Path(a.rows).read_text())["rows"]
    else:
        rows = extract(json.loads(Path(a.runmap).read_text()), Path(a.workspace), Path(a.fixture))
    res = {"label": "round 26 worked example (demonstration, nothing gated): counts per run, one session of six tasks and two solo runs per task",
           "model": "claude-sonnet-5-5", "rows": rows, "report": report(rows)}
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res["report"], indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
