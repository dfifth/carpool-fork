"""Round 19 (addendum T): do the mechanism estimators hold on mixed real-code tasks, judged against replicate-mean fresh runs?

The fixture `fixtures/mixed19` holds 24 tasks from the Python standard library (two fresh runs per task, four grouped sessions
of six, registered partition of `find_seed`). Two local steps, as in rounds 13 and 15:

    python -m bench.optimizer_lab.baseline_estimate_r19 extract --runmap RUNMAP.json --workspace WORKSPACE \
        --fresh-meta FRESH_META.json --out bench/optimizer_lab/results/baseline-estimate-r19-runs.json
    python -m bench.optimizer_lab.baseline_estimate_r19 score --runs bench/optimizer_lab/results/baseline-estimate-r19-runs.json \
        --out bench/optimizer_lab/results/baseline-estimate-r19.json

`extract` is the round-13 extraction (local transcripts, never printed or written; one aggregate row per run). `score` reads
only those rows. The frozen design, estimators and gates are in PLAN-baseline-estimate.md, addendum T. Only aggregates and
public fixture ids are written: no prompt, reply, path or session id.

Estimators (task j >= 2 of a session; position 1 is observed): E0 placebo, E2 replay (round 13), E3 whole-session hold-out ratio,
E8 outside call ratio rho 0.72 with lambda 0.2, E9 history level K 4.625 with lambda 0.2, and **E10 (primary)**: E8 with
lambda 0.8, the between-task share of the variance of log calls (0.816 over 300 replicated cells, round 18), rounded down.
`stage1` is the check the plan runs on the first 24 fresh runs before anything else is spent (H1 and the acceptance rate).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r14 as r14
from bench.optimizer_lab import baseline_estimate_r15 as r15
from bench.optimizer_lab import baseline_estimate_r18 as r18
from bench.optimizer_lab.baseline_estimate_r11 import summarize_abs

# --- frozen constants (addendum T) ---------------------------------------------------------------------
FIXTURE = Path(__file__).parent / "fixtures" / "mixed19"
MODEL = r13.MODEL
N_TASKS, N_SESSIONS, N_POS, FRESH_PER_TASK = 24, 4, 6, 2
LABELS = ("d1", "d2", "d3", "d4")
RHO = 0.72                       # outside call ratio of addendum Q (batches A and B)
LAMBDA_E8 = 0.2                  # the fresh arm's call ICC on the uniform fixture (rounds 13 to 16)
LAMBDA_E10 = 0.8                 # between-task share of the variance of log calls, 0.816 in round 18, rounded down
K_HISTORY = 4.625                # addendum Q
SEED_START = 20264301
SIZE_BAND = 0.25                 # a session's mean module size within 25% of the overall mean
H1_CV, H1_RATIO = 0.40, 1.8
MAX_UNACCEPTED_STAGE1 = 6
SPEND_CAP = 50.0
CTX1_TOL, CW1_TOL, CTX2_TOL = 0.01, 0.02, 0.025       # M0 (c), now per task
GAP_TOL = r13.GAP_TOL
ESTIMATORS = ("E0", "E2", "E3", "E8", "E9", "E10")
JUDGED = ("E10", "E8", "E9", "E2")
PRIMARY = "E10"
SENSITIVITY = ((0.2, 0.72), (0.5, 0.72), (0.8, 0.65), (0.8, 0.775))      # (lambda, rho) for E10, descriptive
QUANTITIES = r13.QUANTITIES


# --- fixture ------------------------------------------------------------------------------------------------
def fixture_info(fixture: Path = FIXTURE) -> dict[str, dict]:
    """task -> {module, lines, variant}: from tasks.json and manifest.json of the committed fixture."""
    tasks = json.loads((fixture / "tasks.json").read_text())
    manifest = json.loads((fixture / "manifest.json").read_text())["tasks"]
    return {t: {"module": manifest[t]["module"], "lines": int(manifest[t]["lines"]), "variant": manifest[t]["variant"]}
            for t in sorted(tasks)}


def partition_ok(parts: list[list[str]], info: dict[str, dict]) -> bool:
    """No session holds two tasks of one module, and every session's mean module size lies within SIZE_BAND of the overall mean."""
    overall = float(np.mean([info[t]["lines"] for s in parts for t in s]))
    for s in parts:
        mods = [info[t]["module"] for t in s]
        if len(set(mods)) != len(mods):
            return False
        if abs(float(np.mean([info[t]["lines"] for t in s])) / overall - 1.0) > SIZE_BAND:
            return False
    return True


def find_seed(info: dict[str, dict], start: int = SEED_START, limit: int = 200000) -> int:
    """The first seed from `start` upward whose shuffle (four sessions of six) satisfies `partition_ok`."""
    tasks = sorted(info)
    for seed in range(start, start + limit):
        if partition_ok(r13.partition(tasks, seed), info):
            return seed
    raise ValueError("no seed found")


def partition_d(info: dict[str, dict], seed: int | None = None) -> dict[str, list[str]]:
    seed = find_seed(info) if seed is None else seed
    return {label: p for label, p in zip(LABELS, r13.partition(sorted(info), seed))}


# --- H1 and stage 1 ----------------------------------------------------------------------------------------
def task_call_means(fresh: list[dict]) -> dict[str, float]:
    by: dict[str, list[float]] = {}
    for r in fresh:
        by.setdefault(r["task"], []).append(float(r["k"]))
    return {t: float(np.mean(v)) for t, v in sorted(by.items())}


def heterogeneity(fresh: list[dict]) -> dict:
    """H1: the cv (sample SD over mean) of the tasks' mean fresh calls is at least 0.40, and the 90th percentile of the task
    means is at least 1.8 times their median."""
    means = np.array(list(task_call_means(fresh).values()))
    if len(means) < 2:
        return {"n_tasks": int(len(means)), "cv": None, "p90_over_median": None, "ok": False}
    cv = float(means.std(ddof=1) / means.mean())
    ratio = float(np.percentile(means, 90, method="linear") / np.median(means))
    return {"n_tasks": int(len(means)), "cv": round(cv, 6), "p90_over_median": round(ratio, 6),
            "median_calls": round(float(np.median(means)), 3), "min_calls": round(float(means.min()), 3),
            "max_calls": round(float(means.max()), 3), "ok": bool(cv >= H1_CV and ratio >= H1_RATIO)}


def stage1(rows: list[dict]) -> dict:
    """The check after the 24 first fresh runs: H1, and at most 6 runs unaccepted (the plan's stage-1 stop rules)."""
    fresh = [r for r in rows if r["kind"] == "fresh"]
    h1 = heterogeneity(fresh)
    unaccepted = int(sum(not r["accepted"] for r in fresh))
    complete = bool(len(fresh) == N_TASKS and len({r["task"] for r in fresh}) == N_TASKS)
    go = bool(complete and h1["ok"] and unaccepted <= MAX_UNACCEPTED_STAGE1)
    return {"fresh_runs": len(fresh), "complete": complete, "h1": h1, "unaccepted": unaccepted, "go": go}


# --- M0 --------------------------------------------------------------------------------------------------------
def m0_checks(rows: list[dict], expected: dict[str, list[str]] | None = None) -> dict:
    """Addendum T: 48 fresh runs (two per task), four complete sessions, launch comparable per task, cache identity."""
    fresh = [r for r in rows if r["kind"] == "fresh"]
    grouped = [r for r in rows if r["kind"] == "grouped"]
    ft = sorted({r["task"] for r in fresh})
    sessions = sorted({r["session"] for r in grouped})
    a = bool(len(fresh) == FRESH_PER_TASK * N_TASKS and len(ft) == N_TASKS
             and all(sum(r["task"] == t for r in fresh) == FRESH_PER_TASK for t in ft)
             and all(r["models"] == [MODEL] for r in fresh) and all(r["k"] >= 2 for r in fresh))
    b = bool(len(grouped) == N_SESSIONS * N_POS and len(sessions) == N_SESSIONS and sorted(r["task"] for r in grouped) == ft
             and all(sorted(r["pos"] for r in grouped if r["session"] == s) == list(range(1, N_POS + 1)) for s in sessions)
             and all(r["models"] == [MODEL] for r in grouped) and all(r["k"] >= 2 for r in grouped))
    if b and expected is not None:
        b = bool(all([r["task"] for r in sorted((r for r in grouped if r["session"] == s), key=lambda r: r["pos"])] == expected[s]
                     for s in sessions) and sorted(sessions) == sorted(expected))
    c, detail = False, None
    if a and b:
        detail = {"ctx1": [], "cw1": [], "ctx2": []}
        for r in (r for r in grouped if r["pos"] == 1):
            same = [x for x in fresh if x["task"] == r["task"]]
            for k in detail:
                detail[k].append(r[k] / float(np.median([x[k] for x in same])) - 1)
        c = bool(all(abs(x) <= CTX1_TOL for x in detail["ctx1"]) and all(abs(x) <= CW1_TOL for x in detail["cw1"])
                 and all(abs(x) <= CTX2_TOL for x in detail["ctx2"]))
    d = bool(rows and all(r["gap_max"] <= GAP_TOL for r in rows))
    return {"fresh_complete": a, "grouped_complete": b, "launch_comparable": c, "cache_identity": d,
            "launch_deviation_max": {k: round(max(abs(x) for x in v), 6) for k, v in detail.items()} if detail else None,
            "launch_deviation_signed": {k: [round(x, 6) for x in v] for k, v in detail.items()} if detail else None,
            "cache_miss_calls": int(sum(r["misses"] for r in rows)), "gap_max": int(max((r["gap_max"] for r in rows), default=0)),
            "all_ok": bool(a and b and c and d)}


# --- estimators --------------------------------------------------------------------------------------------------
def predictions(rows: list[dict], lam10: float | None = None, rho: float | None = None) -> list[dict]:
    """One record per grouped task: round 15's E2, E3, E8 (lambda 0.2), E9 (K 4.625, lambda 0.2) and E10 = E8 at lambda 0.8."""
    lam10 = LAMBDA_E10 if lam10 is None else lam10
    rho = RHO if rho is None else rho
    base = r15.predictions(rows, level=K_HISTORY, lam=LAMBDA_E8, rho=rho)
    alt = r15.predictions(rows, level=K_HISTORY, lam=lam10, rho=rho)
    out = []
    for b, a in zip(base, alt):
        assert (b["session"], b["pos"], b["group"]) == (a["session"], a["pos"], a["group"])
        out.append({k: v for k, v in b.items() if k != "E9a"} | {"E10": a["E8"]})
    return out


def task_tertiles(fresh: list[dict]) -> dict[str, int]:
    """Tertile (0 low, 1 middle, 2 high) of each task by its mean fresh calls (sorted ranks, ties by task id)."""
    means = task_call_means(fresh)
    order = sorted(means, key=lambda t: (means[t], t))
    n = len(order)
    return {t: min(2, (3 * i) // n) for i, t in enumerate(order)}


def call_ratio_by_tertile(rows: list[dict]) -> dict:
    fresh = [r for r in rows if r["kind"] == "fresh"]
    terts = task_tertiles(fresh)
    fk = task_call_means(fresh)
    later = [r for r in rows if r["kind"] == "grouped" and r["pos"] >= 2]
    out = {}
    for t in (0, 1, 2):
        sub = [r for r in later if terts[r["task"]] == t]
        if sub:
            g = float(sum(r["k"] for r in sub))
            f = float(sum(fk[r["task"]] for r in sub))
            out[f"tertile={t}"] = {"n": len(sub), "grouped_calls": g, "fresh_calls": round(f, 3), "ratio": round(g / f, 6)}
    return out


def error_by_tertile(recs: list[dict], rows: list[dict], estimators: tuple = ("E10", "E8", "E2")) -> dict:
    terts = task_tertiles([r for r in rows if r["kind"] == "fresh"])
    out = {}
    for t in (0, 1, 2):
        sub = [r for r in recs if terts[r["group"]] == t and r["pos"] >= 2]
        out[f"tertile={t}"] = {"n": len(sub)} | {
            e: {q: {"median_abs": round(float(np.median([abs(r[e][q] / r["truth"][q] - 1) for r in sub])), 6),
                    "signed_median": round(float(np.median([r[e][q] / r["truth"][q] - 1 for r in sub])), 6)}
                for q in ("total", "usd")} for e in estimators} if sub else {"n": 0}
    return out


def sensitivity(rows: list[dict]) -> dict:
    out = {}
    for lam, rho in SENSITIVITY:
        cases = [r for r in predictions(rows, lam10=lam, rho=rho) if r["pos"] >= 2]
        out[f"lambda={lam},rho={rho}"] = {
            q: summarize_abs([r["E10"][q] / r["truth"][q] - 1 for r in cases]) for q in ("unc", "cr", "total", "usd")}
    return out


def call_icc(calls: np.ndarray) -> float | None:
    """ICC(1) of log calls over tasks of replicate runs (round 18's definition); None when it is undefined (no variance at all)."""
    try:
        return round(r18.icc(calls), 6)
    except ZeroDivisionError:
        return None


def spend(rows: list[dict]) -> float:
    return float(sum(r13.assemble(r13.row_components(r))["usd"] for r in rows))


def judge_all(ev: dict, cases: list[dict], session: dict, m0: dict, h1: dict) -> dict:
    """Addendum T: the verdicts of addendum P, with INVALID first and NOT INFORMATIVE when the tasks are not mixed (H1)."""
    out = {}
    for e in JUDGED:
        j = r15.judge(e, ev, cases, session, m0)
        if j["verdict"] != "INVALID" and not h1["ok"]:
            j["verdict"] = "NOT INFORMATIVE"
        out[e] = j
    return out


def score(payload: dict, expected: dict[str, list[str]] | None = None) -> dict:
    rows = payload["rows"]
    m0 = m0_checks(rows, expected)
    fresh = [r for r in rows if r["kind"] == "fresh"]
    h1 = heterogeneity(fresh)
    result = {"label": payload.get("label"), "m0": m0, "h1": h1}
    if not m0["all_ok"]:                  # a failed data check stops the scoring; the check numbers are the result
        result["verdicts"] = {e: "INVALID" for e in JUDGED}
        return result
    allrecs = predictions(rows)
    cases = [r for r in allrecs if r["pos"] >= 2]
    groups = r13.fresh_groups(rows)
    aa = r13.aa_errors(groups)
    ev = r15.evaluate(cases, aa, ESTIMATORS)
    session = r15.session_level(allrecs, rows, ESTIMATORS)
    judged = judge_all(ev, cases, session, m0, h1)
    grouped = [r for r in rows if r["kind"] == "grouped"]
    sess = r13.session_rows(rows)
    calls = np.array([[float(x["k"]) for x in runs] for runs in
                      ([r for r in fresh if r["task"] == t] for t in sorted(groups))])
    result |= {
        "n_cases": len(cases), "task_level": ev, "session_level": session, "judged": judged,
        "verdicts": {e: judged[e]["verdict"] for e in JUDGED}, "primary": PRIMARY,
        "descriptive": {
            "noise_floor": {q: {"aa_median": ev[q]["aa_median"], "aa_p90": ev[q]["aa_p90"]} for q in QUANTITIES},
            "round18_reference": {"total_median": 0.1953, "total_p90": 0.690, "dollars_median": 0.191},
            "call_icc_log": call_icc(calls),
            "calls_fresh_by_task": {t: round(v, 3) for t, v in task_call_means(fresh).items()},
            "call_ratio": r14.batch_ratio(rows), "call_ratio_by_tertile": call_ratio_by_tertile(rows),
            "error_by_tertile": error_by_tertile(cases, rows),
            "sensitivity_E10": sensitivity(rows),
            "saving_all": {q: round(r13.saving_of(allrecs, q), 6) for q in QUANTITIES},
            "saving_cases": {q: round(r13.saving_of(cases, q), 6) for q in QUANTITIES},
            "by_position": r13.by_key(allrecs, "pos"), "by_session": r13.by_key(allrecs, "session"),
            "signed_by_position": {e: {q: r15.signed_by(cases, "pos", e, q) for q in ("total", "usd")} for e in ("E10", "E2")},
            "calls_per_task": {"fresh": round(float(np.mean([r["k"] for r in fresh])), 3),
                               "grouped": round(float(np.mean([r["k"] for r in grouped])), 3)},
            "accepted": {"grouped": int(sum(r["accepted"] for r in grouped)), "of": len(grouped),
                         "fresh": int(sum(r["accepted"] for r in fresh)), "fresh_of": len(fresh)},
            "continues": {"grouped": int(sum(r["continues"] for r in grouped)), "fresh": int(sum(r["continues"] for r in fresh))},
            "session_usd": {s: round(sum(r13.assemble(r13.row_components(r))["usd"] for r in rs), 4) for s, rs in sess.items()},
            "spend_usd_list_price_equivalent": round(spend(rows), 4), "spend_cap": SPEND_CAP,
            "misses": int(sum(r["misses"] for r in rows))},
    }
    return result


# --- command line ------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--runmap", required=True)
    e.add_argument("--workspace", required=True)
    e.add_argument("--fresh-meta", required=True)
    e.add_argument("--out", required=True)
    g = sub.add_parser("stage1")
    g.add_argument("--runs", required=True)
    s = sub.add_parser("score")
    s.add_argument("--runs", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "extract":
        runmap = json.loads(Path(a.runmap).read_text())
        meta = {(r["task"], r["label"]): r for r in json.loads(Path(a.fresh_meta).read_text())["per_run"]}
        payload = r13.extract(runmap, Path(a.workspace), meta, FIXTURE)
        payload["fixture"] = "mixed19"
        payload["label"] = ("live measurement (Claude Code subagents on the maintainer's subscription): one-task sessions and "
                            "six-task sessions of round 19; aggregates per run, no text")
        Path(a.out).write_text(json.dumps(payload, indent=1) + "\n")
        print(f"wrote {len(payload['rows'])} rows to {a.out}")
    elif a.cmd == "stage1":
        print(json.dumps(stage1(json.loads(Path(a.runs).read_text())["rows"]), indent=1))
    else:
        payload = json.loads(Path(a.runs).read_text())
        result = score(payload, partition_d(fixture_info()))
        Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        print(json.dumps(result["verdicts"]))


if __name__ == "__main__":
    main()
