"""Round 20 (addendum U): does the call-ratio mechanism hold when the call count varies by construction?

The fixture `fixtures/spread20` holds 24 tasks from six standard-library modules with 1, 2, 4 or 8 injected faults and a fail-fast test
command (two fresh runs per task, four grouped sessions of six with one task of each module, registered partition of `find_seed`).
The estimators, constants, gates and verdicts are those of round 19 (`baseline_estimate_r19`, unchanged); this module holds what is
specific to round 20: the fixture and its partition, the development probe's go rule, the stage-1 stop rule (with the reads-of-the-
original and spend rules) and the descriptive tables by fault count. Local steps, as in rounds 13, 15 and 19:

    python -m bench.optimizer_lab.baseline_estimate_r20 probe  --runs PROBE_RUNS.json --manifest PROBE_MANIFEST.json --reads-original N --out bench/optimizer_lab/results/baseline-estimate-r20-probe.json
    python -m bench.optimizer_lab.baseline_estimate_r20 stage1 --runs STAGE1_RUNS.json --reads-original N --out bench/optimizer_lab/results/baseline-estimate-r20-stage1.json
    python -m bench.optimizer_lab.baseline_estimate_r20 extract --runmap RUNMAP.json --workspace WORKSPACE --fresh-meta FRESH_META.json --out RUNS.json
    python -m bench.optimizer_lab.baseline_estimate_r20 score  --runs bench/optimizer_lab/results/baseline-estimate-r20-runs.json --out bench/optimizer_lab/results/baseline-estimate-r20.json

`extract` reads local transcripts (never printed or written) and writes one aggregate row per run; every other step reads only those
rows. Only aggregates and public fixture ids are written: no prompt, reply, path or session id.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r19 as r19

# --- frozen constants (addendum U) ---------------------------------------------------------------------
FIXTURE = Path(__file__).parent / "fixtures" / "spread20"
MODEL = r19.MODEL
REPS = ("u1", "u2")                 # replicate labels (r1 was used for same-named tasks in round 19)
LABELS = r19.LABELS                 # grouped sessions d1 to d4
SEED_START = 20265201
FAULT_BAND = 0.25                   # a session's mean fault count within 25% of the overall mean
MAX_READS = 6                       # stage 1: more than 6 of the 24 first runs reaching the installed original stops the batch
STAGE1_SPEND_STOP = 20.0
SPEND_CAP = 55.0
PROBE_RATIO_MIN = 3.0               # mean calls of the fix8 runs over the mean calls of the fix1 runs
PROBE_MIN_ACCEPTED, PROBE_MAX_CONTINUES, PROBE_MAX_READS = 5, 1, 1
PRICE_NOTE = "list-price equivalent (the fixture formula), the maintainer's subscription, no cash"


# --- fixture and partition ---------------------------------------------------------------------------------
def fixture_info(fixture: Path = FIXTURE) -> dict[str, dict]:
    """task -> {module, lines, variant, faults}: from tasks.json and manifest.json of the committed fixture."""
    tasks = json.loads((fixture / "tasks.json").read_text())
    manifest = json.loads((fixture / "manifest.json").read_text())["tasks"]
    return {t: {"module": manifest[t]["module"], "lines": int(manifest[t]["lines"]), "variant": manifest[t]["variant"],
                "faults": int(manifest[t]["faults"])} for t in sorted(tasks)}


def partition_ok(parts: list[list[str]], info: dict[str, dict]) -> bool:
    """No session holds two tasks of one module, and every session's mean fault count lies within FAULT_BAND of the overall mean."""
    overall = float(np.mean([info[t]["faults"] for s in parts for t in s]))
    for s in parts:
        mods = [info[t]["module"] for t in s]
        if len(set(mods)) != len(mods):
            return False
        if abs(float(np.mean([info[t]["faults"] for t in s])) / overall - 1.0) > FAULT_BAND:
            return False
    return True


def find_seed(info: dict[str, dict], start: int = SEED_START, limit: int = 2_000_000) -> int:
    """The first seed from `start` upward whose shuffle (four sessions of six) satisfies `partition_ok`."""
    tasks = sorted(info)
    for seed in range(start, start + limit):
        if partition_ok(r13.partition(tasks, seed), info):
            return seed
    raise ValueError("no seed found")


def partition_d(info: dict[str, dict], seed: int | None = None) -> dict[str, list[str]]:
    seed = find_seed(info) if seed is None else seed
    return {label: p for label, p in zip(LABELS, r13.partition(sorted(info), seed))}


# --- the development probe -----------------------------------------------------------------------------------
def probe_judge(rows: list[dict], manifest: dict[str, dict], reads_original: int) -> dict:
    """The frozen go rule of addendum U: (a) at least 5 of 6 runs accepted, each within one continue message; (b) the mean calls of the
    fix8 runs at least 3.0 times those of the fix1 runs; (c) at most 1 run reaches the installed original. Calls by level are reported."""
    fresh = [r for r in rows if r["kind"] == "fresh"]
    by: dict[str, list[float]] = {}
    for r in fresh:
        by.setdefault(manifest[r["task"]]["variant"], []).append(float(r["k"]))
    ok_runs = int(sum(bool(r["accepted"]) and r["continues"] <= PROBE_MAX_CONTINUES for r in fresh))
    a = bool(len(fresh) == 6 and ok_runs >= PROBE_MIN_ACCEPTED)
    ratio = float(np.mean(by["fix8"]) / np.mean(by["fix1"])) if by.get("fix8") and by.get("fix1") else None
    b = bool(ratio is not None and ratio >= PROBE_RATIO_MIN)
    c = bool(reads_original <= PROBE_MAX_READS)
    why = ([] if a else ["too few accepted runs"]) + ([] if b else ["calls do not grow enough with the fault count"]) + ([] if c else ["reads of the original"])
    total = [r["inp"] + r["cw"] + r["cr"] + r["out"] for r in fresh]
    return {
        "stage": "development probe of addendum U: six fresh runs on tasks outside the batch, not scored",
        "rule": {"accepted_min": PROBE_MIN_ACCEPTED, "continues_max_each": PROBE_MAX_CONTINUES, "fix8_over_fix1_calls_min": PROBE_RATIO_MIN,
                 "reads_original_max": PROBE_MAX_READS},
        "runs": len(fresh), "accepted_within_one_continue": ok_runs, "a_accepted": a,
        "calls_by_variant": {k: [round(x, 3) for x in v] for k, v in sorted(by.items())},
        "mean_calls_by_variant": {k: round(float(np.mean(v)), 4) for k, v in sorted(by.items())},
        "fix8_over_fix1": None if ratio is None else round(ratio, 4), "b_ratio": b,
        "reads_of_installed_original": int(reads_original), "c_reads": c,
        "go": bool(a and b and c),
        "verdict": "GO to stage 1" if a and b and c else "STOP (" + ", ".join(why) + "): the lever did not work; nothing more is run",
        "tokens_per_run": {"mean": round(float(np.mean(total)), 1), "min": float(min(total)), "max": float(max(total))},
        "integrity": {"models": sorted({m for r in fresh for m in r["models"]}), "cache_misses": int(sum(r["misses"] for r in fresh)),
                      "continue_messages": int(sum(r["continues"] for r in fresh))},
        "spend_usd": round(r19.spend(fresh), 2), "price_note": PRICE_NOTE,
    }


# --- stage 1 ------------------------------------------------------------------------------------------------
def _stats(values: list[float]) -> dict:
    v = np.asarray(values, float)
    return {"n": int(v.size), "mean": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4),
            "min": float(v.min()), "max": float(v.max())}


def stage1_report(rows: list[dict], manifest: dict[str, dict], reads_original: int) -> dict:
    """The check after the 24 first fresh runs: H1 (unchanged), at most 6 unaccepted, at most 6 reads of the original, spend within USD 20."""
    fresh = [r for r in rows if r["kind"] == "fresh"]
    gate = r19.stage1(rows)
    spend = r19.spend(fresh)
    go = bool(gate["go"] and reads_original <= MAX_READS and spend <= STAGE1_SPEND_STOP)
    why = [] if go else (["H1 failed"] if not gate["h1"]["ok"] else []) \
        + (["too many unaccepted runs"] if gate["unaccepted"] > r19.MAX_UNACCEPTED_STAGE1 else []) \
        + (["incomplete stage 1"] if not gate["complete"] else []) + (["reads of the original"] if reads_original > MAX_READS else []) \
        + (["spend above the stop"] if spend > STAGE1_SPEND_STOP else [])
    calls = np.asarray([r["k"] for r in fresh], float)
    by_variant: dict[str, list[float]] = {}
    for r in fresh:
        by_variant.setdefault(manifest[r["task"]]["variant"], []).append(r["k"])
    faults = [manifest[r["task"]]["faults"] for r in fresh]
    lines = [manifest[r["task"]]["lines"] for r in fresh]
    total = [r["inp"] + r["cw"] + r["cr"] + r["out"] for r in fresh]
    return {
        "stage": "stage 1 of addendum U: one fresh run per task, 24 tasks",
        "rule": {"h1_cv_min": r19.H1_CV, "h1_p90_over_median_min": r19.H1_RATIO, "max_unaccepted": r19.MAX_UNACCEPTED_STAGE1,
                 "max_reads_of_original": MAX_READS, "spend_stop_usd": STAGE1_SPEND_STOP},
        "stage1": gate, "go": go,
        "verdict": "GO to stage 2" if go else "NOT INFORMATIVE (" + ", ".join(why) + "): the registered stop rule ended the batch after stage 1; nothing was scored",
        "calls": {"all": _stats(list(calls)), "cv": round(float(calls.std(ddof=1) / calls.mean()), 4),
                  "sd_log": round(float(np.log(calls).std(ddof=1)), 4),
                  "by_variant": {k: _stats(v) for k, v in sorted(by_variant.items())},
                  "corr_with_faults": round(float(np.corrcoef(calls, faults)[0, 1]), 3),
                  "corr_with_module_lines": round(float(np.corrcoef(calls, lines)[0, 1]), 3),
                  "mean_against_k_history": {"mean": round(float(calls.mean()), 4), "k": r19.K_HISTORY,
                                             "k_over_mean": round(r19.K_HISTORY / float(calls.mean()), 4)}},
        "tokens_per_run": {**_stats(total), "cv": round(float(np.std(total, ddof=1) / np.mean(total)), 4)},
        "integrity": {"models": sorted({m for r in fresh for m in r["models"]}), "cache_misses": int(sum(r["misses"] for r in fresh)),
                      "continue_messages": int(sum(r["continues"] for r in fresh)), "largest_cache_gap_tokens": float(max(r["gap_max"] for r in fresh)),
                      "reads_of_installed_original": int(reads_original), "stop_if_reads_more_than": MAX_READS},
        "spend_usd_scored_runs": round(spend, 2), "price_note": PRICE_NOTE,
    }


# --- scoring: round 19's, plus the tables by fault count ------------------------------------------------------------
def call_ratio_by_variant(rows: list[dict], info: dict[str, dict]) -> dict:
    """Grouped over fresh calls of the later tasks (position 2 or later), by the task's fault count."""
    fk = r19.task_call_means([r for r in rows if r["kind"] == "fresh"])
    later = [r for r in rows if r["kind"] == "grouped" and r["pos"] >= 2]
    out = {}
    for v in sorted({info[r["task"]]["variant"] for r in later}, key=lambda x: info[next(t for t in info if info[t]["variant"] == x)]["faults"]):
        sub = [r for r in later if info[r["task"]]["variant"] == v]
        g, f = float(sum(r["k"] for r in sub)), float(sum(fk[r["task"]] for r in sub))
        out[v] = {"n": len(sub), "grouped_calls": g, "fresh_calls": round(f, 3), "ratio": round(g / f, 6)}
    return out


def error_by_variant(recs: list[dict], info: dict[str, dict], estimators: tuple = ("E10", "E8", "E2")) -> dict:
    out = {}
    for v in sorted({info[r["group"]]["variant"] for r in recs}, key=lambda x: info[next(t for t in info if info[t]["variant"] == x)]["faults"]):
        sub = [r for r in recs if info[r["group"]]["variant"] == v and r["pos"] >= 2]
        out[v] = {"n": len(sub)} | ({e: {q: {"median_abs": round(float(np.median([abs(r[e][q] / r["truth"][q] - 1) for r in sub])), 6),
                                              "signed_median": round(float(np.median([r[e][q] / r["truth"][q] - 1 for r in sub])), 6)}
                                       for q in ("total", "usd")} for e in estimators} if sub else {})
    return out


def score(payload: dict, expected: dict[str, list[str]] | None = None, info: dict[str, dict] | None = None) -> dict:
    expected = partition_d(fixture_info()) if expected is None else expected
    info = fixture_info() if info is None else info
    result = r19.score(payload, expected)
    result["fixture"] = "spread20"
    if "descriptive" in result:
        d = result["descriptive"]
        d["spend_cap"] = SPEND_CAP
        d["call_ratio_by_variant"] = call_ratio_by_variant(payload["rows"], info)
        allrecs = r19.predictions(payload["rows"])
        d["error_by_variant"] = error_by_variant([r for r in allrecs if r["pos"] >= 2], info)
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
    e.add_argument("--fixture", default=str(FIXTURE))
    e.add_argument("--label", default="")
    p = sub.add_parser("probe")
    p.add_argument("--runs", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--reads-original", type=int, required=True)
    p.add_argument("--out", required=True)
    g = sub.add_parser("stage1")
    g.add_argument("--runs", required=True)
    g.add_argument("--reads-original", type=int, required=True)
    g.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--runs", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "extract":
        runmap = json.loads(Path(a.runmap).read_text())
        meta = {(r["task"], r["label"]): r for r in json.loads(Path(a.fresh_meta).read_text())["per_run"]}
        payload = r13.extract(runmap, Path(a.workspace), meta, Path(a.fixture))
        payload["fixture"] = "spread20"
        payload["label"] = a.label or ("live measurement (Claude Code subagents on the maintainer's subscription): one-task sessions and "
                                       "six-task sessions of round 20; aggregates per run, no text")
        Path(a.out).write_text(json.dumps(payload, indent=1) + "\n")
        print(f"wrote {len(payload['rows'])} rows to {a.out}")
    elif a.cmd == "probe":
        rows = json.loads(Path(a.runs).read_text())["rows"]
        manifest = json.loads(Path(a.manifest).read_text())["tasks"]
        result = probe_judge(rows, manifest, a.reads_original)
        Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        print(result["verdict"])
    elif a.cmd == "stage1":
        rows = json.loads(Path(a.runs).read_text())["rows"]
        manifest = json.loads((FIXTURE / "manifest.json").read_text())["tasks"]
        result = stage1_report(rows, manifest, a.reads_original)
        Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        print(result["verdict"])
    else:
        result = score(json.loads(Path(a.runs).read_text()))
        Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        print(json.dumps(result["verdicts"]))


if __name__ == "__main__":
    main()
