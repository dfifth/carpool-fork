"""Round 19, stage 1 (plan addendum T): the 24 first fresh runs of the `mixed19` fixture and the registered stop rule.

    python -m bench.optimizer_lab.baseline_estimate_r19_stage1 --runs bench/optimizer_lab/results/baseline-estimate-r19-stage1-runs.json \
        --reads-original N --out bench/optimizer_lab/results/baseline-estimate-r19-stage1.json

`--runs` holds the aggregate rows written by `baseline_estimate_r19 extract` (one per run, no text). `--reads-original` is the
count of runs whose tool calls named the installed library module (`live_r19.reads_original`, counted on the local
transcripts, which are never read here). The stop rule is the registered one: H1 (the cv of the task-mean calls is at least 0.40
and the 90th percentile of the task means at least 1.8 times their median) and at most 6 unaccepted runs; if either fails the
batch stops and is reported NOT INFORMATIVE. Reporting only: calls by task kind, calls against module size and fault count,
tokens per run, spend. Only aggregates and public fixture ids are written.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r19 as r19

OUT = Path(__file__).parent / "results" / "baseline-estimate-r19-stage1.json"
RUNS = Path(__file__).parent / "results" / "baseline-estimate-r19-stage1-runs.json"
MAX_READS = 6                     # clarification 5 of addendum T: more than 6 of the 24 first runs reaching the original stops the batch
STOP_PRICE_NOTE = "list-price equivalent (the fixture formula), the maintainer's subscription, no cash"


def _stats(values: list[float]) -> dict:
    v = np.asarray(values, float)
    return {"n": int(v.size), "mean": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4),
            "min": float(v.min()), "max": float(v.max())}


def summarise(rows: list[dict], manifest: dict[str, dict], reads_original: int) -> dict:
    fresh = [r for r in rows if r["kind"] == "fresh"]
    gate = r19.stage1(rows)
    go = bool(gate["go"] and reads_original <= MAX_READS)
    why = [] if go else (["H1 failed"] if not gate["h1"]["ok"] else []) + (["too many unaccepted runs"] if gate["unaccepted"] > r19.MAX_UNACCEPTED_STAGE1 else []) \
        + (["incomplete stage 1"] if not gate["complete"] else []) + (["reads of the original"] if reads_original > MAX_READS else [])
    calls = np.asarray([r["k"] for r in fresh], float)
    by_variant: dict[str, list[float]] = {}
    for r in fresh:
        by_variant.setdefault(manifest[r["task"]]["variant"], []).append(r["k"])
    lines = [manifest[r["task"]]["lines"] for r in fresh]
    failing = [manifest[r["task"]]["failing_at_start"] for r in fresh]
    total = [r["inp"] + r["cw"] + r["cr"] + r["out"] for r in fresh]
    return {
        "stage": "stage 1 of addendum T: one fresh run per task, 24 tasks",
        "rule": {"h1_cv_min": r19.H1_CV, "h1_p90_over_median_min": r19.H1_RATIO, "max_unaccepted": r19.MAX_UNACCEPTED_STAGE1},
        "stage1": gate,
        "go": go,
        "verdict": "GO to stage 2" if go else "NOT INFORMATIVE (" + ", ".join(why) + "): the registered stop rule ended the batch after stage 1; nothing was scored",
        "calls": {"all": _stats(list(calls)), "cv": round(float(calls.std(ddof=1) / calls.mean()), 4),
                  "sd_log": round(float(np.log(calls).std(ddof=1)), 4),
                  "by_variant": {k: _stats(v) for k, v in sorted(by_variant.items())},
                  "corr_with_module_lines": round(float(np.corrcoef(calls, lines)[0, 1]), 3),
                  "corr_with_failing_tests_at_start": round(float(np.corrcoef(calls, failing)[0, 1]), 3),
                  "mean_against_k_history": {"mean": round(float(calls.mean()), 4), "k": r19.K_HISTORY,
                                             "k_over_mean": round(r19.K_HISTORY / float(calls.mean()), 4)}},
        "tokens_per_run": {**_stats(total), "cv": round(float(np.std(total, ddof=1) / np.mean(total)), 4)},
        "integrity": {"models": sorted({m for r in fresh for m in r["models"]}), "cache_misses": int(sum(r["misses"] for r in fresh)),
                      "continue_messages": int(sum(r["continues"] for r in fresh)), "largest_cache_gap_tokens": float(max(r["gap_max"] for r in fresh)),
                      "reads_of_installed_original": int(reads_original), "stop_if_reads_more_than": MAX_READS},
        "spend_usd_scored_runs": round(r19.spend(fresh), 2), "price_note": STOP_PRICE_NOTE,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--reads-original", type=int, required=True)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    rows = json.loads(Path(a.runs).read_text())["rows"]
    manifest = json.loads((r19.FIXTURE / "manifest.json").read_text())["tasks"]
    result = summarise(rows, manifest, a.reads_original)
    Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(result["verdict"])


if __name__ == "__main__":
    main()
