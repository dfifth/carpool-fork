"""Round 23, after the scoring run: descriptive diagnostics of why D2 failed and how close K6 is to the noise floor of any single-run counterfactual.
Nothing here was registered, gated or used to change an estimator; the registered result is baseline-estimate-r23.json. Everything is recomputed from the
committed rows (the new batches G1, G2, H; the fresh runs of batches A and D). The questions were chosen after the result, so the numbers are leads for a
new sealed test, not results.

    python -m bench.optimizer_lab.baseline_estimate_r23_posthoc --out results/baseline-estimate-r23-posthoc.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r23 as m

RES = m.RES
SEED = 24024
SESSION_TASKS = 5      # positions 2 to 6
DRAWS = 4000


def _turns(rows: list[dict]) -> list[tuple[bool, float]]:
    """(carried-turn indicator, avoided calls = fresh mean minus calls made) for the grouped task-turns at positions 2 to 6."""
    truth = r21.truth_calls(rows)
    return [(float(r["carried"]) > 0, float(truth[r["task"]]) - float(r["k"])) for r in rows if r["kind"] == "grouped" and r["pos"] >= 2]


def _group(rows_by_batch: dict[str, list[dict]], batches: tuple[str, ...]) -> dict:
    x = [t for b in batches for t in _turns(rows_by_batch[b])]
    e = np.array([a for a, _ in x], dtype=float)
    a = np.array([v for _, v in x], dtype=float)
    return {"turns": int(len(x)), "carried": int(e.sum()),
            "corr_carried_avoided": float(np.corrcoef(e, a)[0, 1]) if e.std() > 0 and a.std() > 0 else None,
            "mean_avoided_carried": float(a[e > 0].mean()) if e.sum() else None,
            "mean_avoided_other": float(a[e == 0].mean()) if (1 - e).sum() else None}


def session_floor(fresh_rows: list[dict], seed: int = SEED, draws: int = DRAWS) -> dict:
    """The error no single-run counterfactual can beat: a session of five tasks of the fixture, one fresh run per task observed, the truth the mean of the other
    fresh runs of the same tasks (the registered truth is the mean of all of them, so this is the same kind of quantity with one run fewer)."""
    fresh = r21.fresh_by_task(fresh_rows)
    tasks = sorted(fresh)
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(draws):
        obs = tru = 0.0
        for i in rng.choice(len(tasks), size=SESSION_TASKS, replace=False):
            ks = np.array([float(r["k"]) for r in fresh[tasks[i]]])
            j = int(rng.integers(len(ks)))
            obs += ks[j]
            tru += float(np.delete(ks, j).mean())
        errs.append(abs(obs / tru - 1.0))
    e = np.array(errs)
    return {"tasks": len(tasks), "runs_per_task": sorted({len(v) for v in fresh.values()}), "median": float(np.median(e)), "p90": float(np.percentile(e, 90)), "draws": draws}


def reproducible(res_dir: Path = RES) -> dict:
    rows = m.load(res_dir)
    seen = r21.load_batches(res_dir)
    return {
        "d2_by_group_new_sessions": {"G1": _group(rows, ("G1",)), "G2": _group(rows, ("G2",)), "G": _group(rows, ("G1", "G2")), "H": _group(rows, ("H",)),
                                     "all": _group(rows, m.BATCHES)},
        "session_noise_floor_one_run_per_task": {"confirm3_batch_A": session_floor(seen["A"]), "spread20_batch_D": session_floor(seen["D"])},
        "seed": SEED, "session_tasks": SESSION_TASKS,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"label": "round 23 post hoc: descriptive only, nothing gated, chosen after the registered result; leads for a new sealed test, not results",
           "recomputable_from_the_repository": reproducible()}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    print(json.dumps(out["recomputable_from_the_repository"], indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
