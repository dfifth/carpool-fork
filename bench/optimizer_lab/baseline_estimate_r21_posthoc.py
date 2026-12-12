"""Round 21, after the scoring run: descriptive diagnostics of why the derivation failed in confirm3. Nothing here was registered, gated or used to change an
estimator; the registered result is baseline-estimate-r21.json. The first block is recomputed from the committed rows; the second block holds counts
taken from local model logs that are not in the repository and cannot be recomputed from it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r21 as r21

RES = Path(__file__).resolve().parent / "results"
FIXTURES = {"confirm3": ("A", "B", "C"), "spread20": ("D",)}


def session_ratios(batches: dict[str, list[dict]], letters: tuple[str, ...]) -> list[dict]:
    """Per session: grouped calls over the mean fresh calls of the same tasks (positions 2 to 6), and the task-noise-only sd of its log."""
    out = []
    for b in letters:
        rows = batches[b]
        tc = r21.truth_calls(rows)
        fresh = r21.fresh_by_task(rows)
        s2, _ = r21.noise_var(rows)
        for s, sess in sorted(r13.session_rows(rows).items()):
            judged = [r for r in sess if r["pos"] >= 2]
            g = float(sum(r["k"] for r in judged))
            f = float(sum(tc[r["task"]] for r in judged))
            var = sum((r["k"] / g) ** 2 * s2 for r in judged) + sum((tc[r["task"]] / f) ** 2 * s2 / len(fresh[r["task"]]) for r in judged)
            out.append({"batch": b, "session": s, "ratio": g / f, "calls": g, "truth": f, "noise_sd_log": float(np.sqrt(var))})
    return out


def oracle_floor(sessions: list[dict], rho: float) -> dict:
    """Session error when the fixture-level ratio is known exactly: the best any single fixture-wide ratio can do."""
    err = np.array([abs(x["calls"] / rho / x["truth"] - 1) for x in sessions])
    return {"median": float(np.median(err)), "p90": float(np.percentile(err, 90)), "n_sessions": len(sessions)}


def reproducible(batches: dict[str, list[dict]]) -> dict:
    out = {}
    for name, letters in FIXTURES.items():
        ss = session_ratios(batches, letters)
        logs = np.log([x["ratio"] for x in ss])
        sd = float(np.std(logs, ddof=1))
        noise = float(np.sqrt(np.mean([x["noise_sd_log"] ** 2 for x in ss])))
        rho = r21.ratio_of_sums([batches[b] for b in letters])
        out[name] = {"ratio_by_session": {f"{x['batch']}:{x['session']}": round(x["ratio"], 3) for x in ss},
                     "fixture_ratio": rho, "sd_log_ratio_between_sessions": sd, "sd_log_ratio_from_task_noise_alone": noise,
                     "excess_sd_log": float(np.sqrt(max(sd ** 2 - noise ** 2, 0.0))), "oracle_fixture_ratio_error": oracle_floor(ss, rho)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--local-log-part", required=True, help="JSON of counts taken from local logs (see the file's own label)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"label": "round 21 post hoc diagnostics (descriptive only; nothing registered, nothing gated; no estimator was changed)",
           "recomputable_from_the_repository": reproducible(r21.load_batches()),
           "from_local_logs_not_recomputable_from_the_repository": json.loads(Path(a.local_log_part).read_text())}
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: {"sd": round(v["sd_log_ratio_between_sessions"], 3), "noise": round(v["sd_log_ratio_from_task_noise_alone"], 3),
                          "oracle": {m: round(x, 3) if isinstance(x, float) else x for m, x in v["oracle_fixture_ratio_error"].items()}}
                      for k, v in res["recomputable_from_the_repository"].items()}))


if __name__ == "__main__":
    main()
