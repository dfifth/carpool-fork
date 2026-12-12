"""Round 22, after the scoring run: descriptive diagnostics of why K5 failed D1, D2, P3 and P5. Nothing here was registered, gated or used to change an estimator;
the registered result is baseline-estimate-r22.json. Everything is recomputed from the committed rows (the new batches E1, E2, F; the stored carried-edit counts of
the seen batches A to D; the fresh runs). The constants fitted below come from the seen batches A to D only, and the idea was chosen after the new batches had
failed, so what it shows on E1, E2 and F is a lead for a new sealed test, not a result."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r22 as r22

RES = Path(__file__).resolve().parent / "results"
SEEN = ("A", "B", "C", "D")


def turns_seen(batches: dict[str, list[dict]], flow: list[dict]) -> list[dict]:
    """Positions 2 to 6 of the 16 seen sessions: calls made, carried edits, avoided calls (fresh mean minus calls made)."""
    by_key = {(f["batch"], f["session"], f["pos"]): f for f in flow}
    out = []
    for b in SEEN:
        tc = r21.truth_calls(batches[b])
        for s, rs in sorted(r13.session_rows(batches[b]).items()):
            for r in rs:
                if r["pos"] >= 2:
                    out.append({"batch": b, "session": s, "pos": r["pos"], "k": float(r["k"]), "e": float(by_key[(b, s, r["pos"])]["carried"]),
                                "avoided": float(tc[r["task"]]) - float(r["k"])})
    return out


def turns_new(rows_by_batch: dict[str, list[dict]]) -> list[dict]:
    out = []
    for b in r22.BATCHES:
        tc = r21.truth_calls(rows_by_batch[b])
        for s, rs in sorted(r13.session_rows(rows_by_batch[b]).items()):
            for r in rs:
                if r["pos"] >= 2:
                    out.append({"batch": b, "session": s, "pos": r["pos"], "task": r["task"], "k": float(r["k"]), "e": float(r["carried"]),
                                "avoided": float(tc[r["task"]]) - float(r["k"])})
    return out


def by_carried(turns: list[dict]) -> dict:
    """Mean avoided calls per task-turn with and without a carried edit."""
    out = {}
    for name, sel in (("no_carried_edit", lambda t: t["e"] == 0), ("one_or_more_carried_edits", lambda t: t["e"] > 0)):
        xs = [t["avoided"] for t in turns if sel(t)]
        out[name] = {"turns": len(xs), "mean_avoided_calls": float(np.mean(xs)) if xs else None}
    return out


def fit_line(turns: list[dict]) -> dict:
    """Least squares avoided = a + b * carried on the given turns."""
    e = np.array([t["e"] for t in turns])
    y = np.array([t["avoided"] for t in turns])
    b, a = np.polyfit(e, y, 1)
    return {"a": float(a), "b": float(b), "n_turns": len(turns)}


def session_errors(turns: list[dict], a: float, b: float) -> dict:
    """Per batch: session-level error of g + a + b * e summed over positions 2 to 6, against the fresh mean (signed median, median and 90th percentile of |error|)."""
    out = {}
    sessions = {}
    for t in turns:
        sessions.setdefault((t["batch"], t["session"]), []).append(t)
    for b_name in sorted({k[0] for k in sessions}):
        errs = []
        for (bb, s), ts in sorted(sessions.items()):
            if bb != b_name:
                continue
            truth = sum(t["k"] + t["avoided"] for t in ts)
            est = sum(t["k"] + a + b * t["e"] for t in ts)
            errs.append(est / truth - 1)
        out[b_name] = {"n_sessions": len(errs), "signed_median": float(np.median(errs)), "abs_median": float(np.median(np.abs(errs))),
                       "abs_p90": float(np.percentile(np.abs(errs), 90))}
    return out


def session_errors_indicator(turns: list[dict], c: float) -> dict:
    """Same as session_errors for g + c * 1[a carried edit in the turn] (a turn with a carried edit counts once, however many files)."""
    out = {}
    sessions = {}
    for t in turns:
        sessions.setdefault((t["batch"], t["session"]), []).append(t)
    for b_name in sorted({k[0] for k in sessions}):
        errs = []
        for (bb, s), ts in sorted(sessions.items()):
            if bb != b_name:
                continue
            truth = sum(t["k"] + t["avoided"] for t in ts)
            est = sum(t["k"] + c * (1.0 if t["e"] > 0 else 0.0) for t in ts)
            errs.append(est / truth - 1)
        out[b_name] = {"n_sessions": len(errs), "signed_median": float(np.median(errs)), "abs_median": float(np.median(np.abs(errs))),
                       "abs_p90": float(np.percentile(np.abs(errs), 90))}
    return out


def reproducible(res_dir: Path = RES) -> dict:
    batches = r21.load_batches(res_dir)
    flow = json.loads((res_dir / r22.FLOW_FILE).read_text())["rows"]
    seen = turns_seen(batches, flow)
    new = turns_new(r22.load(res_dir))
    line = fit_line(seen)
    c_ind = float(np.mean([t["avoided"] for t in seen if t["e"] > 0]))
    return {
        "indicator_constant_fitted_on_seen_A_to_D": c_ind,
        "indicator_applied_to_new_sessions": session_errors_indicator(new, c_ind),
        "indicator_applied_to_seen_sessions": session_errors_indicator(seen, c_ind),
        "avoided_calls_by_carried_edit_seen_A_to_D": by_carried(seen),
        "avoided_calls_by_carried_edit_new_E1_E2_F": by_carried(new),
        "line_fitted_on_seen_A_to_D": line,
        "line_fitted_on_new_E1_E2_F_for_reference": fit_line(new),
        "K5_a0_b1_on_new_sessions": session_errors(new, 0.0, 1.0),
        "line_from_seen_applied_to_new_sessions": session_errors(new, line["a"], line["b"]),
        "line_from_seen_applied_to_seen_sessions": session_errors(seen, line["a"], line["b"]),
        "mean_avoided_calls_per_turn": {"seen_A_to_D": float(np.mean([t["avoided"] for t in seen])), "new_E1_E2_F": float(np.mean([t["avoided"] for t in new]))},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"label": "round 22 post hoc diagnostics (descriptive only; nothing registered, nothing gated; no estimator was changed; the line is fitted on the seen batches A to D, "
                    "but it was chosen after E1, E2 and F had been scored)", "recomputable_from_the_repository": reproducible()}
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    r = res["recomputable_from_the_repository"]
    print(json.dumps({"line_seen": {k: round(v, 3) if isinstance(v, float) else v for k, v in r["line_fitted_on_seen_A_to_D"].items()},
                      "k5_new": {b: round(v["abs_median"], 3) for b, v in r["K5_a0_b1_on_new_sessions"].items()},
                      "line_on_new": {b: [round(v["signed_median"], 3), round(v["abs_median"], 3), round(v["abs_p90"], 3)] for b, v in r["line_from_seen_applied_to_new_sessions"].items()},
                      "avoided_by_carried_new": r["avoided_calls_by_carried_edit_new_E1_E2_F"]}))


if __name__ == "__main__":
    main()
