"""Round 24, after the scoring run: descriptive diagnostics of why K6 failed P1 (worst session) and P3 (false savings) in long sessions, and how far the
cold-start reference of one task (Deviation 1) moved rounds 22 and 23. Nothing here was registered, gated or used to change an estimator; the registered
result is baseline-estimate-r24.json. Everything is recomputed from the committed rows. The questions were chosen after the result, so the numbers are
leads for a new sealed test, not results.

    python -m bench.optimizer_lab.baseline_estimate_r24_posthoc --out results/baseline-estimate-r24-posthoc.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import baseline_estimate_r23 as r23
from bench.optimizer_lab import baseline_estimate_r24 as m
from bench.optimizer_lab import call_signatures as cs

RES = m.RES
FRESH_RHO_FROM = {"confirm3": "D", "spread20": "A"}   # the call-to-tool-use ratio of the other fixture's fresh runs (never the fixture's own truth)


def _cell(vals: list[float]) -> dict:
    return {"n": len(vals), "mean_avoided": float(np.mean(vals)) if vals else None}


def structure_of_long_runs(rows: list[dict]) -> dict:
    """Judged turns (positions 2 to 12): the grouped call count k against the carried indicator, the mean avoided calls in each cell, the sessions' modal k."""
    tc = r21.truth_calls(rows)
    gr = [r for r in rows if r["kind"] == "grouped" and r["pos"] >= 2]
    cells: dict[str, list[float]] = {}
    sessions: dict[str, dict] = {}
    for r in gr:
        key = f"carried={int(r['carried'] > 0)},k={int(r['k'])}"
        cells.setdefault(key, []).append(float(tc[r["task"]]) - float(r["k"]))
    for s in m.LABELS:
        ks = [int(r["k"]) for r in gr if r["session"] == s]
        mode, n_mode = Counter(ks).most_common(1)[0]
        avoided = [float(tc[r["task"]]) - float(r["k"]) for r in gr if r["session"] == s]
        sessions[s] = {"turns": len(ks), "k_counts": {str(k): ks.count(k) for k in sorted(set(ks))}, "modal_k": mode, "share_at_mode": n_mode / len(ks),
                       "mean_avoided": float(np.mean(avoided))}
    first = [r for r in rows if r["kind"] == "grouped" and r["pos"] == 1]
    return {"cells": {k: _cell(v) for k, v in sorted(cells.items())}, "sessions": sessions,
            "position_1_k": {r["session"]: int(r["k"]) for r in sorted(first, key=lambda r: r["session"])},
            "position_1_truth": {r["session"]: float(tc[r["task"]]) for r in sorted(first, key=lambda r: r["session"])},
            "fresh_calls_overall": {"mean": float(np.mean([r["k"] for r in rows if r["kind"] == "fresh"])),
                                    "cv": float(np.std([tc[t] for t in tc]) / np.mean(list(tc.values())))}}


def false_savings(recs: list[dict]) -> dict:
    """The low-saving turns (true saving under SAVE_PRINT) that K6 prints a saving for (printed share at least SAVE_PRINT), by session."""
    out = {"by_session": {}, "n_low": 0, "n_false": 0}
    for r in recs:
        k, e, f = r["k"], r["e"], r["truth_t"]
        ind = (e > 0).astype(float)
        printed = m.C6 * ind / (k + m.C6 * ind)
        low = (1.0 - k / f) < m.SAVE_PRINT
        false = low & (printed >= m.SAVE_PRINT)
        out["by_session"][r["session"]] = {"low": int(low.sum()), "false": int(false.sum())}
        out["n_low"] += int(low.sum())
        out["n_false"] += int(false.sum())
    return out


def _price_of(rows: list[dict]) -> dict:
    mq = r13.mean_quantities([r13.assemble(r13.row_components(x)) for x in rows])
    return {q: float(mq[q]) for q in ("total", "usd")}


def reference_effect(res_dir: Path = RES) -> dict:
    """Rounds 22 and 23 scored with the batch A reference of to_binary_r3 as stored (cold start) and with the four warm repair runs instead."""
    prior = json.loads((res_dir / "prior-art-call-count.json").read_text())
    repair = json.loads((res_dir / m.REPAIR_FILE).read_text())["batches"][m.REPAIR_BATCH]["rows"]
    stored = json.loads((res_dir / r21.BATCHES[m.BASE]).read_text())
    old = [r for r in stored["rows"] if r["kind"] == "fresh" and r["task"] == m.REPAIR_TASK]
    out = {"to_binary_r3_fresh_run_mean": {"stored_batch_A": _price_of(old), "warm_repair": _price_of(repair)}}
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp) / "results"
        shutil.copytree(res_dir, t)
        for b in ("A", "B", "C"):  # batches B and C carry batch A's fresh rows
            p = t / r21.BATCHES[b]
            d = json.loads(p.read_text())
            d["rows"] = [r for r in d["rows"] if not (r["kind"] == "fresh" and r["task"] == m.REPAIR_TASK)] + list(repair)
            p.write_text(json.dumps(d))
        for name, mod in (("round_22", r22), ("round_23", r23)):
            a, b = mod.score(prior, res_dir), mod.score(prior, t)
            out[name] = {"stored_reference": _gates_of(a), "warm_reference": _gates_of(b)}
    return out


def _gates_of(s: dict) -> dict:
    g = s["gates"]
    p1 = g["P1"]["stats"]
    return {"verdict": s["verdict"], "valid": g["valid"], "P1": {"median": p1["median"], "p90": p1["p90"]},
            "P6_total": {"median": g["P6"]["priced"]["total"]["median"], "p90": g["P6"]["priced"]["total"]["p90"]},
            "P6_usd": {"median": g["P6"]["priced"]["usd"]["median"], "p90": g["P6"]["priced"]["usd"]["p90"]},
            "passes": {n: bool(g[n]["passes"]) for n in ("P1", "P2", "P3", "P4", "P5", "P6", "D1", "D2", "D3") if n in g},
            "launch_comparable": {b: v["launch_comparable"] for b, v in s["m0"].items()}}


def _fresh_sigs(sigs: dict[str, list[dict]], batch: str) -> list[list[str]]:
    rows = [r["sig"] for r in sigs[batch] if r["kind"] == "fresh"]
    if batch == "A":  # the four warm repair runs replace the four cold-start runs of one task (Deviation 1)
        rows = [r["sig"] for r in sigs["A"] if r["kind"] == "fresh" and r["task"] != m.REPAIR_TASK] + [r["sig"] for r in sigs["repair"]]
    return rows


def _rho(sig_rows: list[list[str]]) -> float:
    return sum(len(x) for x in sig_rows) / sum(cs.n_tools(x) for x in sig_rows)


def batching_in_long_runs(sigs: dict[str, list[dict]]) -> dict:
    """Calls, tool uses and the share of turns that put an edit and a test run in one call: the six long sessions against the population of fresh runs."""
    out = {"sessions": {}, "fresh_confirm3": {}, "fresh_spread20": {}}
    for s in m.LABELS:
        turns = [r["sig"] for r in sigs["L"] if r["session"] == s and r["pos"] >= 2]
        out["sessions"][s] = {"turns": len(turns), "calls_per_turn": float(np.mean([len(t) for t in turns])), "tool_uses_per_turn": float(np.mean([cs.n_tools(t) for t in turns])),
                              "edit_and_test_in_one_call": float(np.mean([cs.edit_test_merged(t) for t in turns]))}
    for name, b in (("fresh_confirm3", "A"), ("fresh_spread20", "D")):
        rs = _fresh_sigs(sigs, b)
        out[name] = {"runs": len(rs), "calls_per_run": float(np.mean([len(x) for x in rs])), "tool_uses_per_run": float(np.mean([cs.n_tools(x) for x in rs])),
                     "edit_and_test_in_one_call": float(np.mean([cs.edit_test_merged(x) for x in rs])), "calls_per_tool_use": _rho(rs)}
    return out


def _sessions_with_signatures(res_dir: Path, sigs: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Per grouped session of the rounds 22 to 24 (positions 2 and later): calls, tool uses, carried turns, truth calls; the truth is the stored fresh mean."""
    seen = r21.load_batches(res_dir)
    truth = {"confirm3": r21.truth_calls(m.base_fresh(res_dir)), "spread20": r21.truth_calls(seen["D"])}
    rows22, rows23, rows24 = r22.load(res_dir), r23.load(res_dir), m.load(res_dir)
    sets = {"E1": (rows22["E1"], "confirm3"), "E2": (rows22["E2"], "confirm3"), "F": (rows22["F"], "spread20"), "G1": (rows23["G1"], "confirm3"),
            "G2": (rows23["G2"], "confirm3"), "H": (rows23["H"], "spread20"), "L": (rows24, "confirm3")}
    out: dict[str, list[dict]] = {"confirm3": [], "spread20": []}
    for b, (rows, fix) in sets.items():
        sg = {(r["session"], r["task"], r["pos"]): r["sig"] for r in sigs[b] if r["kind"] == "grouped"}
        by: dict[str, list[dict]] = {}
        for r in rows:
            if r["kind"] == "grouped" and r["pos"] >= 2:
                by.setdefault(r["session"], []).append(r)
        for sess, rs in sorted(by.items()):
            sig_rs = [sg[(r["session"], r["task"], r["pos"])] for r in rs]
            out[fix].append({"batch": b, "session": sess, "k": float(sum(len(x) for x in sig_rs)), "tools": float(sum(cs.n_tools(x) for x in sig_rs)),
                             "carried_turns": float(sum(r["carried"] > 0 for r in rs)), "truth": float(sum(truth[fix][r["task"]] for r in rs))})
    return out


def _summ(errs: np.ndarray) -> dict:
    a = np.abs(errs)
    return {"n": int(len(errs)), "median_abs": float(np.median(a)), "p90_abs": float(np.percentile(a, 90)), "worst_abs": float(a.max()), "signed_median": float(np.median(errs)),
            "over_15_percent": int((a > 0.15).sum())}


def tool_count_exploration(res_dir: Path, sigs: dict[str, list[dict]]) -> dict:
    """Development exploration on sessions already scored, not a test: K0 (calls), K6 (calls + 1.30 per carried turn) and T2 = rho x (tool uses + 1 per carried turn),
    rho the calls per tool use of the OTHER fixture's fresh runs (batching style removed, the skipped read added back in tool uses)."""
    by = _sessions_with_signatures(res_dir, sigs)
    out = {"rho": {fix: _rho(_fresh_sigs(sigs, b)) for fix, b in FRESH_RHO_FROM.items()}, "constants": {"c6": m.C6, "carried_tool_uses": 1.0}}
    for fix, ss in by.items():
        rho = out["rho"][fix]
        est = {"K0": lambda x: x["k"], "K6": lambda x: x["k"] + m.C6 * x["carried_turns"], "T2": lambda x, rho=rho: rho * (x["tools"] + x["carried_turns"])}
        out[fix] = {name: _summ(np.array([f(x) / x["truth"] - 1 for x in ss])) for name, f in est.items()}
        out[fix]["sessions"] = len(ss)
    own = {fix: _rho(_fresh_sigs(sigs, "A" if fix == "confirm3" else "D")) for fix in by}
    out["T2_with_the_fixture_own_rho"] = {fix: _summ(np.array([own[fix] * (x["tools"] + x["carried_turns"]) / x["truth"] - 1 for x in ss])) for fix, ss in by.items()}
    out["l_sessions"] = {x["session"]: {"K6": float((x["k"] + m.C6 * x["carried_turns"]) / x["truth"] - 1), "T2": float(out["rho"]["confirm3"] * (x["tools"] + x["carried_turns"]) / x["truth"] - 1)}
                         for x in by["confirm3"] if x["batch"] == "L"}
    return out


def reproducible(res_dir: Path = RES) -> dict:
    rows = m.load(res_dir)
    recs = m.session_records(rows)
    sigs = cs.load(res_dir)
    return {"structure_of_long_runs": structure_of_long_runs(rows), "false_savings": false_savings(recs), "reference_effect_on_rounds_22_and_23": reference_effect(res_dir),
            "batching_in_long_runs": batching_in_long_runs(sigs), "tool_count_exploration": tool_count_exploration(res_dir, sigs)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"label": "round 24 post hoc: descriptive only, nothing gated, chosen after the registered result; leads for a new sealed test, not results",
           "recomputable_from_the_repository": reproducible()}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    print(json.dumps(out["recomputable_from_the_repository"], indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
