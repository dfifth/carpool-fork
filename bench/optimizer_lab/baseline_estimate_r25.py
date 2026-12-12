"""Round 25 (addendum Z): does the frozen carried-turn call-count estimator K6 hold on whole real packages it has never seen?

K6 is round 23's, unchanged (nothing is refit on this round's data):

    K6:  f_hat_t = g_t + C6 * 1[e_t > 0]      (C6 = 1.30);   session f_hat = sum over positions 2 to 6.

Fixture `pkgs25` (18 bug-fix tasks in the whole packages joblib, jsonschema and mpmath, each with its own upstream test file; `live_r25`). Truth: two
fresh one-task runs per task (stage 1 = repetition f1, stage 2 = f2); the truth of a task is the mean of its two runs. Six grouped sessions of six
task-turns (two orders of each package's six tasks); judged turns are positions 2 to 6 (30 turns). Zero model calls in the scoring.

The comparators K0, K2, K4, E10 and E0h are those of rounds 21 to 24, drawn from the other sessions of this batch (200 draws per session, seed 25025). The
other order of the same package holds the same tasks, so a comparator's calibration can contain the judged tasks: this favours the comparators (they
see the same tasks' call counts), which makes P5 harder for K6, not easier.

    python -m bench.optimizer_lab.baseline_estimate_r25 partitions
    python -m bench.optimizer_lab.baseline_estimate_r25 extract-fresh --runmap RUNMAP.json --workspace WORKSPACE --batch F1 --out results/baseline-estimate-r25-runs.json
    python -m bench.optimizer_lab.baseline_estimate_r25 extract --runmap RUNMAP.json --workspace WORKSPACE --out results/baseline-estimate-r25-runs.json
    python -m bench.optimizer_lab.baseline_estimate_r25 stage1 --runs results/baseline-estimate-r25-runs.json
    python -m bench.optimizer_lab.baseline_estimate_r25 score --out results/baseline-estimate-r25.json

`extract-fresh` and `extract` read local transcripts (never printed or written) and keep counts only (round 22's extraction, with the acceptance check of
`live_r25`); both add their batch to the runs file (F1, F2 fresh; S sessions). `stage1` applies the registered stop rule (at least 16 of 18 accepted, at
most USD 13 at list-price equivalent). `score` reads the stored rows.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import baseline_estimate_r23 as r23
from bench.optimizer_lab import baseline_estimate_r24 as r24
from bench.optimizer_lab import live_r25 as l25
from bench.optimizer_lab.baseline_estimate_r11 import summarize_abs

RES = r22.RES
RUNS_FILE = "baseline-estimate-r25-runs.json"
FRESH_BATCHES = ("F1", "F2")
SESSION_BATCH = "S"
FRESH_LABEL = {"F1": "f1", "F2": "f2"}
FIXTURE_NAME = "pkgs25"
N_POS = 6
N_TASKS = 18
LABELS = l25.SESSION_LABELS
SEED = 25025
C6 = r23.C6                          # 1.30, round 23's constant, unchanged
S_SESSION = 0.10                     # round 23's interval constant, unchanged
Z90 = r23.Z90
MODEL = r22.MODEL
P1_LIMITS = (0.10, 0.25)             # median and worst session of the six, positions 2 to 6
P2_BASE = r22.P2_BASE
COVER_MIN = 5 / 6                    # five of six sessions
HALF_WIDTH_MAX = r23.HALF_WIDTH_MAX
P6_LIMITS = r22.P6_LIMITS            # (median, worst session) here
GATED = r23.GATED
D1_RANGE, D2_MIN, D3_RANGE = (1.0, 1.6), 0.4, (-0.6, 0.6)   # reported, not gated
MAX_UNACCEPTED = 2                   # judged turns that may be unaccepted
STAGE1_MIN_ACCEPTED = 16
STAGE1_MAX_USD = 13.0
SPEND_CAP = 34.0
CONTINUITY_MIN = r24.CONTINUITY_MIN


def partitions() -> dict[str, list[str]]:
    return l25.partitions()


# --- extraction (local transcripts, counts only) ---------------------------------------------------------------
def extract_fresh(runmap: dict, workspace: Path, batch: str) -> list[dict]:
    """Fresh one-task runs as rows: runmap["fresh"] = [{"task", "label", "transcript", "continues"?}]."""
    from bench.optimizer_lab import session_tokens as st
    rows = []
    for r in sorted(runmap["fresh"], key=lambda x: (x["task"], x["label"])):
        calls = [r13.call_dict(c) for c in st.load(r["transcript"], main_only=False)]
        accepted, _ = l25.check(workspace, r["task"], r["label"])
        rows.append({"kind": "fresh", "batch": batch, "task": r["task"], "label": r["label"], "session": None, "pos": None,
                     "accepted": bool(accepted), "continues": int(r.get("continues", 0))} | r13.task_row(calls))
    return rows


def extract(runmap: dict, workspace: Path, batch: str = SESSION_BATCH) -> list[dict]:
    """Grouped task-turns with the carried-edit count (round 22's extraction; the acceptance check is `live_r25.check`)."""
    rows = []
    for label, s in sorted(runmap["sessions"].items()):
        order, parts = r22.session_parts(s, label)
        for t in order:
            if not parts[t]:
                raise ValueError(f"no calls for task {t} in session {label}")
        ops = [r22.turn_ops(parts[t]) for t in order]
        carried = r22.carried_by_turn(ops)
        prev = None
        for pos, t in enumerate(order, 1):
            accepted, _ = l25.check(workspace, t, label)
            rows.append({"kind": "grouped", "batch": batch, "task": t, "label": f"session-{label}", "session": label, "pos": pos,
                         "accepted": bool(accepted), "continues": int((s.get("continues") or {}).get(t, 0))}
                        | r13.task_row([r13.call_dict(c) for c in parts[t]], prev) | r22.flow_fields(ops[pos - 1], carried[pos - 1]))
            prev = rows[-1]["ctx_last"]
    return rows


# --- data ----------------------------------------------------------------------------------------------------
def stored_batches(res_dir: Path = RES) -> dict[str, list[dict]]:
    return {b: v["rows"] for b, v in json.loads((res_dir / RUNS_FILE).read_text())["batches"].items()}


def truth_rows(res_dir: Path = RES) -> list[dict]:
    st = stored_batches(res_dir)
    return [r for b in FRESH_BATCHES for r in st.get(b, [])]


def load(res_dir: Path = RES) -> list[dict]:
    """The truth (both fresh repetitions) plus the grouped rows of the six sessions."""
    return truth_rows(res_dir) + list(stored_batches(res_dir).get(SESSION_BATCH, []))


def stage1_check(rows: list[dict]) -> dict:
    """The registered stop rule after repetition f1: at least 16 of 18 runs accepted and at most USD 13 at list-price equivalent."""
    fresh = [r for r in rows if r["kind"] == "fresh"]
    accepted = int(sum(bool(r["accepted"]) for r in fresh))
    usd = float(sum(r13.usd_of(r["inp"] + r["cw"], r["cr"], r["out"]) for r in fresh))
    ok = bool(len(fresh) == N_TASKS and len({r["task"] for r in fresh}) == N_TASKS and accepted >= STAGE1_MIN_ACCEPTED and usd <= STAGE1_MAX_USD)
    return {"runs": len(fresh), "accepted": accepted, "usd": usd, "min_accepted": STAGE1_MIN_ACCEPTED, "max_usd": STAGE1_MAX_USD, "continue": ok}


# --- M0 --------------------------------------------------------------------------------------------------------
def m0(rows: list[dict], expected: dict[str, list[str]]) -> dict:
    """Validity: both fresh repetitions complete and on the registered model; sessions complete in the registered order (a re-run label ends with r), one
    model, launch comparable (the first task against the median of the same task's fresh runs), cache identity, no compaction, and at most two judged
    turns unaccepted."""
    fresh = [r for r in rows if r["kind"] == "fresh"]
    per_task = collections.Counter(r["task"] for r in fresh)
    fresh_ok = bool(len(per_task) == N_TASKS and all(n == 2 for n in per_task.values()) and all(r["models"] == [MODEL] for r in fresh)
                    and all(r["k"] >= 2 for r in fresh))
    gr = r22.grouped(rows)
    sessions = sorted({r["session"] for r in gr})
    base = {s[:-1] if s.endswith("r") and s[:-1] in expected else s: s for s in sessions}
    complete = bool(sorted(base) == sorted(expected)
                    and all([r["task"] for r in sorted((r for r in gr if r["session"] == base[b]), key=lambda r: r["pos"])] == expected[b]
                            and sorted(r["pos"] for r in gr if r["session"] == base[b]) == list(range(1, N_POS + 1)) for b in expected)
                    and len(gr) == N_POS * len(expected) and all(r["models"] == [MODEL] for r in gr) and all(r["k"] >= 2 for r in gr))
    c, cont, detail, ratios = False, False, None, None
    if complete and fresh_ok:
        detail = {"ctx1": [], "cw1": [], "ctx2": []}
        for r in (r for r in gr if r["pos"] == 1):
            same = [x for x in fresh if x["task"] == r["task"]]
            for k in detail:
                detail[k].append(r[k] / float(np.median([x[k] for x in same])) - 1)
        c = bool(all(abs(x) <= r22.CTX1_TOL for x in detail["ctx1"]) and all(abs(x) <= r22.CW1_TOL for x in detail["cw1"])
                 and all(abs(x) <= r22.CTX2_TOL for x in detail["ctx2"]))
        ratios = [b["ctx1"] / a["ctx_last"] for rs in r13.session_rows(rows).values() for a, b in zip(rs, rs[1:])]
        cont = bool(min(ratios) >= CONTINUITY_MIN)
    d = bool(gr and all(r["gap_max"] <= r22.GAP_TOL for r in gr))
    unaccepted_judged = int(sum(not r["accepted"] for r in gr if r["pos"] >= 2))
    return {"complete": complete, "fresh_complete": fresh_ok, "launch_comparable": c, "cache_identity": d, "no_compaction": cont,
            "launch_deviation_max": {k: round(max(abs(x) for x in v), 6) for k, v in detail.items()} if detail else None,
            "continuity_min": round(min(ratios), 6) if ratios else None,
            "unaccepted_judged": unaccepted_judged, "unaccepted_fresh": int(sum(not r["accepted"] for r in fresh)),
            "continues": int(sum(r["continues"] for r in gr)), "cache_miss_calls": int(sum(r["misses"] for r in gr)),
            "all_ok": bool(c and d and cont and unaccepted_judged <= MAX_UNACCEPTED)}      # c is only true for a complete batch with complete fresh runs


# --- the estimator and the records --------------------------------------------------------------------------------
def k6(k: np.ndarray, e: np.ndarray, c: float = C6) -> np.ndarray:
    return r23.k6(k, e, c)


def make_record(session: str, tasks: list[str], pos: np.ndarray, k: np.ndarray, e: np.ndarray, truth_t: np.ndarray, priced: dict | None = None) -> dict:
    f_hat = k6(k, e)
    rec = {"session": session, "tasks": tasks, "pos": pos, "k": k, "e": e, "truth_t": truth_t, "f_hat": f_hat,
           "error": float(f_hat.sum() / truth_t.sum() - 1), "k0_error": float(k.sum() / truth_t.sum() - 1)}
    if priced is not None:
        rec["priced"] = priced
    return rec


def session_records(rows: list[dict]) -> list[dict]:
    """One record per session: judged task-turns (positions 2 to 6) with K6 and the truth (the mean of the task's two fresh runs) in calls and priced."""
    tc = r21.truth_calls(rows)
    sess = r13.session_rows(rows)
    out = []
    for s in sorted(sess):
        judged = [r for r in sess[s] if r["pos"] >= 2]
        pos = np.array([r["pos"] for r in judged])
        k = np.array([float(r["k"]) for r in judged])
        e = np.array([float(r["carried"]) for r in judged])
        truth_t = np.array([tc[r["task"]] for r in judged])
        priced = r22._priced_k5(judged, k6(k, e), r13.launch_of(sess[s][0]), rows)
        out.append(make_record(s, [r["task"] for r in judged], pos, k, e, truth_t, priced))
    return out


# --- scoring ---------------------------------------------------------------------------------------------------
def _stats(errs) -> dict:
    return summarize_abs(errs)


def _in(x, rng_) -> bool:
    return bool(x is not None and rng_[0] <= x <= rng_[1])


SUPPORTED_CLAUSES = ("p1", "p2", "p3", "p4", "p5", "p6")
CANDIDATE_CLAUSES = ("p1", "p3", "p5", "p6")


def verdict_of(valid: bool, flags: dict[str, bool]) -> str:
    """SUPPORTED: P1 to P6 all hold. CANDIDATE: P1, P3, P5 and P6 hold while P2 or P4 does not. NOT INFORMATIVE: the batch is invalid or incomplete."""
    if not valid:
        return "NOT INFORMATIVE"
    if all(flags[c] for c in SUPPORTED_CLAUSES):
        return "SUPPORTED"
    return "CANDIDATE" if all(flags[c] for c in CANDIDATE_CLAUSES) else "NOT SUPPORTED"


def judge(recs: list[dict], comp: list[dict], aa: tuple[float, float], v: dict) -> dict:
    """The gates of addendum Z on the six sessions; D1 to D3 are reported."""
    p1_stats = _stats([r["error"] for r in recs])
    p1 = p1_stats["median"] <= P1_LIMITS[0] and p1_stats["max"] <= P1_LIMITS[1]
    tl = r23.task_level(recs)
    task_stats = _stats(tl["errors"])
    lim2 = (max(P2_BASE[0], aa[0]), max(P2_BASE[1], aa[1]))
    p2 = task_stats["median"] <= lim2[0] and task_stats["p90"] <= lim2[1]
    p3_false = bool(tl["n_low"] >= r23.MIN_CASES and tl["false_share"] is not None and tl["false_share"] <= r23.FALSE_MAX)
    p3_detect = bool(tl["n_high"] >= r23.MIN_CASES and tl["detect_share"] is not None and tl["detect_share"] >= r23.DETECT_MIN)
    p3 = p3_false and p3_detect
    cover = float(np.mean([abs(np.log(r["f_hat"].sum() / r["truth_t"].sum())) <= Z90 * S_SESSION for r in recs]))
    half = float(np.exp(Z90 * S_SESSION) - 1.0)
    p4 = cover >= COVER_MIN - 1e-9 and half <= HALF_WIDTH_MAX
    comps = {e: _stats([float(c["est"][e].sum() / c["truth_t"].sum() - 1) for c in comp]) for e in ("K0", "K2", "K4", "E10", "E0h")}
    p5_beats = {e: bool(p1_stats["median"] < comps[e]["median"]) for e in GATED}
    p5 = all(p5_beats.values())
    priced = {q: _stats([r["priced"][q] for r in recs]) for q in ("total", "usd")}
    p6 = all(priced[q]["median"] <= P6_LIMITS[q][0] and priced[q]["max"] <= P6_LIMITS[q][1] for q in priced)
    valid = bool(v["all_ok"])
    verdict = verdict_of(valid, {"p1": p1, "p2": p2, "p3": p3, "p4": p4, "p5": p5, "p6": p6})
    return {
        "valid": valid, "verdict": verdict,
        "P1": {"stats": p1_stats, "limits": list(P1_LIMITS), "passes": bool(p1)},
        "P2": {"stats": task_stats, "limits": [lim2[0], lim2[1]], "aa": list(aa), "passes": bool(p2)},
        "P3": {"n_low": tl["n_low"], "false_share": tl["false_share"], "n_high": tl["n_high"], "detect_share": tl["detect_share"],
               "passes": bool(p3), "false_passes": bool(p3_false), "detect_passes": bool(p3_detect)},
        "P4": {"coverage": cover, "n_sessions": len(recs), "half_width": half, "passes": bool(p4)},
        "P5": {"comparators": comps, "beats": p5_beats, "passes": bool(p5), "gated": list(GATED),
               "E0h_reported": {"median": comps["E0h"]["median"], "k6_below": bool(p1_stats["median"] < comps["E0h"]["median"])}},
        "P6": {"priced": priced, "limits": {q: list(x) for q, x in P6_LIMITS.items()}, "passes": bool(p6)},
        "reported": {"D1": {"mean": tl["d1_mean"], "n": tl["n_carried"], "range": list(D1_RANGE), "in_range": _in(tl["d1_mean"], D1_RANGE)},
                     "D2": {"corr": tl["d2_corr"], "min": D2_MIN},
                     "D3": {"mean": tl["d3_mean"], "n": tl["n_other"], "range": list(D3_RANGE), "in_range": _in(tl["d3_mean"], D3_RANGE)}},
    }


def package_of(task: str) -> str:
    return task.split("_")[0]


def descriptive(recs: list[dict], rows: list[dict]) -> dict:
    """Not gated: the per-session table, the errors by package, the fresh runs' calls, and the mean avoided calls by position and by turn kind."""
    out = {"sessions": {}, "by_package": {}, "fresh": {}, "carried_by_position": {}, "avoided_by_position": {}, "avoided_by_kind": {}}
    for r in recs:
        out["sessions"][r["session"]] = {"calls_grouped": float(r["k"].sum()), "carried_turns": float((r["e"] > 0).sum()), "f_hat": float(r["f_hat"].sum()),
                                         "truth": float(r["truth_t"].sum()), "k6_error": r["error"], "k0_error": r["k0_error"]}
    for pkg in sorted({package_of(r["tasks"][0]) for r in recs}):
        sel = [r for r in recs if package_of(r["tasks"][0]) == pkg]
        out["by_package"][pkg] = {"sessions": len(sel), "k6_abs_error_median": float(np.median([abs(r["error"]) for r in sel])),
                                  "k0_abs_error_median": float(np.median([abs(r["k0_error"]) for r in sel])),
                                  "k6_signed_error_median": float(np.median([r["error"] for r in sel]))}
    out["signed_median"] = {"K6": float(np.median([r["error"] for r in recs])), "K0": float(np.median([r["k0_error"] for r in recs]))}
    fresh = [r for r in rows if r["kind"] == "fresh"]
    tc = r21.truth_calls(rows)
    ks = np.array([float(r["k"]) for r in fresh])
    out["fresh"] = {"runs": len(fresh), "calls_mean": float(ks.mean()), "calls_min": float(ks.min()), "calls_max": float(ks.max()),
                    "task_mean_cv": float(np.std(list(tc.values()), ddof=1) / np.mean(list(tc.values()))),
                    "calls_mean_by_package": {p: float(np.mean([r["k"] for r in fresh if package_of(r["task"]) == p])) for p in sorted({package_of(r["task"]) for r in fresh})}}
    gr = r22.grouped(rows)
    for p in range(1, N_POS + 1):
        at = [r for r in gr if r["pos"] == p]
        out["carried_by_position"][str(p)] = float(np.mean([r["carried"] > 0 for r in at]))
        if p >= 2:
            out["avoided_by_position"][str(p)] = float(np.mean([tc[r["task"]] - r["k"] for r in at]))
    kinds = {"carried": [], "read_and_edit": [], "no_file_operation_or_read_only": []}
    for r in gr:
        if r["pos"] < 2:
            continue
        avoided = float(tc[r["task"]] - r["k"])
        if r["carried"] > 0:
            kinds["carried"].append(avoided)
        elif r["edit_files"] > 0:
            kinds["read_and_edit"].append(avoided)
        else:
            kinds["no_file_operation_or_read_only"].append(avoided)
    out["avoided_by_kind"] = {k: {"n": len(x), "mean": float(np.mean(x)) if x else None} for k, x in kinds.items()}
    return out


def score(prior_art: dict, res_dir: Path = RES) -> dict:
    rows = load(res_dir)
    expected = partitions()
    seen = r21.load_batches(res_dir)
    draws = r21.outside_draws(prior_art) | r21.fixture_draws(seen)
    rng = np.random.default_rng(SEED)
    v = m0(rows, expected)
    head = {"label": "round 25 (addendum Z): the carried-turn call-count estimator K6 scored once on six grouped sessions of six task-turns in three whole real packages "
                     "it has never seen; two fresh runs per task are the truth", "partitions": expected, "m0": v}
    if not (v["complete"] and v["fresh_complete"]):
        return head | {"verdict": "NOT INFORMATIVE", "gates": {"valid": False}, "note": "the batch is incomplete: no estimator was scored"}
    recs = session_records(rows)
    comp = r21.session_cases(rows, r21.prior_of(draws, FIXTURE_NAME), rng, priced=False)
    aa = tuple(float(x) for x in r21.aa_floor(truth_rows(res_dir)))
    j = judge(recs, comp, aa, v)
    return head | {
        "constants": {"c6": C6, "s_session": S_SESSION, "z90": Z90, "p1_limits": list(P1_LIMITS), "p2_base": list(P2_BASE), "save_print": r23.SAVE_PRINT,
                      "save_high": r23.SAVE_HIGH, "false_max": r23.FALSE_MAX, "detect_min": r23.DETECT_MIN, "min_cases": r23.MIN_CASES,
                      "cover_min": COVER_MIN, "half_width_max": HALF_WIDTH_MAX, "p6_limits": {q: list(x) for q, x in P6_LIMITS.items()},
                      "gated_comparators": list(GATED), "max_unaccepted": MAX_UNACCEPTED, "stage1_min_accepted": STAGE1_MIN_ACCEPTED,
                      "stage1_max_usd": STAGE1_MAX_USD, "continuity_min": CONTINUITY_MIN, "spend_cap_usd": SPEND_CAP, "seed": SEED},
        "gates": j, "descriptive": descriptive(recs, rows), "verdict": j["verdict"],
    }


# --- command line ---------------------------------------------------------------------------------------------
def _write_batch(out: Path, batch: str, fixture: str, rows: list[dict]) -> None:
    payload = json.loads(out.read_text()) if out.exists() else {
        "label": "round 25 (addendum Z): aggregates per run on fixture pkgs25 (fresh repetitions F1 and F2, grouped sessions S); counts only, no text",
        "model": MODEL, "batches": {}}
    payload["batches"][batch] = {"fixture": fixture, "rows": rows}
    out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("partitions")
    f = sub.add_parser("extract-fresh")
    f.add_argument("--runmap", required=True)
    f.add_argument("--workspace", required=True)
    f.add_argument("--batch", required=True, choices=FRESH_BATCHES)
    f.add_argument("--out", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--runmap", required=True)
    e.add_argument("--workspace", required=True)
    e.add_argument("--out", required=True)
    g = sub.add_parser("stage1")
    g.add_argument("--runs", required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "partitions":
        print(json.dumps(partitions(), indent=1))
    elif a.cmd == "extract-fresh":
        rows = extract_fresh(json.loads(Path(a.runmap).read_text()), Path(a.workspace), a.batch)
        _write_batch(Path(a.out), a.batch, FIXTURE_NAME, rows)
        print(a.batch, len(rows), "rows")
    elif a.cmd == "extract":
        rows = extract(json.loads(Path(a.runmap).read_text()), Path(a.workspace))
        _write_batch(Path(a.out), SESSION_BATCH, FIXTURE_NAME, rows)
        print(SESSION_BATCH, len(rows), "rows")
    elif a.cmd == "stage1":
        print(json.dumps(stage1_check(stored_batches_from(Path(a.runs))["F1"]), indent=1))
    else:
        result = score(json.loads((RES / "prior-art-call-count.json").read_text()))
        Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True, default=float) + "\n")
        print(json.dumps({"verdict": result["verdict"], "valid": result["gates"]["valid"]}))


def stored_batches_from(path: Path) -> dict[str, list[dict]]:
    return {b: v["rows"] for b, v in json.loads(path.read_text())["batches"].items()}


if __name__ == "__main__":
    main()
