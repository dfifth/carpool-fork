"""Round 24 (addendum Y): does the carried-turn call-count estimator K6 hold in long sessions (12 task-turns, positions 2 to 12)?

K6 is round 23's, unchanged (nothing is refit on this round's data):

    K6:  f_hat_t = g_t + C6 * 1[e_t > 0]      (C6 = 1.30);   session f_hat = sum over positions 2 to 12.

Rounds 13 to 23 judged sessions of six task-turns (positions 2 to 6). A real session is longer, and K6's carried-turn count (e_t, the number
of files a turn edits without reading them in that turn that an earlier turn touched) can only grow with the length. The one question here is
whether the estimate keeps its accuracy at positions 7 to 12. Six new grouped sessions (three partitions of the 24 confirm3 tasks into two
sessions of twelve, random orders from registered seeds); the stored fresh runs of batch A (four runs per task) are the truth. Zero model calls.

Session-level tails (P1, the windows, P6) are the worst of the six sessions, not the 90th percentile: with six values the linear 90th
percentile is the mean of the two worst, which would let one session be off by twice the limit. The task-level P2 keeps the 90th percentile
over 66 turns.

The interval half-width: S_LONG = 0.08. Round 23's S_SESSION = 0.10 was the leave-one-batch-out rms of log(f / f_hat) of five-turn sessions.
The random part of a session sum scales with the root of the number of turns, 0.10 * sqrt(5 / 11) = 0.067; a systematic part of 0.03 (the
size of the signed bias K6 showed on confirm3) added in quadrature gives 0.0735, rounded up to 0.08. The coverage floor is 0.80, not round
23's 0.85: with six sessions 0.85 means six of six, which an exactly calibrated 90% interval meets with probability 0.9^6 = 0.53, while five
of six (0.80) is met with probability 0.886.

    python -m bench.optimizer_lab.baseline_estimate_r24 partitions
    python -m bench.optimizer_lab.baseline_estimate_r24 extract --runmap RUNMAP.json --workspace WORKSPACE --out results/baseline-estimate-r24-runs.json
    python -m bench.optimizer_lab.baseline_estimate_r24 extract-repair --runmap RUNMAP.json --workspace WORKSPACE --out results/baseline-estimate-r24-repair-runs.json
    python -m bench.optimizer_lab.baseline_estimate_r24 score --out results/baseline-estimate-r24.json

`extract` reads local transcripts (never printed or written) and keeps counts only (round 22's extraction); `score` reads the stored rows
(`results/baseline-estimate-r24-runs.json` plus the fresh rows of round 13's batch A, and the rows of the earlier batches for the prior).

Deviation 1 (plan, addendum Y): the four batch A runs of `to_binary_r3` started on a cold cache (a call-1 write of 72.3k tokens where the other
23 tasks write 24.3k), which made the registered launch check fail for the one session that starts with that task. Its reference is replaced by
four warm one-task runs (`results/baseline-estimate-r24-repair-runs.json`); `base_fresh` is the truth, the launch reference and the A/A floor,
and `repair_check` is part of the validity.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import baseline_estimate_r23 as r23
from bench.optimizer_lab.baseline_estimate_r11 import summarize_abs

RES = r22.RES
CONFIRM3 = r22.CONFIRM3
RUNS_FILE = "baseline-estimate-r24-runs.json"

# --- frozen constants (addendum Y) ----------------------------------------------------------------------------
SEEDS = (24001, 24002, 24003)      # one partition each
BATCH = "L"
BASE = "A"                         # the batch whose fresh rows are the truth
N_POS = 12                         # task-turns per session
LABELS = ("l1a", "l1b", "l2a", "l2b", "l3a", "l3b")
EARLY = (2, 6)                     # positions of the early window (inclusive)
LATE = (7, 12)                     # positions of the late window (inclusive)
C6 = r23.C6                        # 1.30, round 23's constant, unchanged
S_LONG = 0.08
Z90 = r23.Z90
MODEL = r22.MODEL
P1_LIMITS = r23.P1_LIMITS          # (0.10, 0.20): median and worst session of the six, positions 2 to 12
PW_LIMITS = (0.12, 0.25)           # median and worst session, each window on its own
P2_BASE = r22.P2_BASE
SAVE_PRINT, SAVE_HIGH, FALSE_MAX, DETECT_MIN, MIN_CASES = r23.SAVE_PRINT, r23.SAVE_HIGH, r23.FALSE_MAX, r23.DETECT_MIN, r23.MIN_CASES
COVER_MIN = 0.80
HALF_WIDTH_MAX = r23.HALF_WIDTH_MAX
P6_LIMITS = r22.P6_LIMITS         # (median, worst session) here
D1_RANGE, D2_MIN, D3_RANGE = r23.D1_RANGE, r23.D2_MIN, r23.D3_RANGE
D1_LATE_MIN_N = 10                 # carried turns needed in the late window for its D1 to be judged
GATED = r23.GATED
CONTINUITY_MIN = 0.98              # ctx1 of a turn over the last context of the previous turn: no compaction
SPEND_CAP = 12.0
# Deviation 1 (logged after the sessions finished and before anything was scored): the four batch A runs of one task started on a cold cache, so
# that task's reference is replaced by four new warm one-task runs. Nothing else changes.
REPAIR_TASK = "to_binary_r3"
REPAIR_BATCH = "F"
REPAIR_FILE = "baseline-estimate-r24-repair-runs.json"
REPAIR_ARMS = ("rfix0", "rfix1", "rfix2", "rfix3")
N_REPAIR = len(REPAIR_ARMS)


# --- the partitions -------------------------------------------------------------------------------------------
def partitions() -> dict[str, list[str]]:
    """The 24 tasks, sorted, shuffled with random.Random(seed) and cut into two sessions of twelve (the shuffled order is the session's order)."""
    tasks = r22.confirm3_tasks()
    out = {}
    for i, seed in enumerate(SEEDS, 1):
        order = sorted(tasks)
        random.Random(seed).shuffle(order)
        out[f"l{i}a"], out[f"l{i}b"] = order[:N_POS], order[N_POS:]
    return out


# --- data ----------------------------------------------------------------------------------------------------
def base_fresh(res_dir: Path = RES) -> list[dict]:
    """The truth: the fresh rows of batch A, with the four rows of the repaired task replaced by the four warm repair runs (Deviation 1)."""
    seen = r21.load_batches(res_dir)
    repair = json.loads((res_dir / REPAIR_FILE).read_text())["batches"][REPAIR_BATCH]["rows"]
    return [r for r in seen[BASE] if r["kind"] == "fresh" and r["task"] != REPAIR_TASK] + list(repair)


def load(res_dir: Path = RES) -> list[dict]:
    """The truth (`base_fresh`) plus the new grouped rows."""
    new = json.loads((res_dir / RUNS_FILE).read_text())["batches"][BATCH]["rows"]
    return base_fresh(res_dir) + list(new)


def repair_check(rows: list[dict], batch_a: list[dict]) -> dict:
    """Validity of the repair: four rows of the repaired task, one model, call-1 context within 1% of batch A's median for that task, call-1 write
    within 2% of the median of the other tasks' call-1 write (a warm start), cache gap within the tolerance, at least two calls each."""
    rep = [r for r in rows if r["kind"] == "fresh" and r["task"] == REPAIR_TASK]
    old = [r["ctx1"] for r in batch_a if r["kind"] == "fresh" and r["task"] == REPAIR_TASK]
    tasks = sorted({r["task"] for r in rows if r["kind"] == "fresh" and r["task"] != REPAIR_TASK})
    warm = float(np.median([float(np.median([r["cw1"] for r in rows if r["kind"] == "fresh" and r["task"] == t])) for t in tasks]))
    ctx1 = [r["ctx1"] / float(np.median(old)) - 1 for r in rep] if old else []
    cw1 = [r["cw1"] / warm - 1 for r in rep]
    ok = bool(len(rep) == N_REPAIR and old and all(r["models"] == [MODEL] for r in rep) and all(abs(x) <= r22.CTX1_TOL for x in ctx1)
              and all(abs(x) <= r22.CW1_TOL for x in cw1) and all(r["gap_max"] <= r22.GAP_TOL for r in rep) and all(r["k"] >= 2 for r in rep))
    return {"n": len(rep), "ctx1_deviation_max": round(max(abs(x) for x in ctx1), 6) if ctx1 else None,
            "cw1_deviation_max": round(max(abs(x) for x in cw1), 6) if cw1 else None, "warm_cw1_median": warm,
            "unaccepted": int(sum(not r["accepted"] for r in rep)), "continues": int(sum(r["continues"] for r in rep)), "ok": ok}


def extract_repair(runmap: dict, workspace: Path) -> list[dict]:
    """The four repair runs as fresh rows (counts only; reads local transcripts): runmap["fresh"] = [{"task", "label", "transcript"}]."""
    from bench.optimizer_lab import live_pilot as lp
    from bench.optimizer_lab import session_tokens as st
    rows = []
    for r in sorted(runmap["fresh"], key=lambda x: x["label"]):
        calls = [r13.call_dict(c) for c in st.load(r["transcript"], main_only=False)]
        accepted, _ = lp.check(workspace, r["task"], r["label"], CONFIRM3)
        rows.append({"kind": "fresh", "task": r["task"], "label": r["label"], "session": None, "pos": None, "accepted": bool(accepted),
                     "continues": int(r.get("continues", 0))} | r13.task_row(calls))
    return rows


def m0(rows: list[dict], expected: dict[str, list[str]]) -> dict:
    """Validity: complete sessions in the registered order (a re-run label ends with r), one model, launch comparable (the first task against the
    median of the same task's fresh runs), cache identity, and no compaction (each turn starts from the previous turn's context)."""
    fresh = [r for r in rows if r["kind"] == "fresh"]
    gr = r22.grouped(rows)
    sessions = sorted({r["session"] for r in gr})
    base = {s[:-1] if s.endswith("r") and s[:-1] in expected else s: s for s in sessions}
    complete = bool(sorted(base) == sorted(expected)
                    and all([r["task"] for r in sorted((r for r in gr if r["session"] == base[b]), key=lambda r: r["pos"])] == expected[b]
                            and sorted(r["pos"] for r in gr if r["session"] == base[b]) == list(range(1, N_POS + 1)) for b in expected)
                    and len(gr) == N_POS * len(expected) and all(r["models"] == [MODEL] for r in gr) and all(r["k"] >= 2 for r in gr))
    c, cont, detail, ratios = False, False, None, None
    if complete:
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
    return {"complete": complete, "launch_comparable": c, "cache_identity": d, "no_compaction": cont,
            "launch_deviation_max": {k: round(max(abs(x) for x in v), 6) for k, v in detail.items()} if detail else None,
            "continuity_min": round(min(ratios), 6) if ratios else None,
            "unaccepted": int(sum(not r["accepted"] for r in gr)), "continues": int(sum(r["continues"] for r in gr)),
            "cache_miss_calls": int(sum(r["misses"] for r in gr)), "all_ok": bool(complete and c and d and cont)}


# --- the estimator --------------------------------------------------------------------------------------------
def k6(k: np.ndarray, e: np.ndarray, c: float = C6) -> np.ndarray:
    return r23.k6(k, e, c)


def make_record(session: str, tasks: list[str], pos: np.ndarray, k: np.ndarray, e: np.ndarray, truth_t: np.ndarray, priced: dict | None = None) -> dict:
    """K6 on one session's judged turns, overall and by window."""
    f_hat = k6(k, e)
    rec = {"session": session, "tasks": tasks, "pos": pos, "k": k, "e": e, "truth_t": truth_t, "f_hat": f_hat,
           "error": float(f_hat.sum() / truth_t.sum() - 1), "k0_error": float(k.sum() / truth_t.sum() - 1)}
    if priced is not None:
        rec["priced"] = priced
    for name, (lo, hi) in (("early", EARLY), ("late", LATE)):
        m = (pos >= lo) & (pos <= hi)
        rec[name] = {"error": float(f_hat[m].sum() / truth_t[m].sum() - 1), "k0_error": float(k[m].sum() / truth_t[m].sum() - 1),
                     "f_hat": float(f_hat[m].sum()), "truth": float(truth_t[m].sum())}
    return rec


def session_records(rows: list[dict]) -> list[dict]:
    """One record per session: judged task-turns (positions 2 to 12) with their positions, K6 and the truth in calls and priced."""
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


def window(recs: list[dict], lo: int, hi: int) -> list[dict]:
    """The records restricted to the turns at positions lo..hi (what `r23.task_level` reads: k, e, truth_t)."""
    out = []
    for r in recs:
        m = (r["pos"] >= lo) & (r["pos"] <= hi)
        out.append({"k": r["k"][m], "e": r["e"][m], "truth_t": r["truth_t"][m]})
    return out


# --- scoring --------------------------------------------------------------------------------------------------
def _stats(errs) -> dict:
    return summarize_abs(errs)


def _in(x, rng_) -> bool:
    return bool(x is not None and rng_[0] <= x <= rng_[1])


SUPPORTED_CLAUSES = ("p1", "pw", "p2", "p3", "p4", "p5", "p6", "d1", "d1_late", "d2", "d3")
CANDIDATE_CLAUSES = ("p1", "pw", "p3", "p5", "p6", "d1", "d1_late")


def verdict_of(valid: bool, flags: dict[str, bool]) -> str:
    """SUPPORTED: every gate holds. CANDIDATE: the primary gates hold (P1, both windows, P3, P5, P6, D1 overall and late) while P2, P4, D2 or D3 do not.
    NOT INFORMATIVE: the batch is invalid or incomplete."""
    if not valid:
        return "NOT INFORMATIVE"
    if all(flags[c] for c in SUPPORTED_CLAUSES):
        return "SUPPORTED"
    return "CANDIDATE" if all(flags[c] for c in CANDIDATE_CLAUSES) else "NOT SUPPORTED"


def judge(recs: list[dict], comp: list[dict], aa: tuple[float, float], v: dict) -> dict:
    """The gates of addendum Y on the six sessions."""
    p1_stats = _stats([r["error"] for r in recs])
    p1 = p1_stats["median"] <= P1_LIMITS[0] and p1_stats["max"] <= P1_LIMITS[1]
    win = {w: _stats([r[w]["error"] for r in recs]) for w in ("early", "late")}
    pw = all(s["median"] <= PW_LIMITS[0] and s["max"] <= PW_LIMITS[1] for s in win.values())
    tl = r23.task_level(recs)
    task_stats = _stats(tl["errors"])
    lim2 = (max(P2_BASE[0], aa[0]), max(P2_BASE[1], aa[1]))
    p2 = task_stats["median"] <= lim2[0] and task_stats["p90"] <= lim2[1]
    p3_false = bool(tl["n_low"] >= MIN_CASES and tl["false_share"] is not None and tl["false_share"] <= FALSE_MAX)
    p3_detect = bool(tl["n_high"] >= MIN_CASES and tl["detect_share"] is not None and tl["detect_share"] >= DETECT_MIN)
    p3 = p3_false and p3_detect
    cover = float(np.mean([abs(np.log(r["f_hat"].sum() / r["truth_t"].sum())) <= Z90 * S_LONG for r in recs]))
    half = float(np.exp(Z90 * S_LONG) - 1.0)
    p4 = cover >= COVER_MIN and half <= HALF_WIDTH_MAX
    comps = {e: _stats([float(c["est"][e].sum() / c["truth_t"].sum() - 1) for c in comp]) for e in ("K0", "K2", "K4", "E10", "E0h")}
    p5_beats = {e: bool(p1_stats["median"] < comps[e]["median"]) for e in GATED}
    p5 = all(p5_beats.values())
    priced = {q: _stats([r["priced"][q] for r in recs]) for q in ("total", "usd")}
    p6 = all(priced[q]["median"] <= P6_LIMITS[q][0] and priced[q]["max"] <= P6_LIMITS[q][1] for q in priced)
    tl_late = r23.task_level(window(recs, *LATE))
    d1 = _in(tl["d1_mean"], D1_RANGE)
    d1_late = bool(tl_late["n_carried"] >= D1_LATE_MIN_N and _in(tl_late["d1_mean"], D1_RANGE))
    d2 = bool(tl["d2_corr"] is not None and tl["d2_corr"] >= D2_MIN)
    d3 = _in(tl["d3_mean"], D3_RANGE)
    valid = bool(v["all_ok"])
    verdict = verdict_of(valid, {"p1": p1, "pw": pw, "p2": p2, "p3": p3, "p4": p4, "p5": p5, "p6": p6, "d1": d1, "d1_late": d1_late, "d2": d2, "d3": d3})
    return {
        "valid": valid, "verdict": verdict,
        "P1": {"stats": p1_stats, "limits": list(P1_LIMITS), "passes": bool(p1)},
        "P1w": {"early": win["early"], "late": win["late"], "limits": list(PW_LIMITS), "passes": bool(pw)},
        "P2": {"stats": task_stats, "limits": [lim2[0], lim2[1]], "aa": list(aa), "passes": bool(p2)},
        "P3": {"n_low": tl["n_low"], "false_share": tl["false_share"], "n_high": tl["n_high"], "detect_share": tl["detect_share"],
               "passes": bool(p3), "false_passes": bool(p3_false), "detect_passes": bool(p3_detect)},
        "P4": {"coverage": cover, "n_sessions": len(recs), "half_width": half, "passes": bool(p4)},
        "P5": {"comparators": comps, "beats": p5_beats, "passes": bool(p5), "gated": list(GATED),
               "E0h_reported": {"median": comps["E0h"]["median"], "k6_below": bool(p1_stats["median"] < comps["E0h"]["median"])}},
        "P6": {"priced": priced, "limits": {q: list(x) for q, x in P6_LIMITS.items()}, "passes": bool(p6)},
        "D1": {"mean": tl["d1_mean"], "n": tl["n_carried"], "range": list(D1_RANGE), "passes": d1,
               "late_mean": tl_late["d1_mean"], "late_n": tl_late["n_carried"], "late_passes": d1_late},
        "D2": {"corr": tl["d2_corr"], "min": D2_MIN, "passes": d2},
        "D3": {"mean": tl["d3_mean"], "n": tl["n_other"], "range": list(D3_RANGE), "passes": d3},
    }


def descriptive(recs: list[dict], rows: list[dict]) -> dict:
    """Not gated: per-session table, signed errors by window, the carried-turn share and the mean avoided calls by position, by turn kind."""
    out = {"sessions": {}, "signed_median": {}, "carried_by_position": {}, "avoided_by_position": {}, "avoided_by_kind": {}}
    for r in recs:
        out["sessions"][r["session"]] = {"calls_grouped": float(r["k"].sum()), "carried_turns": float((r["e"] > 0).sum()),
                                         "f_hat": float(r["f_hat"].sum()), "truth": float(r["truth_t"].sum()), "k6_error": r["error"],
                                         "k0_error": r["k0_error"], "k6_error_early": r["early"]["error"], "k6_error_late": r["late"]["error"],
                                         "k0_error_early": r["early"]["k0_error"], "k0_error_late": r["late"]["k0_error"]}
    out["signed_median"] = {"K6": float(np.median([r["error"] for r in recs])), "K0": float(np.median([r["k0_error"] for r in recs])),
                            "K6_early": float(np.median([r["early"]["error"] for r in recs])), "K6_late": float(np.median([r["late"]["error"] for r in recs])),
                            "K0_early": float(np.median([r["early"]["k0_error"] for r in recs])), "K0_late": float(np.median([r["late"]["k0_error"] for r in recs]))}
    gr = [r for r in rows if r["kind"] == "grouped"]
    tc = r21.truth_calls(rows)
    for p in range(1, N_POS + 1):
        at = [r for r in gr if r["pos"] == p]
        out["carried_by_position"][str(p)] = float(np.mean([r["carried"] > 0 for r in at]))
        if p >= 2:
            out["avoided_by_position"][str(p)] = float(np.mean([tc[r["task"]] - r["k"] for r in at]))
    for name, (lo, hi) in (("early", EARLY), ("late", LATE)):
        kinds = {"carried": [], "read_and_edit": [], "no_file_operation_or_read_only": []}
        for r in gr:
            if not lo <= r["pos"] <= hi:
                continue
            avoided = float(tc[r["task"]] - r["k"])
            if r["carried"] > 0:
                kinds["carried"].append(avoided)
            elif r["edit_files"] > 0:
                kinds["read_and_edit"].append(avoided)
            else:
                kinds["no_file_operation_or_read_only"].append(avoided)
        out["avoided_by_kind"][name] = {k: {"n": len(x), "mean": float(np.mean(x)) if x else None} for k, x in kinds.items()}
    return out


def score(prior_art: dict, res_dir: Path = RES) -> dict:
    rows = load(res_dir)
    expected = partitions()
    seen = r21.load_batches(res_dir)
    draws = r21.outside_draws(prior_art) | r21.fixture_draws(seen)
    rng = np.random.default_rng(r23.SEED + 1)
    v = m0(rows, expected)
    rep = repair_check(rows, seen[BASE])
    v = v | {"repair": rep, "all_ok": bool(v["all_ok"] and rep["ok"])}
    head = {"label": "round 24 (addendum Y): the carried-turn call-count estimator K6 scored once on six long grouped sessions (12 task-turns); the stored fresh runs are the truth "
                     "(batch A, with the four runs of one task replaced by four warm repair runs: Deviation 1)",
            "partitions": expected, "m0": v}
    if not v["complete"]:
        return head | {"verdict": "NOT INFORMATIVE", "gates": {"valid": False}, "note": "the batch is incomplete: no estimator was scored"}
    recs = session_records(rows)
    comp = r21.session_cases(rows, r21.prior_of(draws, "confirm3"), rng, priced=False)
    aa = tuple(float(x) for x in r21.aa_floor(base_fresh(res_dir)))
    j = judge(recs, comp, aa, v)
    return head | {
        "constants": {"seeds": list(SEEDS), "c6": C6, "s_long": S_LONG, "z90": Z90, "p1_limits": list(P1_LIMITS), "pw_limits": list(PW_LIMITS),
                      "early": list(EARLY), "late": list(LATE), "p2_base": list(P2_BASE), "save_print": SAVE_PRINT, "save_high": SAVE_HIGH,
                      "false_max": FALSE_MAX, "detect_min": DETECT_MIN, "min_cases": MIN_CASES, "cover_min": COVER_MIN,
                      "half_width_max": HALF_WIDTH_MAX, "p6_limits": {q: list(x) for q, x in P6_LIMITS.items()},
                      "d1_range": list(D1_RANGE), "d1_late_min_n": D1_LATE_MIN_N, "d2_min": D2_MIN, "d3_range": list(D3_RANGE),
                      "gated_comparators": list(GATED), "continuity_min": CONTINUITY_MIN, "spend_cap_usd": SPEND_CAP},
        "gates": j, "descriptive": descriptive(recs, rows), "verdict": j["verdict"],
    }


# --- command line ---------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("partitions")
    e = sub.add_parser("extract")
    e.add_argument("--runmap", required=True)
    e.add_argument("--workspace", required=True)
    e.add_argument("--out", required=True)
    x = sub.add_parser("extract-repair")
    x.add_argument("--runmap", required=True)
    x.add_argument("--workspace", required=True)
    x.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "partitions":
        print(json.dumps(partitions(), indent=1))
    elif a.cmd == "extract":
        rows = r22.extract(json.loads(Path(a.runmap).read_text()), Path(a.workspace), CONFIRM3, BATCH)
        out = Path(a.out)
        payload = {"label": "round 24 (addendum Y): grouped task-turns of the six long sessions, aggregates per run with the carried-edit count; no text",
                   "model": MODEL, "batches": {BATCH: {"fixture": "confirm3", "rows": rows}}}
        out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
        print(BATCH, len(rows), "rows")
    elif a.cmd == "extract-repair":
        rows = extract_repair(json.loads(Path(a.runmap).read_text()), Path(a.workspace))
        payload = {"label": "round 24 (addendum Y), Deviation 1: four warm one-task runs that replace the cold-start reference of one task; aggregates per run, no text",
                   "model": MODEL, "batches": {REPAIR_BATCH: {"fixture": "confirm3", "rows": rows}}}
        Path(a.out).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
        print(REPAIR_BATCH, len(rows), "rows")
    else:
        result = score(json.loads((RES / "prior-art-call-count.json").read_text()))
        Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True, default=float) + "\n")
        print(json.dumps({"verdict": result["verdict"], "valid": result["gates"]["valid"]}))


if __name__ == "__main__":
    main()
