"""Round 22 (addendum W): the carried-edit call-count estimator K5, tested on new grouped sessions.

A one-task run reads a file before it edits it. A grouped session's later task-turn that edits a file without reading it in that turn,
and whose basename was read or modified earlier in the session, took the content from its context: one orientation call fewer than a
standalone run would make. With e_t the number of such "carried" files in task-turn t and g_t the calls the turn made,

    K5:  f_hat_t = g_t + C_CARRY * e_t      (C_CARRY = 1, derived, not fitted);   session f_hat = sum over positions 2 to 6.

Zero model calls: it reads two integers per turn from the session's own tool log. The 90% interval of a session is
f_hat * exp(+-Z90 * S_SESSION), S_SESSION the residual of the seen sessions of batches A to D.

Judged on three new batches (the stored fresh runs are the truth): E1 and E2 (confirm3, two new partitions of four sessions) and F
(spread20, two modules per session). Comparators K0 (placebo), K2, K4, E0h, E10 are round 21's, drawn from the other sessions of the batch.

    python -m bench.optimizer_lab.baseline_estimate_r22 partitions
    python -m bench.optimizer_lab.baseline_estimate_r22 extract --batch E1 --runmap RUNMAP.json --workspace WORKSPACE --out results/baseline-estimate-r22-runs.json
    python -m bench.optimizer_lab.baseline_estimate_r22 flow --runmap A=RUNMAP_A.json [--runmap B=...] --out results/baseline-estimate-r22-flow.json
    python -m bench.optimizer_lab.baseline_estimate_r22 score --out results/baseline-estimate-r22.json

`extract` and `flow` read local transcripts (never printed or written) and keep counts only; `score` reads the stored rows
(`results/baseline-estimate-r22-runs.json` plus the fresh rows of rounds 13 and 20, and the rows of rounds 13, 15, 16, 20 for the prior).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r14 as r14
from bench.optimizer_lab import baseline_estimate_r15 as r15
from bench.optimizer_lab import baseline_estimate_r16 as r16
from bench.optimizer_lab import baseline_estimate_r19 as r19
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab.baseline_estimate_r11 import summarize_abs

RES = Path(__file__).parent / "results"
CONFIRM3 = Path(__file__).parent / "fixtures" / "confirm3"
SPREAD20 = Path(__file__).parent / "fixtures" / "spread20"
RUNS_FILE = "baseline-estimate-r22-runs.json"
FLOW_FILE = "baseline-estimate-r22-flow.json"

# --- frozen constants (addendum W) ----------------------------------------------------------------------------
SEED = 22022
C_CARRY = 1.0                      # one avoided orientation call per carried file (derived)
S_SESSION = 0.105                  # rms of log(f / f_hat) over the 16 seen sessions of batches A to D
Z90 = 1.645
MODEL = r13.MODEL
EDIT_TOOLS = ("Edit", "MultiEdit")
P1_LIMITS = (0.10, 0.20)           # session calls, pooled (median, 90th percentile of |error|)
P1G_LIMITS = (0.15, 0.30)          # the same guard on E and on F separately
P2_BASE = r21.P2_BASE
SAVE_PRINT = 0.15
SAVE_HIGH = 0.25
FALSE_MAX = 0.10
DETECT_MIN = 0.60
MIN_CASES = 10
COVER_MIN = 0.85
HALF_WIDTH_MAX = 0.25
P6_LIMITS = {"total": (0.15, 0.25), "usd": (0.12, 0.25)}
D1_RANGE = (0.7, 1.4)
D2_MIN = 0.4
BATCHES = ("E1", "E2", "F")
BASE = {"E1": "A", "E2": "A", "F": "D"}              # the batch whose fresh rows are the truth
FIXTURE_OF = {"E1": "confirm3", "E2": "confirm3", "F": "spread20"}
LABELS = {"E1": ("e1a", "e1b", "e1c", "e1d"), "E2": ("e2a", "e2b", "e2c", "e2d"), "F": ("f1", "f2", "f3", "f4")}
SEED_E = {"E1": 20267001, "E2": 20268001}
SEED_F = 20269001
MAX_OVERLAP = 3
F_SESSIONS = {"f1": ["ipaddress_a", "ipaddress_b", "ipaddress_c", "ipaddress_d", "statistics_a", "statistics_b"],
              "f2": ["calendar_a", "calendar_b", "calendar_c", "calendar_d", "statistics_c", "statistics_d"],
              "f3": ["difflib_a", "difflib_b", "difflib_c", "difflib_d", "fractions_a", "fractions_b"],
              "f4": ["ntpath_a", "ntpath_b", "ntpath_c", "ntpath_d", "fractions_c", "fractions_d"]}
CTX1_TOL, CW1_TOL, CTX2_TOL = r19.CTX1_TOL, r19.CW1_TOL, r19.CTX2_TOL
GAP_TOL = r13.GAP_TOL
SPEND_CAP = 20.0
SENSITIVITY_C = (0.5, 1.0, 1.17)   # descriptive only


# --- the extraction: carried edits ---------------------------------------------------------------------------
def turn_ops(calls: list[dict]) -> list[tuple[str, str]]:
    """The file tool calls of one task-turn in order, as (tool name, file basename). `calls` are `session_tokens.load` calls."""
    out = []
    for c in calls:
        for b in c["blocks"]:
            if isinstance(b, dict) and b.get("type") == "tool_use":
                inp = b.get("input") or {}
                path = inp.get("file_path") or inp.get("path") or ""
                if path and b.get("name") in ("Read", "Write") + EDIT_TOOLS:
                    out.append((str(b["name"]), os.path.basename(str(path))))
    return out


def carried_by_turn(turns: list[list[tuple[str, str]]]) -> list[int]:
    """e_t per turn: the files Edit-ed (or MultiEdit-ed) in the turn with no Read of that basename in the turn, whose basename was read,
    edited or written in an earlier turn of the session. The first turn is 0 by definition."""
    seen: set[str] = set()
    out = []
    for ops in turns:
        read = {b for n, b in ops if n == "Read"}
        edit = {b for n, b in ops if n in EDIT_TOOLS}
        write = {b for n, b in ops if n == "Write"}
        out.append(len((edit - read) & seen))
        seen |= read | edit | write
    return out


def flow_fields(ops: list[tuple[str, str]], carried: int) -> dict:
    read = {b for n, b in ops if n == "Read"}
    edit = {b for n, b in ops if n in EDIT_TOOLS}
    return {"carried": int(carried), "edit_files": len(edit), "edit_noread": len(edit - read), "read_files": len(read)}


def split_raw(calls: list[dict], markers: list[tuple[str, str]]) -> dict[str, list[dict]]:
    """`r13.split_calls` on the raw calls: a call belongs to the task whose prompt came last before it."""
    out: dict[str, list[dict]] = {task: [] for task, _ in markers}
    current = markers[0][0]
    for c in calls:
        out[current].append(c)
        for block in c["after"]:
            text = block.get("text") if isinstance(block, dict) else None
            for task, mark in markers:
                if text and mark in text:
                    current = task
    return out


def session_parts(s: dict, label: str, workspace_marker: bool = False, workspace: Path | None = None) -> tuple[list[str], dict[str, list[dict]]]:
    from bench.optimizer_lab import live_pilot as lp
    from bench.optimizer_lab import session_tokens as st
    calls = st.load(s["transcript"], main_only=False)
    order = list(s["order"])
    markers = [(t, str(workspace / lp.folder(t, label)) if workspace_marker else lp.folder(t, label)) for t in order]
    return order, split_raw(calls, markers)


def extract(runmap: dict, workspace: Path, fixture: Path, batch: str) -> list[dict]:
    """Aggregate rows (grouped task-turns of one batch) with the carried count; reads local transcripts, keeps counts only."""
    from bench.optimizer_lab import live_pilot as lp
    rows = []
    for label, s in sorted(runmap["sessions"].items()):
        order, parts = session_parts(s, label)
        for t in order:
            if not parts[t]:
                raise ValueError(f"no calls for task {t} in session {label}")
        ops = [turn_ops(parts[t]) for t in order]
        carried = carried_by_turn(ops)
        prev = None
        for pos, t in enumerate(order, 1):
            accepted, _ = lp.check(workspace, t, label, fixture)
            rows.append({"kind": "grouped", "batch": batch, "task": t, "label": f"session-{label}", "session": label, "pos": pos,
                         "accepted": bool(accepted), "continues": int((s.get("continues") or {}).get(t, 0))}
                        | r13.task_row([r13.call_dict(c) for c in parts[t]], prev) | flow_fields(ops[pos - 1], carried[pos - 1]))
            prev = rows[-1]["ctx_last"]
    return rows


def extract_flow(runmap: dict, batch: str) -> list[dict]:
    """Counts only, for the seen batches: per grouped task-turn the calls and the carried-edit fields."""
    rows = []
    for label, s in sorted(runmap["sessions"].items()):
        order, parts = session_parts(s, label)
        ops = [turn_ops(parts[t]) for t in order]
        carried = carried_by_turn(ops)
        for pos, t in enumerate(order, 1):
            rows.append({"batch": batch, "session": label, "task": t, "pos": pos, "k": len(parts[t])} | flow_fields(ops[pos - 1], carried[pos - 1]))
    return rows


# --- the partitions -------------------------------------------------------------------------------------------
def confirm3_tasks() -> list[str]:
    return sorted(json.loads((CONFIRM3 / "tasks.json").read_text()))


def earlier_confirm3(tasks: list[str]) -> list[list[list[str]]]:
    """Batches A, B, C as lists of sessions (the registered partitions of rounds 13, 15, 16)."""
    return [r13.partition(sorted(tasks)), list(r15.partition_b(sorted(tasks)).values()), list(r16.partition_c(sorted(tasks)).values())]


def _positions(parts: list[list[str]]) -> dict[str, int]:
    return {t: p for s in parts for p, t in enumerate(s)}


def partition_ok(parts: list[list[str]], earlier: list[list[list[str]]]) -> bool:
    """No session shares more than MAX_OVERLAP tasks with any earlier session, and no task stands at its position of the latest earlier batch."""
    if any(len(set(x) & set(y)) > MAX_OVERLAP for batch in earlier for y in batch for x in parts):
        return False
    pos_new, pos_last = _positions(parts), _positions(earlier[-1])
    return not any(pos_last.get(t) == pos_new[t] for t in pos_new)


def find_seed_e(tasks: list[str], earlier: list[list[list[str]]], start: int, limit: int = 1_000_000) -> int:
    for seed in range(start, start + limit):
        if partition_ok(r13.partition(sorted(tasks), seed), earlier):
            return seed
    raise ValueError("no seed found")


def partitions_e() -> dict[str, dict[str, list[str]]]:
    tasks = confirm3_tasks()
    earlier = earlier_confirm3(tasks)
    out = {}
    for b in ("E1", "E2"):
        seed = find_seed_e(tasks, earlier, SEED_E[b])
        parts = r13.partition(sorted(tasks), seed)
        out[b] = {label: p for label, p in zip(LABELS[b], parts)}
        earlier = earlier + [parts]
    return out


def partition_f(seed: int = SEED_F) -> dict[str, list[str]]:
    rng = random.Random(seed)
    out = {}
    for label in LABELS["F"]:
        order = list(F_SESSIONS[label])
        rng.shuffle(order)
        out[label] = order
    return out


def expected_partitions() -> dict[str, dict[str, list[str]]]:
    return partitions_e() | {"F": partition_f()}


def shared_positions(order: list[str]) -> int:
    """Positions 2 to 6 whose module (the part of the id before the last underscore) appeared earlier in the session."""
    seen, n = set(), 0
    for i, t in enumerate(order):
        m = t.rsplit("_", 1)[0]
        if m in seen:
            n += 1
        seen.add(m)
    return n


# --- data ----------------------------------------------------------------------------------------------------
def load(res_dir: Path = RES) -> dict[str, list[dict]]:
    """Rows per new batch: the fresh rows of the base batch (the truth) plus the new grouped rows."""
    seen = r21.load_batches(res_dir)
    new = json.loads((res_dir / RUNS_FILE).read_text())["batches"]
    out = {}
    for b in BATCHES:
        fresh = [r for r in seen[BASE[b]] if r["kind"] == "fresh"]
        out[b] = fresh + list(new[b]["rows"])
    return out


def grouped(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["kind"] == "grouped"]


# --- M0 ----------------------------------------------------------------------------------------------------------
def m0_batch(rows: list[dict], expected: dict[str, list[str]]) -> dict:
    """Validity of one new batch: complete sessions in the registered order (a re-run label ends with r), one model, launch comparable per
    task (first task against the median of the same task's fresh runs), cache identity."""
    fresh = [r for r in rows if r["kind"] == "fresh"]
    gr = grouped(rows)
    sessions = sorted({r["session"] for r in gr})
    base = {s[:-1] if s.endswith("r") and s[:-1] in expected else s: s for s in sessions}
    complete = bool(sorted(base) == sorted(expected)
                    and all([r["task"] for r in sorted((r for r in gr if r["session"] == base[b]), key=lambda r: r["pos"])] == expected[b]
                            and sorted(r["pos"] for r in gr if r["session"] == base[b]) == list(range(1, 7)) for b in expected)
                    and len(gr) == 6 * len(expected) and all(r["models"] == [MODEL] for r in gr) and all(r["k"] >= 2 for r in gr))
    c, detail = False, None
    if complete:
        detail = {"ctx1": [], "cw1": [], "ctx2": []}
        for r in (r for r in gr if r["pos"] == 1):
            same = [x for x in fresh if x["task"] == r["task"]]
            for k in detail:
                detail[k].append(r[k] / float(np.median([x[k] for x in same])) - 1)
        c = bool(all(abs(x) <= CTX1_TOL for x in detail["ctx1"]) and all(abs(x) <= CW1_TOL for x in detail["cw1"])
                 and all(abs(x) <= CTX2_TOL for x in detail["ctx2"]))
    d = bool(gr and all(r["gap_max"] <= GAP_TOL for r in gr))
    return {"complete": complete, "launch_comparable": c, "cache_identity": d,
            "launch_deviation_max": {k: round(max(abs(x) for x in v), 6) for k, v in detail.items()} if detail else None,
            "unaccepted": int(sum(not r["accepted"] for r in gr)), "continues": int(sum(r["continues"] for r in gr)),
            "cache_miss_calls": int(sum(r["misses"] for r in gr)), "all_ok": bool(complete and c and d)}


# --- the estimator --------------------------------------------------------------------------------------------
def k5(k: np.ndarray, e: np.ndarray, c: float = C_CARRY) -> np.ndarray:
    return np.asarray(k, dtype=float) + c * np.asarray(e, dtype=float)


def _priced_k5(judged: list[dict], calls: np.ndarray, launch: dict, rows: list[dict]) -> dict:
    """Total tokens and dollars of a fresh run with f_hat calls (the replay chain of rounds 14 to 21), error against the fresh mean, by session."""
    fresh = r21.fresh_by_task(rows)
    truth = {q: 0.0 for q in ("total", "usd")}
    est = {q: 0.0 for q in truth}
    for r, kk in zip(judged, calls):
        mq = r13.mean_quantities([r13.assemble(r13.row_components(x)) for x in fresh[r["task"]]])
        a = r13.assemble(r14.e8_components(r, launch, float(kk)))
        for q in truth:
            truth[q] += mq[q]
            est[q] += a[q]
    return {q: est[q] / truth[q] - 1 for q in truth}


def session_records(rows: list[dict], c: float = C_CARRY) -> list[dict]:
    """One record per session of the batch: judged task-turns (positions 2 to 6), K5 and the truth in calls and priced."""
    tc = r21.truth_calls(rows)
    sess = r13.session_rows(rows)
    out = []
    for s in sorted(sess):
        judged = [r for r in sess[s] if r["pos"] >= 2]
        k = np.array([float(r["k"]) for r in judged])
        e = np.array([float(r["carried"]) for r in judged])
        truth_t = np.array([tc[r["task"]] for r in judged])
        f_hat = k5(k, e, c)
        rec = {"session": s, "tasks": [r["task"] for r in judged], "k": k, "e": e, "truth_t": truth_t, "f_hat": f_hat,
               "error": float(f_hat.sum() / truth_t.sum() - 1), "k0_error": float(k.sum() / truth_t.sum() - 1)}
        if c == C_CARRY:
            rec["priced"] = _priced_k5(judged, f_hat, r13.launch_of(sess[s][0]), rows)
        out.append(rec)
    return out


def task_level(recs: list[dict]) -> dict:
    k = np.concatenate([r["k"] for r in recs])
    e = np.concatenate([r["e"] for r in recs])
    f = np.concatenate([r["truth_t"] for r in recs])
    f_hat = k + C_CARRY * e
    err = f_hat / f - 1
    true_save = 1.0 - k / f
    printed = e / (k + e)
    low = true_save < SAVE_PRINT
    high = true_save >= SAVE_HIGH
    false_share = float(np.mean(printed[low] >= SAVE_PRINT)) if low.sum() else None
    detect_share = float(np.mean(printed[high] >= SAVE_PRINT)) if high.sum() else None
    corr = float(np.corrcoef(e, f - k)[0, 1]) if np.std(e) > 0 and np.std(f - k) > 0 else None
    return {"errors": err, "n": int(len(k)), "n_low": int(low.sum()), "n_high": int(high.sum()),
            "false_share": false_share, "detect_share": detect_share,
            "d1_ratio": float((f - k).sum() / e.sum()) if e.sum() > 0 else None, "d2_corr": corr,
            "sum_e": float(e.sum()), "sum_f_minus_g": float((f - k).sum())}


# --- scoring --------------------------------------------------------------------------------------------------
def _stats(errs) -> dict:
    return summarize_abs(errs)


def judge(recs_by_batch: dict[str, list[dict]], comp_by_batch: dict[str, list[dict]], aa: tuple[float, float], m0: dict[str, dict]) -> dict:
    """The gates of addendum W on the pooled records."""
    recs = [r for b in BATCHES for r in recs_by_batch[b]]
    e_recs = recs_by_batch["E1"] + recs_by_batch["E2"]
    f_recs = recs_by_batch["F"]
    sess_err = [r["error"] for r in recs]
    p1_stats = _stats(sess_err)
    p1 = p1_stats["median"] <= P1_LIMITS[0] and p1_stats["p90"] <= P1_LIMITS[1]
    ge, gf = _stats([r["error"] for r in e_recs]), _stats([r["error"] for r in f_recs])
    p1g = all(s["median"] <= P1G_LIMITS[0] and s["p90"] <= P1G_LIMITS[1] for s in (ge, gf))
    tl = task_level(recs)
    task_stats = _stats(tl["errors"])
    lim2 = (max(P2_BASE[0], aa[0]), max(P2_BASE[1], aa[1]))
    p2 = task_stats["median"] <= lim2[0] and task_stats["p90"] <= lim2[1]
    p3_false = bool(tl["n_low"] >= MIN_CASES and tl["false_share"] is not None and tl["false_share"] <= FALSE_MAX)
    p3_detect = bool(tl["n_high"] >= MIN_CASES and tl["detect_share"] is not None and tl["detect_share"] >= DETECT_MIN)
    p3 = p3_false and p3_detect
    covered = [abs(np.log(r["f_hat"].sum() / r["truth_t"].sum())) <= Z90 * S_SESSION for r in recs]
    cover = float(np.mean(covered))
    half = float(np.exp(Z90 * S_SESSION) - 1.0)
    p4 = cover >= COVER_MIN and half <= HALF_WIDTH_MAX
    comp = {}
    for e in ("K0", "K2", "K4", "E0h", "E10"):
        comp[e] = _stats([float(c["est"][e].sum() / c["truth_t"].sum() - 1) for b in BATCHES for c in comp_by_batch[b]])
    p5_beats = {e: bool(p1_stats["median"] < comp[e]["median"]) for e in ("K0", "E0h", "K2", "K4")}
    p5 = all(p5_beats.values())
    priced = {q: _stats([r["priced"][q] for r in recs]) for q in ("total", "usd")}
    p6 = all(priced[q]["median"] <= P6_LIMITS[q][0] and priced[q]["p90"] <= P6_LIMITS[q][1] for q in priced)
    d1 = bool(tl["d1_ratio"] is not None and D1_RANGE[0] <= tl["d1_ratio"] <= D1_RANGE[1])
    d2 = bool(tl["d2_corr"] is not None and tl["d2_corr"] >= D2_MIN)
    # the CANDIDATE reading: E alone (E1 and E2 pooled)
    tl_e = task_level(e_recs)
    e_p1 = _stats([r["error"] for r in e_recs])
    e_p1_ok = e_p1["median"] <= P1_LIMITS[0] and e_p1["p90"] <= P1_LIMITS[1]
    e_p3 = bool(tl_e["n_low"] >= MIN_CASES and tl_e["false_share"] is not None and tl_e["false_share"] <= FALSE_MAX
                and tl_e["n_high"] >= MIN_CASES and tl_e["detect_share"] is not None and tl_e["detect_share"] >= DETECT_MIN)
    e_comp = {e: _stats([float(c["est"][e].sum() / c["truth_t"].sum() - 1) for b in ("E1", "E2") for c in comp_by_batch[b]]) for e in ("K0", "E0h", "K2", "K4")}
    e_p5 = all(e_p1["median"] < e_comp[e]["median"] for e in e_comp)
    e_priced = {q: _stats([r["priced"][q] for r in e_recs]) for q in ("total", "usd")}
    e_p6 = all(e_priced[q]["median"] <= P6_LIMITS[q][0] and e_priced[q]["p90"] <= P6_LIMITS[q][1] for q in e_priced)
    e_d1 = bool(tl_e["d1_ratio"] is not None and D1_RANGE[0] <= tl_e["d1_ratio"] <= D1_RANGE[1])
    valid = all(m0[b]["all_ok"] for b in BATCHES)
    supported = p1 and p1g and p2 and p3 and p4 and p5 and p6 and d1 and d2
    candidate = e_p1_ok and e_p3 and e_p5 and e_p6 and e_d1
    verdict = "NOT INFORMATIVE" if not valid else ("SUPPORTED" if supported else ("CANDIDATE" if candidate else "NOT SUPPORTED"))
    return {
        "valid": bool(valid), "verdict": verdict,
        "P1": {"stats": p1_stats, "limits": list(P1_LIMITS), "passes": bool(p1)},
        "P1g": {"E": ge, "F": gf, "limits": list(P1G_LIMITS), "passes": bool(p1g)},
        "P2": {"stats": task_stats, "limits": [lim2[0], lim2[1]], "aa": list(aa), "passes": bool(p2)},
        "P3": {"n_low": tl["n_low"], "false_share": tl["false_share"], "n_high": tl["n_high"], "detect_share": tl["detect_share"],
               "passes": bool(p3), "false_passes": bool(p3_false), "detect_passes": bool(p3_detect)},
        "P4": {"coverage": cover, "n_sessions": len(recs), "half_width": half, "passes": bool(p4)},
        "P5": {"comparators": comp, "beats": p5_beats, "passes": bool(p5)},
        "P6": {"priced": priced, "limits": {q: list(v) for q, v in P6_LIMITS.items()}, "passes": bool(p6)},
        "D1": {"ratio": tl["d1_ratio"], "sum_e": tl["sum_e"], "sum_f_minus_g": tl["sum_f_minus_g"], "range": list(D1_RANGE), "passes": d1},
        "D2": {"corr": tl["d2_corr"], "min": D2_MIN, "passes": d2},
        "candidate_reading_E": {"P1": e_p1, "P1_passes": bool(e_p1_ok), "P3_passes": e_p3, "P5_passes": bool(e_p5), "P6": e_priced, "P6_passes": bool(e_p6),
                                "D1_ratio": tl_e["d1_ratio"], "D1_passes": e_d1, "candidate": bool(candidate)},
    }


def descriptive(recs_by_batch: dict[str, list[dict]], rows_by_batch: dict[str, list[dict]]) -> dict:
    """Not gated: per-session table, signed errors, K0 errors, the constant c at other values, the carried count by position."""
    out = {"sessions": {}, "signed_median": {}, "c_sensitivity": {}, "carried_by_position": {}}
    for b in BATCHES:
        for r in recs_by_batch[b]:
            out["sessions"][r["session"]] = {"batch": b, "calls_grouped": float(r["k"].sum()), "carried": float(r["e"].sum()),
                                             "f_hat": float(r["f_hat"].sum()), "truth": float(r["truth_t"].sum()),
                                             "k5_error": r["error"], "k0_error": r["k0_error"]}
        out["signed_median"][b] = {"K5": float(np.median([r["error"] for r in recs_by_batch[b]])),
                                   "K0": float(np.median([r["k0_error"] for r in recs_by_batch[b]]))}
        out["c_sensitivity"][b] = {f"{c:g}": _stats([x["error"] for x in session_records(rows_by_batch[b], c)]) for c in SENSITIVITY_C}
        gr = grouped(rows_by_batch[b])
        out["carried_by_position"][b] = {str(p): float(np.mean([r["carried"] for r in gr if r["pos"] == p])) for p in range(1, 7)}
    return out


def seen_replay(batches: dict[str, list[dict]], flow: list[dict]) -> dict:
    """K5 on the 16 seen sessions of batches A to D from the stored flow counts (descriptive: these sessions suggested the estimator)."""
    by_key = {(f["batch"], f["session"], f["pos"]): f for f in flow}
    out, all_logs = {}, []
    for name, letters in (("confirm3", ("A", "B", "C")), ("spread20", ("D",))):
        errs, k0, logs = [], [], []
        for b in letters:
            rows = batches[b]
            tc = r21.truth_calls(rows)
            for s, rs in sorted(r13.session_rows(rows).items()):
                judged = [r for r in rs if r["pos"] >= 2]
                k = np.array([float(r["k"]) for r in judged])
                e = np.array([float(by_key[(b, s, r["pos"])]["carried"]) for r in judged])
                truth = float(sum(tc[r["task"]] for r in judged))
                errs.append(float(k5(k, e).sum() / truth - 1))
                k0.append(float(k.sum() / truth - 1))
                logs.append(float(np.log(truth / k5(k, e).sum())))
        all_logs += logs
        out[name] = {"n_sessions": len(errs), "k5": _stats(errs), "k0": _stats(k0), "log_residual_mean": float(np.mean(logs)),
                     "log_residual_sd": float(np.std(logs, ddof=1))}
    out["log_residual_rms_all"] = float(np.sqrt(np.mean(np.square(all_logs))))
    out["note"] = "descriptive; the constant S_SESSION was set from these sessions"
    return out


def score(prior_art: dict, res_dir: Path = RES) -> dict:
    rows_by_batch = load(res_dir)
    expected = expected_partitions()
    seen = r21.load_batches(res_dir)
    draws = r21.outside_draws(prior_art) | r21.fixture_draws(seen)
    rng = np.random.default_rng(SEED)
    m0 = {b: m0_batch(rows_by_batch[b], expected[b]) for b in BATCHES}
    head = {"label": "round 22 (addendum W): the carried-edit call-count estimator K5 scored once on new grouped sessions (E1, E2, F); the stored fresh runs are the truth",
            "partitions": expected, "m0": m0}
    if not all(v["complete"] for v in m0.values()):
        return head | {"verdict": "NOT INFORMATIVE", "gates": {"valid": False}, "note": "a batch is incomplete: no estimator was scored"}
    recs_by_batch = {b: session_records(rows_by_batch[b]) for b in BATCHES}
    comp_by_batch = {b: r21.session_cases(rows_by_batch[b], r21.prior_of(draws, FIXTURE_OF[b]), rng, priced=False) for b in BATCHES}
    aa = tuple(float(np.mean(x)) for x in zip(*(r21.aa_floor(seen[b]) for b in ("A", "D"))))
    j = judge(recs_by_batch, comp_by_batch, aa, m0)
    return head | {
        "constants": {"seed": SEED, "c_carry": C_CARRY, "s_session": S_SESSION, "z90": Z90, "p1_limits": list(P1_LIMITS),
                      "p1g_limits": list(P1G_LIMITS), "p2_base": list(P2_BASE), "save_print": SAVE_PRINT, "save_high": SAVE_HIGH,
                      "false_max": FALSE_MAX, "detect_min": DETECT_MIN, "min_cases": MIN_CASES, "cover_min": COVER_MIN,
                      "half_width_max": HALF_WIDTH_MAX, "p6_limits": {q: list(v) for q, v in P6_LIMITS.items()},
                      "d1_range": list(D1_RANGE), "d2_min": D2_MIN, "spend_cap_usd": SPEND_CAP},
        "gates": j, "descriptive": descriptive(recs_by_batch, rows_by_batch), "verdict": j["verdict"],
    }


# --- command line ---------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("partitions")
    e = sub.add_parser("extract")
    e.add_argument("--batch", required=True, choices=BATCHES)
    e.add_argument("--runmap", required=True)
    e.add_argument("--workspace", required=True)
    e.add_argument("--out", required=True)
    f = sub.add_parser("flow")
    f.add_argument("--runmap", action="append", required=True, help="BATCH=PATH, repeated")
    f.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "partitions":
        print(json.dumps(expected_partitions(), indent=1))
    elif a.cmd == "extract":
        fixture = CONFIRM3 if FIXTURE_OF[a.batch] == "confirm3" else SPREAD20
        rows = extract(json.loads(Path(a.runmap).read_text()), Path(a.workspace), fixture, a.batch)
        out = Path(a.out)
        payload = json.loads(out.read_text()) if out.exists() else {
            "label": "round 22 (addendum W): grouped task-turns of the new sessions, aggregates per run with the carried-edit count; no text",
            "model": MODEL, "batches": {}}
        payload["batches"][a.batch] = {"fixture": FIXTURE_OF[a.batch], "rows": rows}
        out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
        print(a.batch, len(rows), "rows")
    elif a.cmd == "flow":
        rows = []
        for spec in a.runmap:
            b, path = spec.split("=", 1)
            rows += extract_flow(json.loads(Path(path).read_text()), b)
        Path(a.out).write_text(json.dumps({"label": "round 22 (addendum W): carried-edit counts per grouped task-turn of the seen batches A to D (counts only, post hoc)",
                                           "rows": rows}, indent=1, sort_keys=True) + "\n")
        print(len(rows), "rows")
    else:
        result = score(json.loads((RES / "prior-art-call-count.json").read_text()))
        Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True, default=float) + "\n")
        print(json.dumps({"verdict": result["verdict"], "valid": result["gates"]["valid"]}))


if __name__ == "__main__":
    main()
