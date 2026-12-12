"""Round 13 (addendum N): the first live paired test on Claude Code subagents.

Six tasks per session (new, four sessions) against the 96 one-task runs of round 3 (24 tasks, four runs each), read from
per-call counters. Two steps, both local:

    python -m bench.optimizer_lab.baseline_estimate_r13 extract --runmap RUNMAP.json --workspace WORKSPACE \
        --out bench/optimizer_lab/results/baseline-estimate-r13-runs.json
    python -m bench.optimizer_lab.baseline_estimate_r13 score --runs bench/optimizer_lab/results/baseline-estimate-r13-runs.json \
        --out bench/optimizer_lab/results/baseline-estimate-r13.json

`extract` reads the local subagent transcripts (never printed, never written) and writes one aggregate row per run; `score`
reads only those rows. RUNMAP.json is local: {"fresh": [{"task", "label", "transcript"}], "sessions": {label:
{"transcript", "order": [tasks], "continues": {task: n}}}}. The frozen design is in PLAN-baseline-estimate.md, addendum N.
Only aggregates and public fixture ids are written: no prompt, reply, path or session id.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from bench.optimizer_lab.baseline_estimate_r11 import gate_l3, summarize_abs

# --- frozen constants (addendum N) -----------------------------------------------------------
MODEL = "claude-sonnet-5-5"
LIMITS = {                 # (median, p90): the round-11 L3 limits
    "unc": (0.10, 0.20),
    "out": (0.15, 0.30),
    "cr": (0.10, 0.20),
    "total": (0.10, 0.20),
    "usd": (0.12, 0.25),
}
COMPONENTS = ("unc", "cr", "out")
QUANTITIES = ("unc", "out", "cr", "total", "usd")
ESTIMATORS = ("E0", "E1", "E2", "E3", "E5")
FRESH_PER_TASK = 4
N_TASKS = 24
N_SESSIONS = 4
N_POS = 6
LAMBDA = {"cr": 0.25, "out": 0.4}          # E5 shrinkage (round-ups of the fresh arm's ICCs 0.21, 0.37)
SAVE_LIMIT = 0.15
FALSE_MAX = 0.10
MIN_DENOM = 5
COVER_MIN = 0.80
NEAR_ZERO = 0.05
MISS_TOKENS = 5000          # a call whose cache read is this far below the previous context is a cache miss
GAP_TOL = 1000              # non-miss calls: cache read within this of the previous context (M0 d)
CTX1_TOL, CW1_TOL, CTX2_TOL = 0.01, 0.02, 0.01
PARTITION_SEED = 20261211
AA_SEED = 13
AA_DRAWS = 4000
SESSION_QUANTITIES = ("total", "usd")


# --- quantities ------------------------------------------------------------------------------
def usd_of(unc: float, cr: float, out: float) -> float:
    """The plan's fixture bill formula (Opus 5.5 list prices on the measured tokens)."""
    return 4e-6 * (1.25 * unc + 0.05 * cr + 5 * out)


def assemble(comp: dict) -> dict:
    unc, cr, out = comp["unc"], comp["cr"], comp["out"]
    return {"unc": float(unc), "out": float(out), "cr": float(cr),
            "total": float(unc + cr + out), "usd": usd_of(unc, cr, out)}


def row_components(row: dict) -> dict:
    return {"unc": float(row["inp"] + row["cw"]), "cr": float(row["cr"]), "out": float(row["out"])}


# --- extraction ------------------------------------------------------------------------------
def call_dict(call: dict) -> dict:
    u = call["usage"]
    return {"in": int(u.get("input_tokens", 0)), "cw": int(u.get("cache_creation_input_tokens", 0)),
            "cr": int(u.get("cache_read_input_tokens", 0)), "out": int(u.get("output_tokens", 0)),
            "model": call.get("model")}


def split_calls(calls: list[dict], markers: list[tuple[str, str]]) -> dict[str, list[dict]]:
    """Calls per task for one subagent given several tasks in turn. A call belongs to the task whose prompt came last
    before it; the first task's prompt opens the transcript. `calls` are `session_tokens.load` calls."""
    out = {task: [] for task, _ in markers}
    current = markers[0][0]
    for c in calls:
        out[current].append(call_dict(c))
        for block in c["after"]:
            text = block.get("text") if isinstance(block, dict) else None
            for task, mark in markers:
                if text and mark in text:
                    current = task
    return out


def task_row(calls: list[dict], prev_ctx: int | None = None) -> dict:
    """Aggregates of one task's calls. `prev_ctx`: the context of the call before the first (None for a fresh run and for
    the first task of a session)."""
    ctxs = [c["in"] + c["cw"] + c["cr"] for c in calls]
    prev, gaps, misses = prev_ctx, [], 0
    for c, ctx in zip(calls, ctxs):
        if prev is not None:
            gap = prev - c["cr"]
            if gap > MISS_TOKENS:
                misses += 1
            else:
                gaps.append(abs(gap))
        prev = ctx
    second = len(calls) > 1
    return {"k": len(calls), "inp": sum(c["in"] for c in calls), "cw": sum(c["cw"] for c in calls),
            "cr": sum(c["cr"] for c in calls), "out": sum(c["out"] for c in calls),
            "ctx1": ctxs[0], "cw1": calls[0]["in"] + calls[0]["cw"],
            "ctx2": ctxs[1] if second else None, "cw2": calls[1]["in"] + calls[1]["cw"] if second else None,
            "ctx_last": ctxs[-1], "misses": misses, "gap_max": max(gaps) if gaps else 0,
            "models": sorted({str(c["model"]) for c in calls})}


def partition(tasks: list[str], seed: int = PARTITION_SEED) -> list[list[str]]:
    """The 24 tasks, sorted, shuffled with random.Random(seed) and cut into four sessions of six (the shuffled order is
    the session's order)."""
    order = sorted(tasks)
    random.Random(seed).shuffle(order)
    size = len(order) // N_SESSIONS
    return [order[i * size:(i + 1) * size] for i in range(N_SESSIONS)]


def extract(runmap: dict, workspace: Path, fresh_meta: dict, fixture: Path | None = None) -> dict:
    """Aggregate rows from local transcripts. `fresh_meta`: {(task, label): {"accepted", "continues"}} from round 3."""
    from bench.optimizer_lab import live_pilot as lp
    from bench.optimizer_lab import session_tokens as st
    fixture = fixture or (Path(lp.__file__).parent / "fixtures" / "confirm3")
    rows = []
    for r in runmap["fresh"]:
        calls = [call_dict(c) for c in st.load(r["transcript"], main_only=False)]
        meta = fresh_meta[(r["task"], r["label"])]
        rows.append({"kind": "fresh", "task": r["task"], "label": r["label"], "session": None, "pos": None,
                     "accepted": bool(meta["accepted"]), "continues": int(meta["continues"])} | task_row(calls))
    for label, s in sorted(runmap["sessions"].items()):
        calls = st.load(s["transcript"], main_only=False)
        order = list(s["order"])
        markers = [(t, str(workspace / lp.folder(t, label))) for t in order]
        parts = split_calls(calls, markers)
        prev = None
        for pos, t in enumerate(order, 1):
            if not parts[t]:
                raise ValueError(f"no calls for task {t} in session {label}")
            accepted, _ = lp.check(workspace, t, label, fixture)
            rows.append({"kind": "grouped", "task": t, "label": f"session-{label}", "session": label, "pos": pos,
                         "accepted": bool(accepted), "continues": int((s.get("continues") or {}).get(t, 0))}
                        | task_row(parts[t], prev))
            prev = rows[-1]["ctx_last"]
    return {"label": "live measurement (Claude Code subagents on nmayp's subscription): one-task sessions of round 3 "
                     "and six-task sessions of round 13; aggregates per run, no text",
            "fixture": "confirm3", "model": MODEL, "rows": rows}


# --- M0 --------------------------------------------------------------------------------------
def fresh_medians(fresh: list[dict]) -> dict:
    return {"ctx1": float(np.median([r["ctx1"] for r in fresh])), "cw1": float(np.median([r["cw1"] for r in fresh])),
            "ctx2": float(np.median([r["ctx2"] for r in fresh]))}


def m0_checks(rows: list[dict]) -> dict:
    fresh = [r for r in rows if r["kind"] == "fresh"]
    grouped = [r for r in rows if r["kind"] == "grouped"]
    ft = sorted({r["task"] for r in fresh})
    sessions = sorted({r["session"] for r in grouped})
    a = bool(len(fresh) == FRESH_PER_TASK * N_TASKS and len(ft) == N_TASKS
             and all(sum(r["task"] == t for r in fresh) == FRESH_PER_TASK for t in ft)
             and all(r["models"] == [MODEL] for r in fresh) and all(r["k"] >= 3 for r in fresh))
    gt = [r["task"] for r in grouped]
    b = bool(len(grouped) == N_SESSIONS * N_POS and len(sessions) == N_SESSIONS
             and sorted(gt) == ft
             and all(sorted(r["pos"] for r in grouped if r["session"] == s) == list(range(1, N_POS + 1)) for s in sessions)
             and all(r["models"] == [MODEL] for r in grouped) and all(r["k"] >= 2 for r in grouped))
    c = False
    cdetail = {}
    if a and b:
        med = fresh_medians(fresh)
        firsts = [r for r in grouped if r["pos"] == 1]
        cdetail = {"ctx1": [r["ctx1"] / med["ctx1"] - 1 for r in firsts],
                   "cw1": [r["cw1"] / med["cw1"] - 1 for r in firsts],
                   "ctx2": [r["ctx2"] / med["ctx2"] - 1 for r in firsts]}
        c = bool(all(abs(x) <= CTX1_TOL for x in cdetail["ctx1"]) and all(abs(x) <= CW1_TOL for x in cdetail["cw1"])
                 and all(abs(x) <= CTX2_TOL for x in cdetail["ctx2"]))
    d = bool(rows and all(r["gap_max"] <= GAP_TOL for r in rows))
    return {"fresh_complete": a, "grouped_complete": b, "launch_comparable": c, "cache_identity": d,
            "launch_deviation_max": {k: round(max(abs(x) for x in v), 6) for k, v in cdetail.items()} if cdetail else None,
            "cache_miss_calls": int(sum(r["misses"] for r in rows)), "gap_max": int(max((r["gap_max"] for r in rows), default=0)),
            "all_ok": bool(a and b and c and d)}


# --- estimators --------------------------------------------------------------------------------
def launch_of(first: dict) -> dict:
    """W1, W2, L1, L2 from the session's first task (its first two calls)."""
    return {"W1": float(first["cw1"]), "W2": float(first["cw2"]), "L1": float(first["ctx1"]), "L2": float(first["ctx2"])}


def e1_components(row: dict, prev_ctx: float, launch: dict) -> dict:
    comp = row_components(row)
    e = max(0.0, prev_ctx - launch["L1"])
    return {"unc": comp["unc"], "cr": max(0.0, comp["cr"] - row["k"] * e), "out": comp["out"]}


def e2_components(row: dict, prev_ctx: float, launch: dict) -> dict:
    comp = row_components(row)
    e = max(0.0, prev_ctx - launch["L2"])
    return {"unc": comp["unc"] + launch["W1"] + launch["W2"],
            "cr": max(0.0, comp["cr"] - row["k"] * e - launch["W1"] - 2.0 * launch["W2"]),
            "out": comp["out"]}


def session_rows(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in sorted((r for r in rows if r["kind"] == "grouped"), key=lambda r: (r["session"], r["pos"])):
        out.setdefault(r["session"], []).append(r)
    return out


def fresh_groups(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        if r["kind"] == "fresh":
            out.setdefault(r["task"], []).append(assemble(row_components(r)))
    return out


def mean_quantities(runs: list[dict]) -> dict:
    return {q: float(np.mean([x[q] for x in runs])) for q in QUANTITIES}


def predictions(rows: list[dict]) -> list[dict]:
    """One record per grouped task (all positions): observed, truth and the five estimators. The test session never
    enters E3's ratio (whole-session hold-out)."""
    fresh = fresh_groups(rows)
    truth_q = {t: mean_quantities(v) for t, v in fresh.items()}
    truth_c = {t: {c: truth_q[t][c] for c in COMPONENTS} for t in fresh}
    sessions = session_rows(rows)
    recs = []
    for s, rs in sessions.items():
        launch = launch_of(rs[0])
        other = [r for u, rr in sessions.items() if u != s for r in rr if r["pos"] >= 2]
        kappa = {c: sum(truth_c[r["task"]][c] for r in other) / sum(row_components(r)[c] for r in other)
                 for c in COMPONENTS}
        prev = None
        comp2, per = [], []
        for r in rs:
            obs = row_components(r)
            if r["pos"] == 1:
                e1 = e2 = e3 = dict(obs)
            else:
                e1 = e1_components(r, prev, launch)
                e2 = e2_components(r, prev, launch)
                e3 = {c: kappa[c] * obs[c] for c in COMPONENTS}
            comp2.append(e2)
            per.append((r, obs, e1, e2, e3))
            prev = float(r["ctx_last"])
        mean2 = {c: float(np.mean([x[c] for x in comp2])) for c in COMPONENTS}
        for (r, obs, e1, e2, e3) in per:
            e5 = {"unc": e2["unc"]} | {c: LAMBDA[c] * e2[c] + (1 - LAMBDA[c]) * mean2[c] for c in ("cr", "out")}
            recs.append({"group": r["task"], "session": s, "pos": r["pos"], "obs": assemble(obs), "truth": truth_q[r["task"]],
                         "E0": assemble(obs), "E1": assemble(e1), "E2": assemble(e2), "E3": assemble(e3),
                         "E5": assemble(e5)})
    return recs


# --- noise, limits, gates -----------------------------------------------------------------------
def aa_errors(groups: dict[str, list[dict]]) -> dict[str, list[float]]:
    """|run / mean of the task's other runs - 1| per quantity."""
    out = {q: [] for q in QUANTITIES}
    for runs in groups.values():
        for i, r in enumerate(runs):
            rest = [x for j, x in enumerate(runs) if j != i]
            for q in QUANTITIES:
                out[q].append(abs(r[q] / float(np.mean([x[q] for x in rest])) - 1))
    return out


def effective_limits(q: str, aa: list[float]) -> tuple[float, float]:
    a = np.asarray(aa, dtype=float)
    lim_med, lim_p90 = LIMITS[q]
    return max(lim_med, float(np.median(a))), max(lim_p90, float(np.percentile(a, 90, method="linear")))


def evaluate(recs: list[dict], aa: dict[str, list[float]]) -> dict:
    res = {}
    for q in QUANTITIES:
        lim_med, lim_p90 = effective_limits(q, aa[q])
        errs = {e: [r[e][q] / r["truth"][q] - 1 for r in recs] for e in ESTIMATORS}
        summ = {e: summarize_abs(errs[e]) for e in ESTIMATORS}
        cell = {"limit_median": round(lim_med, 6), "limit_p90": round(lim_p90, 6),
                "aa_median": round(float(np.median(aa[q])), 6),
                "aa_p90": round(float(np.percentile(aa[q], 90, method="linear")), 6)}
        for e in ESTIMATORS:
            informative, passes, verdict = gate_l3(summ[e], summ["E0"], lim_med, lim_p90)
            cell[e] = {**summ[e], "verdict": verdict, "gate_passes": bool(passes),
                       "placebo_informative": bool(informative),
                       "signed_median": round(float(np.median(errs[e])), 6),
                       "share_at_or_below_truth": round(float(np.mean([x <= 0 for x in errs[e]])), 6)}
        res[q] = cell
    return res


def saving(obs: float, base: float) -> float:
    return 1.0 - obs / base


def saving_of(recs: list[dict], q: str) -> float:
    return 1.0 - sum(r["obs"][q] for r in recs) / sum(r["truth"][q] for r in recs)


def false_saving(recs: list[dict], q: str, est: str) -> dict:
    """Among records whose true saving is below 15%, the share where the estimator prints 15%+."""
    den = [r for r in recs if saving(r["obs"][q], r["truth"][q]) < SAVE_LIMIT]
    false = [r for r in den if saving(r["obs"][q], r[est][q]) >= SAVE_LIMIT]
    testable = len(den) >= MIN_DENOM
    share = len(false) / len(den) if den else None
    return {"n_below_15": len(den), "n_false": len(false), "share": None if share is None else round(share, 6),
            "testable": bool(testable), "ok": bool((not testable) or share <= FALSE_MAX)}


def coverage(recs: list[dict], q: str, w: float, est: str) -> dict:
    hit = [r[est][q] * (1 - w) <= r["truth"][q] <= r[est][q] * (1 + w) for r in recs]
    share = float(np.mean(hit))
    return {"half_width": round(w, 6), "width": round(2 * w, 6), "share": round(share, 6), "ok": bool(share >= COVER_MIN)}


def near_zero(recs: list[dict], est: str) -> dict:
    sel = [r for r in recs if abs(saving(r["obs"]["total"], r["truth"]["total"])) <= NEAR_ZERO]
    false = [r for r in sel if saving(r["obs"]["total"], r[est]["total"]) >= SAVE_LIMIT]
    return {"n": len(sel), "n_printing_15": len(false)}


def session_aa(rows: list[dict]) -> dict:
    """Pseudo-sessions of six distinct tasks, one random fresh run each, against the tasks' other-run means."""
    fresh = fresh_groups(rows)
    tasks = sorted(fresh)
    rng = random.Random(AA_SEED)
    errs = {q: [] for q in SESSION_QUANTITIES}
    for _ in range(AA_DRAWS):
        chosen = rng.sample(tasks, N_POS)
        picks = [(t, rng.randrange(len(fresh[t]))) for t in chosen]
        for q in SESSION_QUANTITIES:
            num = sum(fresh[t][i][q] for t, i in picks)
            den = sum(float(np.mean([x[q] for j, x in enumerate(fresh[t]) if j != i])) for t, i in picks)
            errs[q].append(abs(num / den - 1))
    out = {}
    for q in SESSION_QUANTITIES:
        a = np.asarray(errs[q])
        lim_med, lim_p90 = LIMITS[q]
        out[q] = {"aa_median": round(float(np.median(a)), 6), "aa_p95": round(float(np.percentile(a, 95, method="linear")), 6),
                  "limit_median": round(max(lim_med, float(np.median(a))), 6),
                  "limit_max": round(max(lim_p90, float(np.percentile(a, 95, method="linear"))), 6)}
    return out


def session_level(recs: list[dict], rows: list[dict]) -> dict:
    sa = session_aa(rows)
    sessions = sorted({r["session"] for r in recs})
    out = {}
    for q in QUANTITIES:
        truth = {s: sum(r["truth"][q] for r in recs if r["session"] == s) for s in sessions}
        est = {e: {s: sum(r[e][q] for r in recs if r["session"] == s) for s in sessions} for e in ("E0", "E2")}
        b1 = {}
        for s in sessions:
            first = next(r for r in recs if r["session"] == s and r["pos"] == 1)
            b1[s] = N_POS * first["obs"][q]
        errs = {"E0": [est["E0"][s] / truth[s] - 1 for s in sessions], "E2": [est["E2"][s] / truth[s] - 1 for s in sessions],
                "B1": [b1[s] / truth[s] - 1 for s in sessions]}
        cell = {k: {"median": round(float(np.median(np.abs(v))), 6), "max": round(float(np.max(np.abs(v))), 6),
                    "signed": [round(float(x), 6) for x in v]} for k, v in errs.items()}
        cell["n"] = len(sessions)
        if q in SESSION_QUANTITIES:
            lim_med, lim_max = sa[q]["limit_median"], sa[q]["limit_max"]
            informative = cell["E0"]["median"] > lim_med
            passes = cell["E2"]["median"] <= lim_med and cell["E2"]["max"] <= lim_max
            cell |= {"aa_median": sa[q]["aa_median"], "aa_p95": sa[q]["aa_p95"], "limit_median": lim_med, "limit_max": lim_max,
                     "placebo_informative": bool(informative), "gate_passes": bool(passes),
                     "verdict": "NOT INFORMATIVE" if not informative else ("SUPPORTED" if passes else "NOT SUPPORTED")}
        out[q] = cell
    return out


def judge(est: str, ev: dict, recs: list[dict], session: dict, m0: dict) -> dict:
    """The dataset verdict of addendum N for estimator `est` (E2 is the primary, E5 the second)."""
    g1 = bool(all(ev[q][est]["verdict"] == "SUPPORTED" for q in ("unc", "usd"))
              and all(ev[q][est]["gate_passes"] for q in ("cr", "total")))
    g2 = bool(all(ev[q][est]["median"] <= ev[q]["E3"]["median"] for q in ("unc", "cr", "total", "usd"))
              and all(ev[q][est]["median"] <= ev[q]["E1"]["median"] for q in ("unc", "usd")))
    g3 = bool(session["usd"]["verdict"] == "SUPPORTED" and session["total"]["gate_passes"])
    g4 = {q: false_saving(recs, q, est) for q in SESSION_QUANTITIES}
    g5 = {q: coverage(recs, q, ev[q]["limit_p90"], est) for q in SESSION_QUANTITIES}
    g4_ok = all(v["ok"] for v in g4.values())
    g5_ok = all(v["ok"] for v in g5.values())
    core = bool(all(ev[q][est]["verdict"] == "SUPPORTED" for q in ("unc", "usd")) and g2)
    if not m0["all_ok"]:
        verdict = "INVALID"
    elif not ev["usd"][est]["placebo_informative"]:
        verdict = "NOT INFORMATIVE"
    elif g1 and g2 and g3 and g4_ok and g5_ok:
        verdict = "SUPPORTED"
    elif core:
        verdict = "CANDIDATE"
    else:
        verdict = "NOT SUPPORTED"
    return {"verdict": verdict, "G0": bool(m0["all_ok"]), "G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5,
            "near_zero": near_zero(recs, est)}


def by_key(recs: list[dict], key: str) -> dict:
    out = {}
    for v in sorted({r[key] for r in recs}):
        sub = [r for r in recs if r[key] == v]
        out[f"{key}={v}"] = {q: round(saving_of(sub, q), 6) for q in QUANTITIES}
    return out


def score(payload: dict) -> dict:
    rows = payload["rows"]
    m0 = m0_checks(rows)
    result = {"label": payload.get("label"), "m0": m0}
    if not m0["all_ok"]:                  # the plan: a failed data check stops the scoring; the check numbers are the result
        result["verdicts"] = {"E2": "INVALID", "E5": "INVALID"}
        return result
    allrecs = predictions(rows)
    cases = [r for r in allrecs if r["pos"] >= 2]
    aa = aa_errors(fresh_groups(rows))
    ev = evaluate(cases, aa)
    session = session_level(allrecs, rows)
    j2, j5 = judge("E2", ev, cases, session, m0), judge("E5", ev, cases, session, m0)
    drift = {q: round(float(np.median([abs(r["E0"][q] / r["truth"][q] - 1) for r in allrecs if r["pos"] == 1])), 6)
             for q in QUANTITIES}
    grouped = [r for r in rows if r["kind"] == "grouped"]
    result |= {
        "n_cases": len(cases), "task_level": ev, "session_level": session, "E2": j2, "E5": j5,
        "verdicts": {"E2": j2["verdict"], "E5": j5["verdict"]},
        "descriptive": {"saving_all": {q: round(saving_of(allrecs, q), 6) for q in QUANTITIES},
                        "saving_cases": {q: round(saving_of(cases, q), 6) for q in QUANTITIES},
                        "by_position": by_key(allrecs, "pos"), "by_session": by_key(allrecs, "session"),
                        "drift_position1_E0_median": drift,
                        "calls_per_task": {"fresh": round(float(np.mean([r["k"] for r in rows if r["kind"] == "fresh"])), 3),
                                           "grouped": round(float(np.mean([r["k"] for r in grouped])), 3)},
                        "accepted": {"grouped": int(sum(r["accepted"] for r in grouped)), "of": len(grouped),
                                     "fresh": int(sum(r["accepted"] for r in rows if r["kind"] == "fresh"))},
                        "continues": int(sum(r["continues"] for r in grouped)),
                        "session_usd": {s: round(sum(assemble(row_components(r))["usd"] for r in rs), 4)
                                        for s, rs in session_rows(rows).items()}},
    }
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--runmap", required=True)
    e.add_argument("--workspace", required=True)
    e.add_argument("--fresh-runs", default="bench/optimizer_lab/results/baseline-estimate-r3-runs.json")
    e.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--runs", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "extract":
        runmap = json.loads(Path(a.runmap).read_text())
        meta = {(r["task"], r["label"]): r for r in json.loads(Path(a.fresh_runs).read_text())["per_run"]}
        payload = extract(runmap, Path(a.workspace), meta)
        Path(a.out).write_text(json.dumps(payload, indent=1) + "\n")
        print(f"wrote {len(payload['rows'])} rows to {a.out}")
    else:
        payload = json.loads(Path(a.runs).read_text())
        result = score(payload)
        Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result["verdicts"]))


if __name__ == "__main__":
    main()
