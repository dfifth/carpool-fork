"""Round 15 (addendum P): a history-based call count for the fresh baseline, tested on a sealed second grouped batch (B).

Batch B is the same 24 tasks of `fixtures/confirm3` regrouped into four new sessions of six (labels b1..b4, partition seed
20261235), scored against the 96 round-3 fresh runs. Two local steps:

    python -m bench.optimizer_lab.baseline_estimate_r15 extract --runmap RUNMAP.json --workspace WORKSPACE \
        --out bench/optimizer_lab/results/baseline-estimate-r15-runs.json
    python -m bench.optimizer_lab.baseline_estimate_r15 score --runs bench/optimizer_lab/results/baseline-estimate-r15-runs.json \
        --a-runs bench/optimizer_lab/results/baseline-estimate-r13-runs.json --out bench/optimizer_lab/results/baseline-estimate-r15.json

`extract` is the round-13 extraction (local transcripts, never printed or written; one aggregate row per run). `score` reads
only those rows. The frozen design, estimators and gates are in PLAN-baseline-estimate.md, addendum P. Only aggregates and
public fixture ids are written: no prompt, reply, path or session id.

Estimators (task j >= 2 of a session; position 1 is observed): E0 placebo, E2 (round-13 replay), E3 (whole-session hold-out
ratio), E8 (outside call ratio 0.775), E9 (history call count K = 4.5, lambda = 0.2; the primary), E9a (K = the session's own
first-task calls).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r14 as r14
from bench.optimizer_lab.baseline_estimate_r11 import gate_l3, summarize_abs

# --- frozen constants (addendum P) ---------------------------------------------------------------------
K_HISTORY = 4.5                 # mean first-task calls of the four scored batch-A sessions (4, 5, 4, 5)
LAMBDA_K = 0.2                  # the fresh arm's intraclass correlation of calls (round 13), rounded
RHO_E8 = 0.775                  # E8's outside call ratio (round 14, midpoint of the public range)
PARTITION_SEED = 20261235
LABELS = ("b1", "b2", "b3", "b4")
CTX1_TOL, CW1_TOL, CTX2_TOL = 0.01, 0.02, 0.025      # M0 (c): the call-2 context tolerance is the one change from round 13
ESTIMATORS = ("E0", "E2", "E3", "E8", "E9", "E9a")
JUDGED = ("E9", "E9a", "E8", "E2")                   # E9 is the primary; E9a and E8 second; E2 replicates round 13
PRIMARY = "E9"
A_HISTORY_FIRST_CALLS = (4, 5, 4, 5)                 # the K above, kept for the test and the report
QUANTITIES = r13.QUANTITIES
COMPONENTS = r13.COMPONENTS
SESSION_QUANTITIES = r13.SESSION_QUANTITIES


def partition_b(tasks: list[str]) -> dict[str, list[str]]:
    """Batch B: the 24 tasks, sorted, shuffled with random.Random(20261235), four sessions of six; label -> order."""
    parts = r13.partition(sorted(tasks), PARTITION_SEED)
    return {label: p for label, p in zip(LABELS, parts)}


# --- M0 ------------------------------------------------------------------------------------------------
def m0_checks(rows: list[dict]) -> dict:
    """Round 13's checks with the call-2 context tolerance 2.5% (addendum P); the other three checks are unchanged."""
    base = r13.m0_checks(rows)
    c, detail = False, None
    if base["fresh_complete"] and base["grouped_complete"]:
        fresh = [r for r in rows if r["kind"] == "fresh"]
        med = r13.fresh_medians(fresh)
        firsts = [r for r in rows if r["kind"] == "grouped" and r["pos"] == 1]
        detail = {"ctx1": [r["ctx1"] / med["ctx1"] - 1 for r in firsts],
                  "cw1": [r["cw1"] / med["cw1"] - 1 for r in firsts],
                  "ctx2": [r["ctx2"] / med["ctx2"] - 1 for r in firsts]}
        c = bool(all(abs(x) <= CTX1_TOL for x in detail["ctx1"]) and all(abs(x) <= CW1_TOL for x in detail["cw1"])
                 and all(abs(x) <= CTX2_TOL for x in detail["ctx2"]))
    return {"fresh_complete": base["fresh_complete"], "grouped_complete": base["grouped_complete"], "launch_comparable": c,
            "cache_identity": base["cache_identity"],
            "launch_deviation_max": {k: round(max(abs(x) for x in v), 6) for k, v in detail.items()} if detail else None,
            "launch_deviation_signed": {k: [round(x, 6) for x in v] for k, v in detail.items()} if detail else None,
            "cache_miss_calls": base["cache_miss_calls"], "gap_max": base["gap_max"],
            "all_ok": bool(base["fresh_complete"] and base["grouped_complete"] and c and base["cache_identity"])}


# --- estimators ------------------------------------------------------------------------------------------
def k_hat(k_task: float, k_later_mean: float, level: float, lam: float | None = None) -> float:
    """E9: the fresh call count of a later task = level x (1 + lam x (k_task / k_later_mean - 1)). Over a session's later
    tasks the relative counts average to 1, so the estimates average to the level."""
    lam = LAMBDA_K if lam is None else lam
    if k_later_mean <= 0:
        raise ValueError("the session's later-task mean calls must be positive")
    return level * (1.0 + lam * (k_task / k_later_mean - 1.0))


def predictions(rows: list[dict], level: float | None = None, lam: float | None = None, rho: float | None = None) -> list[dict]:
    """One record per grouped task (all positions): observed, truth and the six estimators. E3's ratio never uses the test
    session (whole-session hold-out); E9's level is the frozen history K; E9a's is the session's own first-task calls."""
    level = K_HISTORY if level is None else level
    lam = LAMBDA_K if lam is None else lam
    rho = RHO_E8 if rho is None else rho
    fresh = r13.fresh_groups(rows)
    truth_q = {t: r13.mean_quantities(v) for t, v in fresh.items()}
    truth_c = {t: {c: truth_q[t][c] for c in COMPONENTS} for t in fresh}
    sessions = r13.session_rows(rows)
    recs = []
    for s, rs in sessions.items():
        launch = r13.launch_of(rs[0])
        other = [r for u, rr in sessions.items() if u != s for r in rr if r["pos"] >= 2]
        kappa = {c: sum(truth_c[r["task"]][c] for r in other) / sum(r13.row_components(r)[c] for r in other)
                 for c in COMPONENTS}
        kbar = float(np.mean([r["k"] for r in rs if r["pos"] >= 2]))
        own = float(rs[0]["k"])
        prev = None
        for r in rs:
            obs = r13.row_components(r)
            if r["pos"] == 1:
                e = {name: dict(obs) for name in ("E2", "E3", "E8", "E9", "E9a")}
            else:
                e = {"E2": r13.e2_components(r, prev, launch),
                     "E3": {c: kappa[c] * obs[c] for c in COMPONENTS},
                     "E8": r14.e8_components(r, launch, r14.khat(r["k"], kbar, rho, lam)),
                     "E9": r14.e8_components(r, launch, k_hat(r["k"], kbar, level, lam)),
                     "E9a": r14.e8_components(r, launch, k_hat(r["k"], kbar, own, lam))}
            recs.append({"group": r["task"], "session": s, "pos": r["pos"], "obs": r13.assemble(obs),
                         "truth": truth_q[r["task"]], "E0": r13.assemble(obs)}
                        | {name: r13.assemble(v) for name, v in e.items()})
            prev = float(r["ctx_last"])
    return recs


# --- task-level evaluation, gates -------------------------------------------------------------------------
def evaluate(recs: list[dict], aa: dict[str, list[float]], estimators: tuple = ESTIMATORS) -> dict:
    res = {}
    for q in QUANTITIES:
        lim_med, lim_p90 = r13.effective_limits(q, aa[q])
        errs = {e: [r[e][q] / r["truth"][q] - 1 for r in recs] for e in estimators}
        summ = {e: summarize_abs(errs[e]) for e in estimators}
        cell = {"limit_median": round(lim_med, 6), "limit_p90": round(lim_p90, 6),
                "aa_median": round(float(np.median(aa[q])), 6),
                "aa_p90": round(float(np.percentile(aa[q], 90, method="linear")), 6)}
        for e in estimators:
            informative, passes, verdict = gate_l3(summ[e], summ["E0"], lim_med, lim_p90)
            cell[e] = {**summ[e], "verdict": verdict, "gate_passes": bool(passes),
                       "placebo_informative": bool(informative),
                       "signed_median": round(float(np.median(errs[e])), 6),
                       "share_at_or_below_truth": round(float(np.mean([x <= 0 for x in errs[e]])), 6)}
        res[q] = cell
    return res


def session_level(recs: list[dict], rows: list[dict], estimators: tuple = ESTIMATORS) -> dict:
    """Six-task session sums against the sum of the tasks' fresh means, per estimator and for B1 (six times the first
    task). usd and total are gated; the others are descriptive."""
    sa = r13.session_aa(rows)
    sessions = sorted({r["session"] for r in recs})
    out = {}
    for q in QUANTITIES:
        truth = {s: sum(r["truth"][q] for r in recs if r["session"] == s) for s in sessions}
        errs = {e: [sum(r[e][q] for r in recs if r["session"] == s) / truth[s] - 1 for s in sessions] for e in estimators}
        errs["B1"] = [r13.N_POS * next(r for r in recs if r["session"] == s and r["pos"] == 1)["obs"][q] / truth[s] - 1
                      for s in sessions]
        cell = {k: {"median": round(float(np.median(np.abs(v))), 6), "max": round(float(np.max(np.abs(v))), 6),
                    "signed": [round(float(x), 6) for x in v]} for k, v in errs.items()}
        cell["n"] = len(sessions)
        if q in SESSION_QUANTITIES:
            lim_med, lim_max = sa[q]["limit_median"], sa[q]["limit_max"]
            informative = cell["E0"]["median"] > lim_med
            cell |= {"aa_median": sa[q]["aa_median"], "aa_p95": sa[q]["aa_p95"], "limit_median": lim_med,
                     "limit_max": lim_max, "placebo_informative": bool(informative)}
            for e in estimators:
                if e == "E0":
                    continue
                passes = cell[e]["median"] <= lim_med and cell[e]["max"] <= lim_max
                cell[e] |= {"gate_passes": bool(passes),
                            "verdict": "NOT INFORMATIVE" if not informative else ("SUPPORTED" if passes else "NOT SUPPORTED")}
        out[q] = cell
    return out


def judge(est: str, ev: dict, recs: list[dict], session: dict, m0: dict) -> dict:
    """The dataset verdict of addendum P for estimator `est`: G0 to G5, then the registered rules."""
    g1 = bool(all(ev[q][est]["verdict"] == "SUPPORTED" for q in ("unc", "usd"))
              and all(ev[q][est]["gate_passes"] for q in ("cr", "total")))
    g2 = bool(all(ev[q][est]["median"] <= ev[q]["E3"]["median"] for q in ("unc", "cr", "total", "usd"))
              and all(ev[q][est]["median"] <= ev[q]["E2"]["median"] for q in ("cr", "total")))
    g3 = bool(session["usd"][est]["verdict"] == "SUPPORTED" and session["total"][est]["gate_passes"])
    g4 = {q: r13.false_saving(recs, q, est) for q in SESSION_QUANTITIES}
    g5 = {q: r13.coverage(recs, q, ev[q]["limit_p90"], est) for q in SESSION_QUANTITIES}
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
            "near_zero": r13.near_zero(recs, est)}


# --- development on batch A (exposed, not scored) -----------------------------------------------------------
def dev_on_a(rows: list[dict], lam: float | None = None) -> dict:
    """E9 on the exposed batch A with the history level taken from the other three sessions' first tasks (whole-session
    hold-out). Descriptive only: A was scored in round 13 and E9 was developed on it."""
    lam = LAMBDA_K if lam is None else lam
    sess = r13.session_rows(rows)
    truth = {t: r13.mean_quantities(v) for t, v in r13.fresh_groups(rows).items()}
    firsts = {s: rs[0] for s, rs in sess.items()}
    later = {s: float(np.mean([r["k"] for r in rs if r["pos"] >= 2])) for s, rs in sess.items()}
    hist = {s: float(np.mean([firsts[u]["k"] for u in firsts if u != s])) for s in sess}
    task = {q: [] for q in r14.QUANTS}
    ses = {q: [] for q in r14.QUANTS}
    for s, rs in sess.items():
        tot = {q: 0.0 for q in r14.QUANTS}
        tru = {q: 0.0 for q in r14.QUANTS}
        for r in rs:
            if r["pos"] == 1:
                v = r13.assemble(r13.row_components(r))
            else:
                v = r13.assemble(r14.e8_components(r, r13.launch_of(firsts[s]), k_hat(r["k"], later[s], hist[s], lam)))
                for q in r14.QUANTS:
                    task[q].append(v[q] / truth[r["task"]][q] - 1.0)
            for q in r14.QUANTS:
                tot[q] += v[q]
                tru[q] += truth[r["task"]][q]
        for q in r14.QUANTS:
            ses[q].append(tot[q] / tru[q] - 1.0)
    return {"history_level": {s: round(v, 4) for s, v in hist.items()},
            "task_level": {q: r14._stats(v) for q, v in task.items()},
            "session_level": {q: r14._stats(v) | {"signed": [round(float(x), 6) for x in v]} for q, v in ses.items()}}


# --- the report ---------------------------------------------------------------------------------------------
def signed_by(recs: list[dict], key: str, est: str, q: str) -> dict:
    out = {}
    for v in sorted({r[key] for r in recs}):
        errs = [r[est][q] / r["truth"][q] - 1 for r in recs if r[key] == v]
        out[f"{key}={v}"] = {"n": len(errs), "signed_median": round(float(np.median(errs)), 6),
                             "median_abs": round(float(np.median(np.abs(errs))), 6)}
    return out


def score(payload: dict, a_rows: list[dict] | None = None, level: float | None = None, rho: float | None = None) -> dict:
    """`level` and `rho` default to the frozen K_HISTORY and RHO_E8 (round 15); round 16 passes its own."""
    rows = payload["rows"]
    m0 = m0_checks(rows)
    result = {"label": payload.get("label"), "m0": m0}
    if not m0["all_ok"]:                  # a failed data check stops the scoring; the check numbers are the result
        result["verdicts"] = {e: "INVALID" for e in JUDGED}
        return result
    allrecs = predictions(rows, level=level, rho=rho)
    cases = [r for r in allrecs if r["pos"] >= 2]
    aa = r13.aa_errors(r13.fresh_groups(rows))
    ev = evaluate(cases, aa)
    session = session_level(allrecs, rows)
    judged = {e: judge(e, ev, cases, session, m0) for e in JUDGED}
    drift = {q: round(float(np.median([abs(r["E0"][q] / r["truth"][q] - 1) for r in allrecs if r["pos"] == 1])), 6)
             for q in QUANTITIES}
    grouped = [r for r in rows if r["kind"] == "grouped"]
    sess = r13.session_rows(rows)
    result |= {
        "n_cases": len(cases), "task_level": ev, "session_level": session, "judged": judged,
        "verdicts": {e: judged[e]["verdict"] for e in JUDGED}, "primary": PRIMARY,
        "descriptive": {
            "saving_all": {q: round(r13.saving_of(allrecs, q), 6) for q in QUANTITIES},
            "saving_cases": {q: round(r13.saving_of(cases, q), 6) for q in QUANTITIES},
            "by_position": r13.by_key(allrecs, "pos"), "by_session": r13.by_key(allrecs, "session"),
            "signed_by_position": {e: {q: signed_by(cases, "pos", e, q) for q in ("total", "usd")} for e in ("E2", "E9")},
            "signed_by_session": {e: {q: signed_by(cases, "session", e, q) for q in ("total", "usd")} for e in ("E2", "E9")},
            "drift_position1_E0_median": drift,
            "calls_per_task": {"fresh": round(float(np.mean([r["k"] for r in rows if r["kind"] == "fresh"])), 3),
                               "grouped": round(float(np.mean([r["k"] for r in grouped])), 3)},
            "first_task_calls": {"sessions": {s: rs[0]["k"] for s, rs in sess.items()},
                                 "mean": round(float(np.mean([rs[0]["k"] for rs in sess.values()])), 3), "K": K_HISTORY},
            "call_ratio": r14.batch_ratio(rows),
            "same_call_count": r14.same_call_count(rows),
            "accepted": {"grouped": int(sum(r["accepted"] for r in grouped)), "of": len(grouped),
                         "fresh": int(sum(r["accepted"] for r in rows if r["kind"] == "fresh"))},
            "continues": int(sum(r["continues"] for r in grouped)),
            "session_usd": {s: round(sum(r13.assemble(r13.row_components(r))["usd"] for r in rs), 4) for s, rs in sess.items()},
            "misses": int(sum(r["misses"] for r in rows))},
    }
    if a_rows is not None:
        result["development_batch_a"] = {"status": "exposed in round 13; E9 was developed on it; not scored",
                                         "E9_leave_one_session_out": dev_on_a(a_rows)}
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
    s.add_argument("--a-runs", default=None)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "extract":
        runmap = json.loads(Path(a.runmap).read_text())
        meta = {(r["task"], r["label"]): r for r in json.loads(Path(a.fresh_runs).read_text())["per_run"]}
        payload = r13.extract(runmap, Path(a.workspace), meta)
        payload["label"] = ("live measurement (Claude Code subagents on nmayp's subscription): one-task sessions of round 3 "
                            "and six-task sessions of batch B (round 15); aggregates per run, no text")
        Path(a.out).write_text(json.dumps(payload, indent=1) + "\n")
        print(f"wrote {len(payload['rows'])} rows to {a.out}")
    else:
        payload = json.loads(Path(a.runs).read_text())
        a_rows = json.loads(Path(a.a_runs).read_text())["rows"] if a.a_runs else None
        result = score(payload, a_rows)
        Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        print(json.dumps(result["verdicts"]))


if __name__ == "__main__":
    main()
