"""Round 23 (addendum X): the carried-turn call-count estimator K6, tested on new grouped sessions.

A grouped session's later task-turn that edits a file without reading it in that turn, and whose basename an earlier turn touched (a
"carried" turn, round 22's e_t > 0), avoided about 1.30 model calls against a standalone run of the same task; every other turn avoided
about none on average (development facts in the plan, addendum X, recomputed by `development`). With g_t the calls of the turn:

    K6:  f_hat_t = g_t + C6 * 1[e_t > 0]      (C6 = 1.30, the mean over the 85 seen carried turns);   session f_hat = sum over positions 2 to 6.

Zero model calls: two integers per turn from the session's own tool log. The 90% interval of a session is f_hat * exp(+-Z90 * S_SESSION).

Judged on three new batches (the stored fresh runs are the truth): G1 and G2 (confirm3, two new partitions of four sessions) and H (spread20:
three sessions that share modules and one that shares none). Comparators K0, K2, K4, E10 (gated) and E0h (reported) are round 21's.

    python -m bench.optimizer_lab.baseline_estimate_r23 partitions
    python -m bench.optimizer_lab.baseline_estimate_r23 extract --batch G1 --runmap RUNMAP.json --workspace WORKSPACE --out results/baseline-estimate-r23-runs.json
    python -m bench.optimizer_lab.baseline_estimate_r23 score --out results/baseline-estimate-r23.json

`extract` reads local transcripts (never printed or written) and keeps counts only (round 22's extraction); `score` reads the stored rows
(`results/baseline-estimate-r23-runs.json` plus the fresh rows of rounds 13 and 20, and the rows of rounds 13, 15, 16, 20 for the prior).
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
from bench.optimizer_lab.baseline_estimate_r11 import summarize_abs

RES = r22.RES
CONFIRM3 = r22.CONFIRM3
SPREAD20 = r22.SPREAD20
RUNS_FILE = "baseline-estimate-r23-runs.json"

# --- frozen constants (addendum X) ----------------------------------------------------------------------------
SEED = 23023
C6 = 1.30                          # mean avoided calls over the 85 seen carried turns, rounded
S_SESSION = 0.10                   # leave-one-batch-out rms of log(f / f_hat) over the 28 seen sessions was 0.092, rounded up
Z90 = 1.645
MODEL = r22.MODEL
P1_LIMITS = r22.P1_LIMITS          # (0.10, 0.20)
P1G_LIMITS = r22.P1G_LIMITS        # (0.15, 0.30)
P2_BASE = r22.P2_BASE
SAVE_PRINT = 0.15
SAVE_HIGH = 0.25
FALSE_MAX = 0.10
DETECT_MIN = 0.60
MIN_CASES = 10
COVER_MIN = 0.85
HALF_WIDTH_MAX = 0.25
P6_LIMITS = r22.P6_LIMITS
D1_RANGE = (1.0, 1.6)              # mean avoided calls over the carried turns
D2_MIN = 0.4                       # correlation of 1[e > 0] with avoided calls
D3_RANGE = (-0.6, 0.6)             # mean avoided calls over the turns without a carried edit
GATED = ("K0", "K2", "K4", "E10")  # P5; E0h is reported, not gated
SPEND_CAP = 20.0
BATCHES = ("G1", "G2", "H")
G_BATCHES = ("G1", "G2")
BASE = {"G1": "A", "G2": "A", "H": "D"}              # the batch whose fresh rows are the truth
FIXTURE_OF = {"G1": "confirm3", "G2": "confirm3", "H": "spread20"}
LABELS = {"G1": ("g1a", "g1b", "g1c", "g1d"), "G2": ("g2a", "g2b", "g2c", "g2d"), "H": ("h1", "h2", "h3", "h4")}
SEED_G = {"G1": 20270001, "G2": 20271001}
SEED_H = 20272001
MODULES = ("ipaddress", "statistics", "calendar", "difflib", "fractions", "ntpath")
H_SESSIONS = {"h1": [f"ipaddress_{x}" for x in "abc"] + [f"statistics_{x}" for x in "abc"],
              "h2": [f"calendar_{x}" for x in "abc"] + [f"difflib_{x}" for x in "abc"],
              "h3": [f"fractions_{x}" for x in "abc"] + [f"ntpath_{x}" for x in "abc"],
              "h4": [f"{m}_d" for m in MODULES]}


# --- the partitions -------------------------------------------------------------------------------------------
def partitions_g() -> dict[str, dict[str, list[str]]]:
    tasks = r22.confirm3_tasks()
    earlier = r22.earlier_confirm3(tasks) + [list(p.values()) for p in r22.partitions_e().values()]
    out = {}
    for b in G_BATCHES:
        seed = r22.find_seed_e(tasks, earlier, SEED_G[b])
        parts = r13.partition(sorted(tasks), seed)
        out[b] = {label: p for label, p in zip(LABELS[b], parts)}
        earlier = earlier + [parts]
    return out


def partition_h(seed: int = SEED_H) -> dict[str, list[str]]:
    rng = random.Random(seed)
    out = {}
    for label in LABELS["H"]:
        order = list(H_SESSIONS[label])
        rng.shuffle(order)
        out[label] = order
    return out


def expected_partitions() -> dict[str, dict[str, list[str]]]:
    return partitions_g() | {"H": partition_h()}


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


# --- the estimator --------------------------------------------------------------------------------------------
def k6(k: np.ndarray, e: np.ndarray, c: float = C6) -> np.ndarray:
    return np.asarray(k, dtype=float) + c * (np.asarray(e, dtype=float) > 0)


def session_records(rows: list[dict], c: float = C6) -> list[dict]:
    """One record per session of the batch: judged task-turns (positions 2 to 6), K6 and the truth in calls and priced."""
    tc = r21.truth_calls(rows)
    sess = r13.session_rows(rows)
    out = []
    for s in sorted(sess):
        judged = [r for r in sess[s] if r["pos"] >= 2]
        k = np.array([float(r["k"]) for r in judged])
        e = np.array([float(r["carried"]) for r in judged])
        truth_t = np.array([tc[r["task"]] for r in judged])
        f_hat = k6(k, e, c)
        rec = {"session": s, "tasks": [r["task"] for r in judged], "k": k, "e": e, "truth_t": truth_t, "f_hat": f_hat,
               "error": float(f_hat.sum() / truth_t.sum() - 1), "k0_error": float(k.sum() / truth_t.sum() - 1)}
        if c == C6:
            rec["priced"] = r22._priced_k5(judged, f_hat, r13.launch_of(sess[s][0]), rows)
        out.append(rec)
    return out


def task_level(recs: list[dict]) -> dict:
    k = np.concatenate([r["k"] for r in recs])
    ind = (np.concatenate([r["e"] for r in recs]) > 0).astype(float)
    f = np.concatenate([r["truth_t"] for r in recs])
    f_hat = k + C6 * ind
    err = f_hat / f - 1
    true_save = 1.0 - k / f
    printed = C6 * ind / (k + C6 * ind)
    low = true_save < SAVE_PRINT
    high = true_save >= SAVE_HIGH
    avoided = f - k
    corr = float(np.corrcoef(ind, avoided)[0, 1]) if np.std(ind) > 0 and np.std(avoided) > 0 else None
    return {"errors": err, "n": int(len(k)), "n_low": int(low.sum()), "n_high": int(high.sum()),
            "false_share": float(np.mean(printed[low] >= SAVE_PRINT)) if low.sum() else None,
            "detect_share": float(np.mean(printed[high] >= SAVE_PRINT)) if high.sum() else None,
            "n_carried": int(ind.sum()), "n_other": int((1 - ind).sum()),
            "d1_mean": float(avoided[ind > 0].mean()) if ind.sum() else None,
            "d3_mean": float(avoided[ind == 0].mean()) if (1 - ind).sum() else None,
            "d2_corr": corr}


# --- scoring --------------------------------------------------------------------------------------------------
def _stats(errs) -> dict:
    return summarize_abs(errs)


def _in(x, rng_) -> bool:
    return bool(x is not None and rng_[0] <= x <= rng_[1])


def _comparators(comp_by_batch: dict[str, list[dict]], batches: tuple[str, ...]) -> dict[str, dict]:
    return {e: _stats([float(c["est"][e].sum() / c["truth_t"].sum() - 1) for b in batches for c in comp_by_batch[b]])
            for e in ("K0", "K2", "K4", "E10", "E0h")}


def judge(recs_by_batch: dict[str, list[dict]], comp_by_batch: dict[str, list[dict]], aa: tuple[float, float], m0: dict[str, dict]) -> dict:
    """The gates of addendum X on the pooled records."""
    recs = [r for b in BATCHES for r in recs_by_batch[b]]
    g_recs = [r for b in G_BATCHES for r in recs_by_batch[b]]
    h_recs = recs_by_batch["H"]
    p1_stats = _stats([r["error"] for r in recs])
    p1 = p1_stats["median"] <= P1_LIMITS[0] and p1_stats["p90"] <= P1_LIMITS[1]
    gg, gh = _stats([r["error"] for r in g_recs]), _stats([r["error"] for r in h_recs])
    p1g = all(s["median"] <= P1G_LIMITS[0] and s["p90"] <= P1G_LIMITS[1] for s in (gg, gh))
    tl = task_level(recs)
    task_stats = _stats(tl["errors"])
    lim2 = (max(P2_BASE[0], aa[0]), max(P2_BASE[1], aa[1]))
    p2 = task_stats["median"] <= lim2[0] and task_stats["p90"] <= lim2[1]
    p3_false = bool(tl["n_low"] >= MIN_CASES and tl["false_share"] is not None and tl["false_share"] <= FALSE_MAX)
    p3_detect = bool(tl["n_high"] >= MIN_CASES and tl["detect_share"] is not None and tl["detect_share"] >= DETECT_MIN)
    p3 = p3_false and p3_detect
    cover = float(np.mean([abs(np.log(r["f_hat"].sum() / r["truth_t"].sum())) <= Z90 * S_SESSION for r in recs]))
    half = float(np.exp(Z90 * S_SESSION) - 1.0)
    p4 = cover >= COVER_MIN and half <= HALF_WIDTH_MAX
    comp = _comparators(comp_by_batch, BATCHES)
    p5_beats = {e: bool(p1_stats["median"] < comp[e]["median"]) for e in GATED}
    p5 = all(p5_beats.values())
    priced = {q: _stats([r["priced"][q] for r in recs]) for q in ("total", "usd")}
    p6 = all(priced[q]["median"] <= P6_LIMITS[q][0] and priced[q]["p90"] <= P6_LIMITS[q][1] for q in priced)
    d1, d2, d3 = _in(tl["d1_mean"], D1_RANGE), bool(tl["d2_corr"] is not None and tl["d2_corr"] >= D2_MIN), _in(tl["d3_mean"], D3_RANGE)
    # the CANDIDATE reading: G alone (G1 and G2 pooled)
    tl_g = task_level(g_recs)
    g_p1 = _stats([r["error"] for r in g_recs])
    g_p1_ok = g_p1["median"] <= P1_LIMITS[0] and g_p1["p90"] <= P1_LIMITS[1]
    g_p3 = bool(tl_g["n_low"] >= MIN_CASES and tl_g["false_share"] is not None and tl_g["false_share"] <= FALSE_MAX
                and tl_g["n_high"] >= MIN_CASES and tl_g["detect_share"] is not None and tl_g["detect_share"] >= DETECT_MIN)
    g_comp = _comparators(comp_by_batch, G_BATCHES)
    g_p5 = all(g_p1["median"] < g_comp[e]["median"] for e in GATED)
    g_priced = {q: _stats([r["priced"][q] for r in g_recs]) for q in ("total", "usd")}
    g_p6 = all(g_priced[q]["median"] <= P6_LIMITS[q][0] and g_priced[q]["p90"] <= P6_LIMITS[q][1] for q in g_priced)
    g_d1 = _in(tl_g["d1_mean"], D1_RANGE)
    valid = all(m0[b]["all_ok"] for b in BATCHES)
    supported = p1 and p1g and p2 and p3 and p4 and p5 and p6 and d1 and d2 and d3
    candidate = g_p1_ok and g_p3 and g_p5 and g_p6 and g_d1
    verdict = "NOT INFORMATIVE" if not valid else ("SUPPORTED" if supported else ("CANDIDATE" if candidate else "NOT SUPPORTED"))
    return {
        "valid": bool(valid), "verdict": verdict,
        "P1": {"stats": p1_stats, "limits": list(P1_LIMITS), "passes": bool(p1)},
        "P1g": {"G": gg, "H": gh, "limits": list(P1G_LIMITS), "passes": bool(p1g)},
        "P2": {"stats": task_stats, "limits": [lim2[0], lim2[1]], "aa": list(aa), "passes": bool(p2)},
        "P3": {"n_low": tl["n_low"], "false_share": tl["false_share"], "n_high": tl["n_high"], "detect_share": tl["detect_share"],
               "passes": bool(p3), "false_passes": bool(p3_false), "detect_passes": bool(p3_detect)},
        "P4": {"coverage": cover, "n_sessions": len(recs), "half_width": half, "passes": bool(p4)},
        "P5": {"comparators": comp, "beats": p5_beats, "passes": bool(p5), "gated": list(GATED),
               "E0h_reported": {"median": comp["E0h"]["median"], "k6_below": bool(p1_stats["median"] < comp["E0h"]["median"])}},
        "P6": {"priced": priced, "limits": {q: list(v) for q, v in P6_LIMITS.items()}, "passes": bool(p6)},
        "D1": {"mean": tl["d1_mean"], "n": tl["n_carried"], "range": list(D1_RANGE), "passes": d1},
        "D2": {"corr": tl["d2_corr"], "min": D2_MIN, "passes": d2},
        "D3": {"mean": tl["d3_mean"], "n": tl["n_other"], "range": list(D3_RANGE), "passes": d3},
        "candidate_reading_G": {"P1": g_p1, "P1_passes": bool(g_p1_ok), "P3_passes": g_p3, "P5_passes": bool(g_p5), "P6": g_priced,
                                "P6_passes": bool(g_p6), "D1_mean": tl_g["d1_mean"], "D1_passes": g_d1, "candidate": bool(candidate)},
    }


def descriptive(recs_by_batch: dict[str, list[dict]], rows_by_batch: dict[str, list[dict]]) -> dict:
    """Not gated: per-session table, signed errors, K0 errors, the carried-turn share by position, avoided calls by turn kind."""
    out = {"sessions": {}, "signed_median": {}, "carried_by_position": {}, "avoided_by_kind": {}}
    for b in BATCHES:
        for r in recs_by_batch[b]:
            out["sessions"][r["session"]] = {"batch": b, "calls_grouped": float(r["k"].sum()), "carried_turns": float((r["e"] > 0).sum()),
                                             "f_hat": float(r["f_hat"].sum()), "truth": float(r["truth_t"].sum()),
                                             "k6_error": r["error"], "k0_error": r["k0_error"]}
        out["signed_median"][b] = {"K6": float(np.median([r["error"] for r in recs_by_batch[b]])),
                                   "K0": float(np.median([r["k0_error"] for r in recs_by_batch[b]]))}
        gr = [r for r in rows_by_batch[b] if r["kind"] == "grouped"]
        out["carried_by_position"][b] = {str(p): float(np.mean([r["carried"] for r in gr if r["pos"] == p])) for p in range(1, 7)}
        tc = r21.truth_calls(rows_by_batch[b])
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
        out["avoided_by_kind"][b] = {k: {"n": len(v), "mean": float(np.mean(v)) if v else None} for k, v in kinds.items()}
    return out


def seen_turns(res_dir: Path = RES) -> list[dict]:
    """The 140 task-turns at positions 2 to 6 of the 28 seen sessions (A to D from the stored flow counts, E1, E2, F from the round-22 rows)."""
    batches = r21.load_batches(res_dir)
    tc = {b: r21.truth_calls(batches[b]) for b in "ABCD"}
    turns = []
    for f in json.loads((res_dir / r22.FLOW_FILE).read_text())["rows"]:
        if f["pos"] >= 2:
            turns.append({"batch": f["batch"], "session": f["session"], "pos": f["pos"], "k": float(f["k"]), "e": float(f["carried"]),
                          "rf": float(f["read_files"]), "ef": float(f["edit_files"]), "avoided": float(tc[f["batch"]][f["task"]]) - float(f["k"])})
    for b, rows in r22.load(res_dir).items():
        t = r21.truth_calls(rows)
        for r in rows:
            if r["kind"] == "grouped" and r["pos"] >= 2:
                turns.append({"batch": b, "session": r["session"], "pos": r["pos"], "k": float(r["k"]), "e": float(r["carried"]),
                              "rf": float(r["read_files"]), "ef": float(r["edit_files"]), "avoided": float(t[r["task"]]) - float(r["k"])})
    return turns


def development(res_dir: Path = RES) -> dict:
    """The development facts of addendum X, recomputed from the stored rows (the 140 task-turns of the 28 seen sessions, positions 2 to 6)."""
    turns = seen_turns(res_dir)
    carried = [t["avoided"] for t in turns if t["e"] > 0]
    c6 = float(np.mean(carried))
    by_session: dict[tuple[str, str], list[dict]] = {}
    for t in turns:
        by_session.setdefault((t["batch"], t["session"]), []).append(t)

    def err(c: float, keys) -> list[float]:
        return [sum(t["k"] + c * (t["e"] > 0) for t in by_session[k]) / sum(t["k"] + t["avoided"] for t in by_session[k]) - 1 for k in keys]

    in_sample = err(c6, sorted(by_session))
    k0 = [sum(t["k"] for t in by_session[k]) / sum(t["k"] + t["avoided"] for t in by_session[k]) - 1 for k in sorted(by_session)]
    loo_c, loo_logs = {}, []
    for b in sorted({t["batch"] for t in turns}):
        cc = float(np.mean([t["avoided"] for t in turns if t["e"] > 0 and t["batch"] != b]))
        loo_c[b] = cc
        loo_logs += [float(np.log(1.0 / (1.0 + x))) for x in err(cc, [k for k in sorted(by_session) if k[0] == b])]
    fixture = {"confirm3": ("A", "B", "C", "E1", "E2"), "spread20": ("D", "F")}
    return {"n_turns": len(turns), "n_sessions": len(by_session),
            "carried_turns": _kind(carried),
            "carried_turns_by_fixture": {fx: _kind([t["avoided"] for t in turns if t["e"] > 0 and t["batch"] in bs]) for fx, bs in fixture.items()},
            "max_carried_files_in_a_turn": float(max(t["e"] for t in turns)),
            "read_and_edit_turns": _kind([t["avoided"] for t in turns if t["e"] == 0 and t["rf"] > 0 and t["ef"] > 0]),
            "no_file_operation_turns": _kind([t["avoided"] for t in turns if t["e"] == 0 and t["rf"] == 0 and t["ef"] == 0]),
            "read_only_turns": _kind([t["avoided"] for t in turns if t["e"] == 0 and t["rf"] > 0 and t["ef"] == 0]),
            "leave_one_batch_out_c": {b: float(v) for b, v in loo_c.items()}, "leave_one_batch_out_rms_log": float(np.sqrt(np.mean(np.square(loo_logs)))),
            "in_sample_session_error": _stats(in_sample), "k0_session_error": _stats(k0)}


def _kind(x: list[float]) -> dict:
    return {"n": len(x), "mean": float(np.mean(x)) if x else None, "sd": float(np.std(x, ddof=1)) if len(x) > 1 else None}


def score(prior_art: dict, res_dir: Path = RES) -> dict:
    rows_by_batch = load(res_dir)
    expected = expected_partitions()
    seen = r21.load_batches(res_dir)
    draws = r21.outside_draws(prior_art) | r21.fixture_draws(seen)
    rng = np.random.default_rng(SEED)
    m0 = {b: r22.m0_batch(rows_by_batch[b], expected[b]) for b in BATCHES}
    head = {"label": "round 23 (addendum X): the carried-turn call-count estimator K6 scored once on new grouped sessions (G1, G2, H); the stored fresh runs are the truth",
            "partitions": expected, "m0": m0}
    if not all(v["complete"] for v in m0.values()):
        return head | {"verdict": "NOT INFORMATIVE", "gates": {"valid": False}, "note": "a batch is incomplete: no estimator was scored"}
    recs_by_batch = {b: session_records(rows_by_batch[b]) for b in BATCHES}
    comp_by_batch = {b: r21.session_cases(rows_by_batch[b], r21.prior_of(draws, FIXTURE_OF[b]), rng, priced=False) for b in BATCHES}
    aa = tuple(float(np.mean(x)) for x in zip(*(r21.aa_floor(seen[b]) for b in ("A", "D"))))
    j = judge(recs_by_batch, comp_by_batch, aa, m0)
    return head | {
        "constants": {"seed": SEED, "c6": C6, "s_session": S_SESSION, "z90": Z90, "p1_limits": list(P1_LIMITS),
                      "p1g_limits": list(P1G_LIMITS), "p2_base": list(P2_BASE), "save_print": SAVE_PRINT, "save_high": SAVE_HIGH,
                      "false_max": FALSE_MAX, "detect_min": DETECT_MIN, "min_cases": MIN_CASES, "cover_min": COVER_MIN,
                      "half_width_max": HALF_WIDTH_MAX, "p6_limits": {q: list(v) for q, v in P6_LIMITS.items()},
                      "d1_range": list(D1_RANGE), "d2_min": D2_MIN, "d3_range": list(D3_RANGE), "gated_comparators": list(GATED),
                      "spend_cap_usd": SPEND_CAP},
        "gates": j, "descriptive": descriptive(recs_by_batch, rows_by_batch), "verdict": j["verdict"],
    }


# --- command line ---------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("partitions")
    sub.add_parser("development")
    e = sub.add_parser("extract")
    e.add_argument("--batch", required=True, choices=BATCHES)
    e.add_argument("--runmap", required=True)
    e.add_argument("--workspace", required=True)
    e.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "partitions":
        print(json.dumps(expected_partitions(), indent=1))
    elif a.cmd == "development":
        print(json.dumps(development(), indent=1, sort_keys=True))
    elif a.cmd == "extract":
        fixture = CONFIRM3 if FIXTURE_OF[a.batch] == "confirm3" else SPREAD20
        rows = r22.extract(json.loads(Path(a.runmap).read_text()), Path(a.workspace), fixture, a.batch)
        out = Path(a.out)
        payload = json.loads(out.read_text()) if out.exists() else {
            "label": "round 23 (addendum X): grouped task-turns of the new sessions, aggregates per run with the carried-edit count; no text",
            "model": MODEL, "batches": {}}
        payload["batches"][a.batch] = {"fixture": FIXTURE_OF[a.batch], "rows": rows}
        out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
        print(a.batch, len(rows), "rows")
    else:
        result = score(json.loads((RES / "prior-art-call-count.json").read_text()))
        Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True, default=float) + "\n")
        print(json.dumps({"verdict": result["verdict"], "valid": result["gates"]["valid"]}))


if __name__ == "__main__":
    main()
