"""Round 30, confirmation of candidate B on four new packages (fixture `pkgs30`; registered 2026-12-12, amended before the first full run).

Candidate B is `cycle2_b_r30`, unchanged: for a session with measured cost g (judged turns, positions 2 and 3) and the replayed no-Carpool estimate fhat (K6
call count with C6 = 1.30, launch identity, pricing: the chain of rounds 13 to 25), the range for the saving 1 - g / f is
[1 - g (1 + e) / fhat, 1 - g (1 - e) / fhat]. e is frozen: the 90th percentile of |fhat / f - 1| over the 24 stored sessions, per currency. Truth: f is the
sum of the mean of the two solo runs of the session's judged tasks. Twelve sessions of six tasks in four packages (three orders per package), 48 solo runs
(two per task); judged turns are positions 2 to 6. Zero model calls in the scoring.

    python -m bench.optimizer_lab.confirm_r30 extract --runmap RUNMAP.json --workspace WORKSPACE --out results/confirm-r30-runs.json
    python -m bench.optimizer_lab.confirm_r30 score --out results/confirm-r30.json

`extract` reads local transcripts (never printed or written) and keeps counts only (the solo repetitions f1 and f2 are batches F1 and F2, the sessions
batch S); `score` reads the stored rows. Gate GA per currency: at least 8 sessions in at least 4 packages, coverage at least 85%, median half-width at most
15 (dollars), 25 (total tokens), 20 (calls) points.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import baseline_estimate_r24 as r24
from bench.optimizer_lab import baseline_estimate_r25 as r25
from bench.optimizer_lab import cycle2_b_r30 as c2
from bench.optimizer_lab import live_r30 as l30

RES = r22.RES
RUNS_FILE = "confirm-r30-runs.json"
FRESH_BATCHES = ("F1", "F2")
FRESH_LABEL = {"F1": "f1", "F2": "f2"}
SESSION_BATCH = "S"
RERUN_BATCH = "R"                        # re-run sessions (labels p1ar ...): they stand for the first-batch session of the same name
MODEL = l30.MODEL
CURRENCIES = c2.CURRENCIES
LIMITS = c2.LIMITS                       # 15 dollars, 25 total tokens, 20 calls
COVERAGE_MIN = 0.85
MIN_SESSIONS, MIN_PACKAGES = 8, 4
E_REGISTERED = {"calls": 0.1931, "total": 0.2083, "usd": 0.1245}     # the frozen 90th percentiles, registered to four decimals
MAX_UNACCEPTED = 3                       # of the 60 judged turns, and of the 48 solo runs
CONTINUITY_MIN = r24.CONTINUITY_MIN
N_TASKS, N_POS = 24, 6


def package_of(task: str, fixture: Path = l30.FIXTURE) -> str:
    return l30.tasks(fixture)[task]["package"]


# --- extraction (local transcripts, counts only) ---------------------------------------------------------------
def extract_fresh(runmap: dict, workspace: Path, batch: str) -> list[dict]:
    """The solo runs of one repetition (batch F1: label f1, F2: label f2) as rows: runmap["fresh"] = [{"task", "label", "transcript", "continues"?}]."""
    from bench.optimizer_lab import session_tokens as st
    rows = []
    for r in sorted((x for x in runmap["fresh"] if x["label"] == FRESH_LABEL[batch]), key=lambda x: (x["task"], x["label"])):
        calls = [r13.call_dict(c) for c in st.load(r["transcript"], main_only=False)]
        accepted, _ = l30.check(workspace, r["task"], r["label"])
        rows.append({"kind": "fresh", "batch": batch, "task": r["task"], "label": r["label"], "session": None, "pos": None,
                     "accepted": bool(accepted), "continues": int(r.get("continues", 0))} | r13.task_row(calls))
    return rows


def is_rerun(label: str, partitions: dict | None = None) -> bool:
    """True for the label of a re-run (p1ar, or p1as for a second attempt), false for a first-batch session (p1a)."""
    parts = partitions if partitions is not None else l30.partitions()
    return bool(label.endswith(l30.RERUN_SUFFIXES) and label[:-1] in parts)


def extract(runmap: dict, workspace: Path, batch: str = SESSION_BATCH) -> list[dict]:
    """Grouped task-turns with the carried-edit count (round 22's extraction; the acceptance check is `live_r30.check`). Batch S takes the first-batch
    sessions, batch R the re-runs; a re-run's rows carry the session name of the one it replaces and the folder label of the re-run."""
    rows = []
    parts_of = l30.partitions()
    for label, s in sorted(runmap["sessions"].items()):
        if is_rerun(label, parts_of) != (batch == RERUN_BATCH):
            continue
        name = label[:-1] if batch == RERUN_BATCH else label
        order, parts = r22.session_parts(s, label)
        for t in order:
            if not parts[t]:
                raise ValueError(f"no calls for task {t} in session {label}")
        ops = [r22.turn_ops(parts[t]) for t in order]
        carried = r22.carried_by_turn(ops)
        prev = None
        for pos, t in enumerate(order, 1):
            accepted, _ = l30.check(workspace, t, label)
            rows.append({"kind": "grouped", "batch": batch, "task": t, "label": f"session-{label}", "session": name, "pos": pos,
                         "accepted": bool(accepted), "continues": int((s.get("continues") or {}).get(t, 0))}
                        | r13.task_row([r13.call_dict(c) for c in parts[t]], prev) | r22.flow_fields(ops[pos - 1], carried[pos - 1]))
            prev = rows[-1]["ctx_last"]
    return rows


# --- data ------------------------------------------------------------------------------------------------------
def stored_batches(res_dir: Path = RES) -> dict[str, list[dict]]:
    return {b: v["rows"] for b, v in json.loads((res_dir / RUNS_FILE).read_text())["batches"].items()}


def replaced_sessions(res_dir: Path = RES) -> list[str]:
    """The first-batch sessions that a re-run replaces (not scored; their rows stay in the stored file)."""
    return sorted({r["session"] for r in stored_batches(res_dir).get(RERUN_BATCH, [])})


def load(res_dir: Path = RES) -> list[dict]:
    st = stored_batches(res_dir)
    gone = set(replaced_sessions(res_dir))
    return ([r for b in FRESH_BATCHES for r in st.get(b, [])] + [r for r in st.get(SESSION_BATCH, []) if r["session"] not in gone]
            + list(st.get(RERUN_BATCH, [])))


# --- validity (M0') ----------------------------------------------------------------------------------------------
def m0(rows: list[dict], expected: dict[str, list[str]] | None = None, task_names: list[str] | None = None) -> dict:
    """Both solo repetitions of the 24 tasks and the twelve sessions complete in the registered order, one model, launch comparable to the median of the
    same task's solo runs, cache identity, no compaction, and at most three judged turns and three solo runs unaccepted."""
    expected = expected or l30.partitions()
    names = sorted(task_names or l30.tasks())
    fresh = [r for r in rows if r["kind"] == "fresh"]
    per_task = {t: [r for r in fresh if r["task"] == t] for t in names}
    fresh_ok = bool(len(fresh) == 2 * len(names) and all(sorted(r["label"] for r in v) == ["f1", "f2"] for v in per_task.values())
                    and all(r["models"] == [MODEL] for r in fresh) and all(r["k"] >= 2 for r in fresh))
    gr = r22.grouped(rows)
    sessions = sorted({r["session"] for r in gr})
    complete = bool(sessions == sorted(expected)
                    and all([r["task"] for r in sorted((r for r in gr if r["session"] == s), key=lambda r: r["pos"])] == expected[s]
                            and sorted(r["pos"] for r in gr if r["session"] == s) == list(range(1, len(expected[s]) + 1)) for s in expected)
                    and len(gr) == sum(len(v) for v in expected.values()) and all(r["models"] == [MODEL] for r in gr) and all(r["k"] >= 2 for r in gr))
    c, cont, detail, ratios = False, False, None, None
    if complete and fresh_ok:
        detail = {"ctx1": [], "cw1": [], "ctx2": []}
        for r in (r for r in gr if r["pos"] == 1):
            same = per_task[r["task"]]
            for k in detail:
                detail[k].append(r[k] / float(np.median([x[k] for x in same])) - 1)
        c = bool(all(abs(x) <= r22.CTX1_TOL for x in detail["ctx1"]) and all(abs(x) <= r22.CW1_TOL for x in detail["cw1"])
                 and all(abs(x) <= r22.CTX2_TOL for x in detail["ctx2"]))
        ratios = [b["ctx1"] / a["ctx_last"] for rs in r13.session_rows(rows).values() for a, b in zip(rs, rs[1:])]
        cont = bool(min(ratios) >= CONTINUITY_MIN)
    d = bool(gr and all(r["gap_max"] <= r22.GAP_TOL for r in gr))
    unaccepted_judged = int(sum(not r["accepted"] for r in gr if r["pos"] >= 2))
    unaccepted_fresh = int(sum(not r["accepted"] for r in fresh))
    return {"complete": complete, "fresh_complete": fresh_ok, "launch_comparable": c, "cache_identity": d, "no_compaction": cont,
            "launch_deviation_max": {k: round(max(abs(x) for x in v), 6) for k, v in detail.items()} if detail else None,
            "continuity_min": round(min(ratios), 6) if ratios else None,
            "unaccepted_judged": unaccepted_judged, "unaccepted_fresh": unaccepted_fresh,
            "continues": int(sum(r["continues"] for r in rows)), "cache_miss_calls": int(sum(r["misses"] for r in gr)),
            "all_ok": bool(c and d and cont and unaccepted_judged <= MAX_UNACCEPTED and unaccepted_fresh <= MAX_UNACCEPTED)}


# --- the sessions and the frozen range ---------------------------------------------------------------------------------
def frozen_e() -> dict[str, float]:
    """The 90th percentile relative error of the 24 stored sessions (no family held out), checked against the registered four decimals."""
    stored = c2.collect()
    e = {c: c2.error_bound(stored, "new", c) for c in CURRENCIES}
    for c in CURRENCIES:
        if round(e[c], 4) != E_REGISTERED[c]:
            raise ValueError(f"the stored sessions give e = {e[c]:.4f} for {c}, the registration says {E_REGISTERED[c]}")
    return e


def sessions_of(rows: list[dict]) -> list[dict]:
    out = []
    for rec in r25.session_records(rows):
        s = c2._session("new", rec, rows)
        s["package"] = package_of(rec["tasks"][0])
        out.append(s)
    return out


def score_sessions(sessions: list[dict], e: dict[str, float]) -> dict:
    res = {}
    for c in CURRENCIES:
        inside, half, rows = [], [], []
        for s in sessions:
            lo, hi = c2.session_range(s["g"][c], s["fhat"][c], e[c])
            point = c2.saving(s["g"][c], s["fhat"][c])
            truth = c2.saving(s["g"][c], s["f"][c])
            inside.append(bool(lo <= truth <= hi))
            half.append(max(point - lo, hi - point))
            rows.append({"session": s["session"], "package": s["package"], "truth_pct": truth, "point_pct": point, "low_pct": lo, "high_pct": hi,
                         "inside": inside[-1], "point_error_pts": point - truth})
        by_pkg = {p: float(np.mean([i for i, s in zip(inside, sessions) if s["package"] == p])) for p in sorted({s["package"] for s in sessions})}
        res[c] = {"e": e[c], "coverage": float(np.mean(inside)), "inside": int(sum(inside)), "n_sessions": len(sessions),
                  "n_packages": len(by_pkg), "coverage_by_package": by_pkg, "median_half_width": float(np.median(half)),
                  "max_half_width": float(np.max(half)), "median_abs_point_error": float(np.median([abs(r["point_error_pts"]) for r in rows])),
                  "rows": rows}
    return res


def gate(res: dict, valid: bool) -> dict:
    out = {}
    for c, v in res.items():
        enough = bool(v["n_sessions"] >= MIN_SESSIONS and v["n_packages"] >= MIN_PACKAGES)
        cover = bool(v["coverage"] >= COVERAGE_MIN)
        width = bool(v["median_half_width"] <= LIMITS[c])
        out[c] = {"enough_sessions": enough, "coverage_ok": cover, "width_ok": width, "go": bool(valid and enough and cover and width)}
    return out


def verdict(g: dict, valid: bool) -> dict:
    return {"valid": valid, "closed": sorted(c for c, v in g.items() if v["go"]), "failed": sorted(c for c, v in g.items() if not v["go"])}


def score(res_dir: Path = RES) -> dict:
    rows = load(res_dir)
    validity = m0(rows)
    e = frozen_e()
    sessions = sessions_of(rows)
    scored = score_sessions(sessions, e)
    g = gate(scored, validity["all_ok"])
    return {"label": "round 30 confirmation of candidate B on four new packages (pkgs30)", "m0": validity, "currencies": scored, "gate": g,
            "replaced_sessions": replaced_sessions(res_dir),
            "verdict": verdict(g, validity["all_ok"]),
            "constants": {"c6": r25.C6, "e": e, "coverage_min": COVERAGE_MIN, "limits": LIMITS, "min_sessions": MIN_SESSIONS, "min_packages": MIN_PACKAGES,
                          "model": MODEL, "cap_usd": l30.CAP_USD, "max_unaccepted": MAX_UNACCEPTED}}


def _write_batch(out: Path, batch: str, fixture: str, rows: list[dict], spend: float | None = None) -> None:
    data = json.loads(out.read_text()) if out.exists() else {"label": "round 30 confirmation (pkgs30)", "model": MODEL, "batches": {}}
    data["batches"][batch] = {"fixture": fixture, "rows": rows}
    if spend is not None:
        data.setdefault("spend_usd", {})[batch] = round(spend, 4)
    out.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--runmap", required=True)
    e.add_argument("--workspace", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--spend-usd", type=float, default=None, help="cash spent by the stage whose runs are extracted (from the local ledger)")
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "extract":
        runmap = json.loads(Path(a.runmap).read_text())
        ws, out = Path(a.workspace), Path(a.out)
        for batch in FRESH_BATCHES:
            if any(x["label"] == FRESH_LABEL[batch] for x in runmap.get("fresh", [])):
                _write_batch(out, batch, "pkgs30", extract_fresh(runmap, ws, batch), a.spend_usd)
        if any(not is_rerun(k) for k in runmap.get("sessions", {})):
            _write_batch(out, SESSION_BATCH, "pkgs30", extract(runmap, ws), a.spend_usd)
        if any(is_rerun(k) for k in runmap.get("sessions", {})):
            _write_batch(out, RERUN_BATCH, "pkgs30", extract(runmap, ws, RERUN_BATCH), a.spend_usd)
        print("rows written")
    else:
        res = score()
        Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n")
        print(json.dumps(res["verdict"]))


if __name__ == "__main__":
    main()
