"""Round 33, the corrected re-run of round 32: confirmation of candidate F (dollars) and candidate C (calls) on fixture `pkgs32` (registered in
the diary on 2026-12-12, round 33 entry, before any code or run; round 32 was invalid and never scored).

Calls: candidate C (`cycle3_c_r30`) with s0 = 0.320874 and V_R = 0.023220. Dollars: candidate F (`cycle6_f_r31`) exactly as free-tested: bias and
spread calibrated on `pkgs30` only (b = +0.165, V_S = 0.0087, n_cal = 12), C's call count. One solo run per task (label f1): the truth F is the
sum over the judged tasks (positions 2 to 6) of the task's solo run. Gate GA per currency: at least 8 sessions in at least 4 packages, coverage at
least 85%, median half-width at most 20 points (calls) and 15 (dollars), on a valid batch. Validity as round 32 for one solo run per task (the
launch clause on ctx1 and cw1 only), at most 3 of 40 judged turns and 3 of 48 solo runs unaccepted. Descriptive only: the measured saving per
session in the three currencies.

    python -m bench.optimizer_lab.confirm_r33 extract --runmap RUNMAP.json --workspace WORKSPACE --out results/confirm-r33-runs.json
    python -m bench.optimizer_lab.confirm_r33 score --out results/confirm-r33.json

`extract` reads local transcripts (never printed or written) and keeps counts only; `score` reads the stored rows, zero model calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import confirm_r30 as c30
from bench.optimizer_lab import cycle3_c_r30 as c3
from bench.optimizer_lab import cycle6_f_r31 as c6
from bench.optimizer_lab import live_r33 as l33

RES = r22.RES
RUNS_FILE = "confirm-r33-runs.json"
FAMILY = "pkgs32"
MODEL = l33.MODEL
S0, V_R = 0.320874, 0.023220             # candidate C, calls (frozen)
F_BIAS_USD, F_VS_USD, F_NCAL = 0.165, 0.0087, 12    # candidate F as free-tested (rounded, checked against the stored family)
COVERAGE_MIN = 0.85
LIMITS = {"calls": 20.0, "usd": 15.0}
MIN_SESSIONS, MIN_PACKAGES = 8, 4
MAX_UNACCEPTED_JUDGED, MAX_UNACCEPTED_SOLO = 3, 3
RERUN = l33.RERUN_SUFFIX


def package(task: str) -> str:
    return task.split("_")[0]


# --- extraction (local transcripts, counts only) ---------------------------------------------------------------
def solo_label(label: str) -> str:
    """The repetition a solo label stands for: f1r stands for f1."""
    return label[:-len(RERUN)] if label.endswith(RERUN) and label[:-len(RERUN)] in l33.SOLO_REPS else label


def session_name(label: str) -> str:
    """The session a label stands for: q1ar stands for q1a."""
    parts = l33.partitions()
    return label[:-len(RERUN)] if label.endswith(RERUN) and label[:-len(RERUN)] in parts else label


def extract_fresh(runmap: dict, workspace: Path) -> list[dict]:
    from bench.optimizer_lab import session_tokens as st
    rows = []
    for r in sorted(runmap["fresh"], key=lambda x: (x["task"], x["label"])):
        calls = [r13.call_dict(c) for c in st.load(r["transcript"], main_only=False)]
        accepted, _ = l33.check(workspace, r["task"], r["label"])
        rows.append({"kind": "fresh", "batch": "F", "task": r["task"], "label": solo_label(r["label"]), "folder_label": r["label"], "session": None,
                     "pos": None, "accepted": bool(accepted), "continues": int(r.get("continues", 0))} | r13.task_row(calls))
    return rows


def extract_sessions(runmap: dict, workspace: Path) -> list[dict]:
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
            accepted, _ = l33.check(workspace, t, label)
            rows.append({"kind": "grouped", "batch": "S", "task": t, "label": f"session-{label}", "session": session_name(label), "pos": pos,
                         "accepted": bool(accepted), "continues": int((s.get("continues") or {}).get(t, 0))}
                        | r13.task_row([r13.call_dict(c) for c in parts[t]], prev) | r22.flow_fields(ops[pos - 1], carried[pos - 1]))
            prev = rows[-1]["ctx_last"]
    return rows


# --- data ------------------------------------------------------------------------------------------------------
def resolve(rows: list[dict]) -> list[dict]:
    """A re-run stands for its original: drop an original solo run (task, label) that has a re-run, and an original session that has one."""
    fresh = [r for r in rows if r["kind"] == "fresh"]
    rerun_solo = {(r["task"], r["label"]) for r in fresh if r["folder_label"] != r["label"]}
    keep_fresh = [r for r in fresh if r["folder_label"] != r["label"] or (r["task"], r["label"]) not in rerun_solo]
    grouped = [r for r in rows if r["kind"] == "grouped"]
    rerun_sess = {r["session"] for r in grouped if r["label"] != f"session-{r['session']}"}
    keep_grouped = [r for r in grouped if r["label"] != f"session-{r['session']}" or r["session"] not in rerun_sess]
    return keep_fresh + keep_grouped


def load(res_dir: Path = RES) -> list[dict]:
    data = json.loads((res_dir / RUNS_FILE).read_text())
    return resolve([r for b in data["batches"].values() for r in b["rows"]])


# --- validity --------------------------------------------------------------------------------------------------
def m0(rows: list[dict]) -> dict:
    """Round 30's checks (`confirm_r30.m0`) with each task's one solo run standing for both of round 30's repetitions: every solo row gets a
    twin labelled f2, so round 30's completeness check (labels f1 and f2 per task, twice as many solo rows as tasks) holds exactly when every
    task has one run labelled f1, and the launch is judged against that run. The launch is judged on ctx1 and cw1 only (ctx2 reported),
    unaccepted solo runs are counted once, and this round's limits apply."""
    fresh = [r for r in rows if r["kind"] == "fresh"]
    res = c30.m0(rows + [r | {"label": "f2"} for r in fresh], l33.partitions(), sorted(l33.tasks()))
    res["unaccepted_fresh"] = int(sum(not r["accepted"] for r in fresh))
    dev = res["launch_deviation_max"]
    res["launch_ok"] = bool(dev is not None and dev["ctx1"] <= r22.CTX1_TOL and dev["cw1"] <= r22.CW1_TOL)
    res["all_ok"] = bool(res["complete"] and res["fresh_complete"] and res["launch_ok"] and res["cache_identity"] and res["no_compaction"]
                         and res["unaccepted_judged"] <= MAX_UNACCEPTED_JUDGED and res["unaccepted_fresh"] <= MAX_UNACCEPTED_SOLO)
    return res


def visibility(rows: list[dict]) -> dict:
    judged = [r for r in rows if r["kind"] == "grouped" and r["pos"] >= 2]
    return {"judged_turns": len(judged), "with_carried": int(sum(r["carried"] > 0 for r in judged))}


# --- the frozen estimators and the gate ------------------------------------------------------------------------
def summary(out: list[dict]) -> dict:
    return {"rows": out, "n_sessions": len(out), "n_packages": len({r["package"] for r in out}), "inside": int(sum(r["inside"] for r in out)),
            "coverage": float(np.mean([r["inside"] for r in out])), "median_half_width": float(np.median([r["half_width"] for r in out])),
            "median_abs_point_error": float(np.median([abs(r["point_pct"] - r["truth_pct"]) for r in out])),
            "coverage_by_package": {p: float(np.mean([r["inside"] for r in out if r["package"] == p])) for p in sorted({r["package"] for r in out})}}


def score_calls(sessions: list[dict], s0: float = S0, v_r: float = V_R) -> dict:
    out = []
    for s in sessions:
        est = c3.estimate(s["n_j"], s["h"]["calls"], s["f_replay"]["calls"], s0, v_r)
        point, lo, hi = c3.saving_range(s["g"]["calls"], est["f_c"], est["v_c"])
        truth = 100.0 * (1.0 - s["g"]["calls"] / s["f"]["calls"])
        out.append({"session": s["session"], "package": s["package"], "truth_pct": truth, "point_pct": point, "low_pct": lo, "high_pct": hi,
                    "inside": bool(lo <= truth <= hi), "half_width": max(point - lo, hi - point)})
    return summary(out)


def f_calibration() -> dict:
    """Candidate F's calibration on `pkgs30`, checked against the registered (rounded) values."""
    cal = c6.calibrate(c6.inputs("pkgs30", c30.load()))
    if (round(cal["b"]["usd"], 3), round(cal["v_s"]["usd"], 4), cal["n_cal"]) != (F_BIAS_USD, F_VS_USD, F_NCAL):
        raise ValueError("pkgs30 no longer gives F's registered calibration")
    return cal


def score_usd(test: list[dict], cal: dict) -> dict:
    res = c6.score(test, cal)["currencies"]["usd"]
    return summary([{k: r[k] for k in ("session", "package", "truth_pct", "point_pct", "low_pct", "high_pct", "inside", "half_width")}
                    for r in res["rows"]])


def gate(res: dict, valid: bool, currency: str) -> dict:
    enough = bool(res["n_sessions"] >= MIN_SESSIONS and res["n_packages"] >= MIN_PACKAGES)
    cover = bool(res["coverage"] >= COVERAGE_MIN)
    width = bool(res["median_half_width"] <= LIMITS[currency])
    return {"valid": valid, "enough_sessions": enough, "coverage_ok": cover, "width_ok": width, "go": bool(valid and enough and cover and width)}


def check_frozen() -> None:
    stored, logs = c3.collect()
    p = c3.params(stored, logs, "none")["calls"]
    if round(p["s0"], 6) != S0 or round(p["v_r"], 6) != V_R:
        raise ValueError("the stored sessions no longer give C's registered parameters")


def score(res_dir: Path = RES) -> dict:
    check_frozen()
    cal = f_calibration()
    rows = load(res_dir)
    validity = m0(rows)
    sessions = c3.batch_sessions(FAMILY, rows, package)
    calls = score_calls(sessions)
    usd = score_usd(c6.inputs(FAMILY, rows), cal)
    gates = {"calls": gate(calls, validity["all_ok"], "calls"), "usd": gate(usd, validity["all_ok"], "usd")}
    measured = {q: {s["session"]: 100.0 * (1.0 - s["g"][q] / s["f"][q]) for s in sessions} for q in ("calls", "total", "usd")}
    return {"label": "round 33 confirmation of F (dollars) and C (calls) (pkgs32, one solo run per task)", "m0": validity, "visibility": visibility(rows),
            "calls": calls, "usd": usd, "gate": gates, "verdict": {q: "GO" if g["go"] else "NO GO" for q, g in gates.items()} | {"valid": validity["all_ok"]},
            "descriptive": {"measured_saving_pct": measured},
            "constants": {"s0": S0, "v_r": V_R, "f_bias_usd": F_BIAS_USD, "f_vs_usd": F_VS_USD, "f_ncal": F_NCAL, "z": c3.Z, "coverage_min": COVERAGE_MIN,
                          "limits": LIMITS, "min_sessions": MIN_SESSIONS, "min_packages": MIN_PACKAGES, "model": MODEL, "cap_usd": l33.CAP_USD}}


def _write_batch(out: Path, batch: str, rows: list[dict]) -> None:
    data = json.loads(out.read_text()) if out.exists() else {"label": "round 33 confirmation (pkgs32)", "model": MODEL, "batches": {}}
    data["batches"][batch] = {"fixture": FAMILY, "rows": rows}
    out.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--runmap", required=True)
    e.add_argument("--workspace", required=True)
    e.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "extract":
        runmap = json.loads(Path(a.runmap).read_text())
        ws, out = Path(a.workspace), Path(a.out)
        if runmap.get("fresh"):
            _write_batch(out, "F", extract_fresh(runmap, ws))
        if runmap.get("sessions"):
            _write_batch(out, "S", extract_sessions(runmap, ws))
        print("rows written")
    else:
        res = score()
        Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n")
        print(json.dumps(res["verdict"]))


if __name__ == "__main__":
    main()
