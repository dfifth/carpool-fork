"""Round 31, confirmation of candidate C on calls on four never-used packages (fixture `pkgs31`; registered in the diary at 2026-12-12 10:11:05 UTC).

Candidate C is `cycle3_c_r30`, unchanged, with its two parameters frozen from the 36 stored sessions: s0 = 0.320874 and V_R = 0.023220 (calls).
History per session: the f1 solo run of every task of its package outside its judged tasks, plus its first turn (m = 8). Truth: F is the sum
over the judged tasks (positions 2 to 6) of the mean calls of the task's two solo runs. Gate GA (calls): at least 8 sessions in at least 4
packages, coverage at least 85%, median half-width at most 20 points. Descriptive only (not gated): the ranges of C and D for total tokens and
dollars, and the measured saving per session.

    python -m bench.optimizer_lab.confirm_r31 extract --runmap RUNMAP.json --workspace WORKSPACE --out results/confirm-r31-runs.json
    python -m bench.optimizer_lab.confirm_r31 score --out results/confirm-r31.json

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
from bench.optimizer_lab import cycle4_d_r30 as c4
from bench.optimizer_lab import live_r31 as l31

RES = r22.RES
RUNS_FILE = "confirm-r31-runs.json"
FAMILY = "pkgs31"
MODEL = l31.MODEL
S0, V_R = 0.320874, 0.023220             # frozen at registration from the 36 stored sessions (calls)
COVERAGE_MIN = 0.85
LIMIT = 20.0                             # calls, points
MIN_SESSIONS, MIN_PACKAGES = 8, 4
MAX_UNACCEPTED_JUDGED, MAX_UNACCEPTED_SOLO = 3, 6
RERUN = l31.RERUN_SUFFIX


def package(task: str) -> str:
    return task.split("_")[0]


# --- extraction (local transcripts, counts only) ---------------------------------------------------------------
def solo_label(label: str) -> str:
    """The repetition a solo label stands for: f1r stands for f1."""
    return label[:-len(RERUN)] if label.endswith(RERUN) and label[:-len(RERUN)] in l31.SOLO_REPS else label


def session_name(label: str) -> str:
    """The session a label stands for: q1ar stands for q1a."""
    parts = l31.partitions()
    return label[:-len(RERUN)] if label.endswith(RERUN) and label[:-len(RERUN)] in parts else label


def extract_fresh(runmap: dict, workspace: Path) -> list[dict]:
    from bench.optimizer_lab import session_tokens as st
    rows = []
    for r in sorted(runmap["fresh"], key=lambda x: (x["task"], x["label"])):
        calls = [r13.call_dict(c) for c in st.load(r["transcript"], main_only=False)]
        accepted, _ = l31.check(workspace, r["task"], r["label"])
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
            accepted, _ = l31.check(workspace, t, label)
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
    """Round 30's checks on this fixture and plan, with this round's limits on unaccepted runs."""
    res = c30.m0(rows, l31.partitions(), sorted(l31.tasks()))
    res["all_ok"] = bool(res["complete"] and res["fresh_complete"] and res["launch_comparable"] and res["cache_identity"] and res["no_compaction"]
                         and res["unaccepted_judged"] <= MAX_UNACCEPTED_JUDGED and res["unaccepted_fresh"] <= MAX_UNACCEPTED_SOLO)
    return res


def visibility(rows: list[dict]) -> dict:
    """Descriptive: how many judged turns K6 could adjust (a nonzero carried count)."""
    judged = [r for r in rows if r["kind"] == "grouped" and r["pos"] >= 2]
    return {"judged_turns": len(judged), "with_carried": int(sum(r["carried"] > 0 for r in judged))}


# --- the frozen estimator and the gate -------------------------------------------------------------------------
def sessions_of(rows: list[dict]) -> list[dict]:
    return c3.batch_sessions(FAMILY, rows, package)


def score_calls(sessions: list[dict], s0: float = S0, v_r: float = V_R) -> dict:
    out = []
    for s in sessions:
        est = c3.estimate(s["n_j"], s["h"]["calls"], s["f_replay"]["calls"], s0, v_r)
        point, lo, hi = c3.saving_range(s["g"]["calls"], est["f_c"], est["v_c"])
        truth = 100.0 * (1.0 - s["g"]["calls"] / s["f"]["calls"])
        out.append({"session": s["session"], "package": s["package"], "history": len(s["h"]["calls"]), "truth_pct": truth, "point_pct": point,
                    "low_pct": lo, "high_pct": hi, "inside": bool(lo <= truth <= hi), "half_width": max(point - lo, hi - point), "w_level": est["w"]})
    return {"rows": out, "n_sessions": len(out), "n_packages": len({r["package"] for r in out}),
            "inside": int(sum(r["inside"] for r in out)), "coverage": float(np.mean([r["inside"] for r in out])),
            "median_half_width": float(np.median([r["half_width"] for r in out])),
            "coverage_by_package": {p: float(np.mean([r["inside"] for r in out if r["package"] == p])) for p in sorted({r["package"] for r in out})}}


def gate(res: dict, valid: bool) -> dict:
    enough = bool(res["n_sessions"] >= MIN_SESSIONS and res["n_packages"] >= MIN_PACKAGES)
    cover = bool(res["coverage"] >= COVERAGE_MIN)
    width = bool(res["median_half_width"] <= LIMIT)
    return {"valid": valid, "enough_sessions": enough, "coverage_ok": cover, "width_ok": width, "go": bool(valid and enough and cover and width)}


def descriptive(sessions: list[dict], rows: list[dict]) -> dict:
    """Not gated: C and D for total tokens and dollars (parameters from all 36 stored sessions), and the measured savings."""
    stored, logs = c3.collect()
    par = c3.params(stored, logs, "none")
    turns = {t["session"]: t for t in c4.batch_turns(FAMILY, rows)}
    stored_turns = {(t["family"], t["session"]): t for t in c4.collect_turns()}
    v_s = c4.structural_var({(s["family"], s["session"]): s for s in stored}, stored_turns, "none")
    out = {"measured_saving_pct": {}, "C": {}, "D": {}}
    for q in ("calls", "total", "usd"):
        out["measured_saving_pct"][q] = {s["session"]: 100.0 * (1.0 - s["g"][q] / s["f"][q]) for s in sessions}
    for q in ("total", "usd"):
        rc, rd = [], []
        for s in sessions:
            truth = 100.0 * (1.0 - s["g"][q] / s["f"][q])
            e = c3.estimate(s["n_j"], s["h"][q], s["f_replay"][q], par[q]["s0"], par[q]["v_r"])
            p, lo, hi = c3.saving_range(s["g"][q], e["f_c"], e["v_c"])
            rc.append({"inside": bool(lo <= truth <= hi), "half_width": max(p - lo, hi - p)})
            ec = c3.estimate(s["n_j"], s["h"]["calls"], s["f_replay"]["calls"], S0, V_R)
            d = c4.estimate(turns[s["session"]], ec["f_c"], ec["v_c"], v_s)[q]
            p, lo, hi = c3.saving_range(s["g"][q], d["f_d"], d["v_d"])
            rd.append({"inside": bool(lo <= truth <= hi), "half_width": max(p - lo, hi - p)})
        for name, rr in (("C", rc), ("D", rd)):
            out[name][q] = {"inside": int(sum(r["inside"] for r in rr)), "n": len(rr), "median_half_width": float(np.median([r["half_width"] for r in rr]))}
    return out


def check_frozen() -> None:
    stored, logs = c3.collect()
    p = c3.params(stored, logs, "none")["calls"]
    if round(p["s0"], 6) != S0 or round(p["v_r"], 6) != V_R:
        raise ValueError("the stored sessions no longer give the registered parameters")


def score(res_dir: Path = RES) -> dict:
    check_frozen()
    rows = load(res_dir)
    validity = m0(rows)
    sessions = sessions_of(rows)
    calls = score_calls(sessions)
    g = gate(calls, validity["all_ok"])
    return {"label": "round 31 confirmation of candidate C on calls (pkgs31)", "m0": validity, "visibility": visibility(rows), "calls": calls,
            "gate": g, "verdict": {"calls": "GO" if g["go"] else "NO GO", "valid": validity["all_ok"]},
            "descriptive": descriptive(sessions, rows),
            "constants": {"s0": S0, "v_r": V_R, "z": c3.Z, "nu0": c3.NU0, "coverage_min": COVERAGE_MIN, "limit": LIMIT, "min_sessions": MIN_SESSIONS,
                          "min_packages": MIN_PACKAGES, "model": MODEL, "cap_usd": l31.CAP_USD}}


def _write_batch(out: Path, batch: str, rows: list[dict], spend: float | None = None) -> None:
    data = json.loads(out.read_text()) if out.exists() else {"label": "round 31 confirmation (pkgs31)", "model": MODEL, "batches": {}}
    data["batches"][batch] = {"fixture": FAMILY, "rows": rows}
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
