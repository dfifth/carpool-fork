"""Round 25, after the scoring run: descriptive diagnostics of why the batch was NOT INFORMATIVE and what the 72 stored runs say about the call saving in
whole real packages. Nothing here was registered, gated or used to change an estimator; the registered result is baseline-estimate-r25.json (NOT
INFORMATIVE). Everything is recomputed from the committed rows. The questions were chosen after the result, so the numbers are leads for a new sealed
test, not results.

    python -m bench.optimizer_lab.baseline_estimate_r25_posthoc --out results/baseline-estimate-r25-posthoc.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import baseline_estimate_r25 as m
from bench.optimizer_lab import call_signatures as cs

RES = m.RES
SEED = 25026
N_BOOT = 5000


def judged_turns(rows: list[dict]) -> list[dict]:
    """The 30 judged grouped task-turns (positions 2 to 6) with the truth calls of their task (the mean of its two fresh runs) and the avoided calls."""
    tc = r21.truth_calls(rows)
    out = []
    for r in r22.grouped(rows):
        if r["pos"] >= 2:
            out.append({"session": r["session"], "pos": int(r["pos"]), "task": r["task"], "package": m.package_of(r["task"]), "k": float(r["k"]),
                        "truth": float(tc[r["task"]]), "avoided": float(tc[r["task"]] - r["k"]), "carried": float(r["carried"])})
    return out


def aggregate_saving(rows: list[dict]) -> dict:
    """Mean calls of a grouped judged turn against the mean of its task's fresh runs, overall and by package, with a 90% bootstrap interval that
    resamples whole sessions (the unit that carries the session-to-session spread), and position 1 against the fresh runs (the launch)."""
    jt = judged_turns(rows)
    sessions = sorted({t["session"] for t in jt})
    per = {s: np.array([t["avoided"] for t in jt if t["session"] == s]) for s in sessions}
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(sessions, size=len(sessions))
        boots.append(float(np.mean(np.concatenate([per[s] for s in pick]))))
    truth = np.array([t["truth"] for t in jt])
    k = np.array([t["k"] for t in jt])
    tc = r21.truth_calls(rows)
    first = [r for r in r22.grouped(rows) if r["pos"] == 1]
    return {
        "turns": len(jt), "truth_calls_mean": float(truth.mean()), "grouped_calls_mean": float(k.mean()),
        "avoided_per_turn": float((truth - k).mean()), "relative_saving": float((truth - k).sum() / truth.sum()),
        "avoided_per_turn_interval90_over_sessions": [float(np.percentile(boots, 5)), float(np.percentile(boots, 95))],
        "by_package": {p: {"turns": int(sum(t["package"] == p for t in jt)), "truth_calls_mean": float(np.mean([t["truth"] for t in jt if t["package"] == p])),
                           "grouped_calls_mean": float(np.mean([t["k"] for t in jt if t["package"] == p])),
                           "avoided_per_turn": float(np.mean([t["avoided"] for t in jt if t["package"] == p]))} for p in sorted({t["package"] for t in jt})},
        "position_1": {"grouped_calls_mean": float(np.mean([r["k"] for r in first])), "fresh_calls_mean": float(np.mean([tc[r["task"]] for r in first]))},
    }


def session_spread(rows: list[dict]) -> dict:
    """Avoided calls per judged turn in each session, and their spread: the two sessions of one package run the same six tasks in two orders."""
    jt = judged_turns(rows)
    per = {s: float(np.mean([t["avoided"] for t in jt if t["session"] == s])) for s in sorted({t["session"] for t in jt})}
    v = np.array(list(per.values()))
    return {"avoided_per_turn_by_session": per, "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
            "within_turn_sd_of_grouped_calls": float(np.std([t["k"] for t in jt], ddof=1))}


def fresh_noise(rows: list[dict]) -> dict:
    """The run-to-run spread of the target: the two fresh runs of each task."""
    by: dict[str, list[float]] = {}
    for r in rows:
        if r["kind"] == "fresh":
            by.setdefault(r["task"], []).append(float(r["k"]))
    sd = float(np.mean([np.var(v, ddof=1) for v in by.values()]) ** 0.5)
    mean = float(np.mean([x for v in by.values() for x in v]))
    return {"within_task_sd": sd, "mean_calls": mean, "within_task_cv": sd / mean,
            "identical_pairs": int(sum(v[0] == v[1] for v in by.values())), "tasks": len(by)}


def leave_one_package_out(rows: list[dict]) -> dict:
    """What a per-turn constant would have done: for each session, c = the mean avoided calls per judged turn over the sessions of the other two
    packages (the held-out repository is never used for its own constant), f_hat = grouped calls + c per judged turn. The same session errors for K0
    (no saving) and K6, in calls and in the priced chain (total tokens and dollars)."""
    jt = judged_turns(rows)
    sess = r13.session_rows(rows)
    tc = r21.truth_calls(rows)
    out = {}
    for s in sorted(sess):
        judged = [r for r in sess[s] if r["pos"] >= 2]
        pkg = m.package_of(judged[0]["task"])
        c = float(np.mean([t["avoided"] for t in jt if t["package"] != pkg]))
        k = np.array([float(r["k"]) for r in judged])
        e = np.array([float(r["carried"]) for r in judged])
        truth = float(sum(tc[r["task"]] for r in judged))
        launch = r13.launch_of(sess[s][0])
        est = {"K0": k, "K6": m.k6(k, e), "LOPO_constant": k + c}
        out[s] = {"package": pkg, "c_from_other_packages": c, "truth_calls": truth}
        for name, f in est.items():
            pr = r22._priced_k5(judged, f, launch, rows)
            out[s][name] = {"calls_error": float(f.sum() / truth - 1), "total_error": float(pr["total"]), "usd_error": float(pr["usd"])}
    summary = {}
    for name in ("K0", "K6", "LOPO_constant"):
        summary[name] = {q: {"median_abs": float(np.median([abs(out[s][name][q]) for s in out])), "max_abs": float(max(abs(out[s][name][q]) for s in out))}
                         for q in ("calls_error", "total_error", "usd_error")}
    return {"sessions": out, "summary": summary}


def launch_passing_sessions(rows: list[dict]) -> dict:
    """K6 and K0 on the sessions whose first task passed the call-2 launch check alone (the other two are the ones that made the batch invalid)."""
    sess = r13.session_rows(rows)
    fresh = r21.fresh_by_task(rows)
    ok, bad = [], []
    for s in sorted(sess):
        first = sess[s][0]
        ref = float(np.median([f["ctx2"] for f in fresh[first["task"]]]))
        (ok if abs(first["ctx2"] / ref - 1) <= r22.CTX2_TOL else bad).append(s)
    recs = [r for r in m.session_records(rows) if r["session"] in ok]
    e6 = [abs(r["error"]) for r in recs]
    e0 = [abs(r["k0_error"]) for r in recs]
    return {"passing": ok, "failing": bad, "k6_abs_error": {"median": float(np.median(e6)), "max": float(max(e6))},
            "k0_abs_error": {"median": float(np.median(e0)), "max": float(max(e0))}}


def fresh_launch_noise(rows: list[dict]) -> dict:
    """The registered launch tolerance against the two fresh runs of the same task (an A/A reading of the check): the call-2 context of repetition 2
    against repetition 1, and the call-1 context and write the same way. The tolerance is the one the sessions' first tasks had to meet."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        if r["kind"] == "fresh":
            by.setdefault(r["task"], []).append(r)
    dev = {q: [abs(v[1][q] / v[0][q] - 1.0) for v in by.values()] for q in ("ctx1", "cw1", "ctx2")}
    tol = {"ctx1": r22.r19.CTX1_TOL, "cw1": r22.r19.CW1_TOL, "ctx2": r22.CTX2_TOL}
    return {"tasks": len(by), "tolerance": tol, "deviation_max": {q: float(max(v)) for q, v in dev.items()},
            "tasks_over_tolerance": {q: int(sum(x > tol[q] for x in v)) for q, v in dev.items()}}


SESSION_FILES = ("baseline-estimate-r22-runs.json", "baseline-estimate-r23-runs.json", "baseline-estimate-r24-runs.json")


def _session_batches(res_dir: Path) -> dict[str, tuple[str, list[dict]]]:
    """Every stored batch of grouped sessions: name -> (fixture, rows). Rounds 13 to 20 (batches A to D) come from the round-21 loader, rounds 22 to 25 from
    their own files."""
    seen = r21.load_batches(res_dir)
    out = {b: ("spread20" if b == "D" else "confirm3", [r for r in seen[b] if r["kind"] == "grouped"]) for b in ("A", "B", "C", "D")}
    for f in SESSION_FILES:
        for b, v in json.loads((res_dir / f).read_text())["batches"].items():
            out[f"{f.split('-')[2]}{b}"] = (v["fixture"], [r for r in v["rows"] if r["kind"] == "grouped"])
    out["r25S"] = ("pkgs25", [r for r in m.load(res_dir) if r["kind"] == "grouped"])
    return out


def cross_fixture_saving(res_dir: Path = RES) -> dict:
    """The relative call saving of a grouped judged turn (1 - grouped calls / the task's fresh calls) in every stored session batch, pooled by fixture:
    tiny single-file tasks (confirm3), tasks cut from standard-library modules (spread20) and the three real packages (pkgs25). The truth calls come
    from the fixture's fresh runs (confirm3: batch A, spread20: batch D, pkgs25: repetitions F1 and F2); batch A's cold-start problem of one task
    (round 24, Deviation 1) concerns cache writes, not call counts. The spread is the standard deviation of the session-level saving inside a fixture."""
    seen = r21.load_batches(res_dir)
    truth = {"confirm3": r21.truth_calls([r for r in seen["A"] if r["kind"] == "fresh"]), "spread20": r21.truth_calls([r for r in seen["D"] if r["kind"] == "fresh"]),
             "pkgs25": r21.truth_calls(m.load(res_dir))}
    batches, per_fixture = {}, {}
    for name, (fx, rows) in _session_batches(res_dir).items():
        judged = [r for r in rows if r["pos"] >= 2]
        k, t = sum(float(r["k"]) for r in judged), sum(truth[fx][r["task"]] for r in judged)
        sess = sorted({r["session"] for r in judged})
        rho_s = [1.0 - sum(float(r["k"]) for r in judged if r["session"] == s) / sum(truth[fx][r["task"]] for r in judged if r["session"] == s) for s in sess]
        batches[name] = {"fixture": fx, "turns": len(judged), "sessions": len(sess), "grouped_calls_mean": k / len(judged), "fresh_calls_mean": t / len(judged),
                         "saving": 1.0 - k / t}
        agg = per_fixture.setdefault(fx, {"k": 0.0, "t": 0.0, "turns": 0, "rho": []})
        agg["k"] += k
        agg["t"] += t
        agg["turns"] += len(judged)
        agg["rho"] += rho_s
    fixtures = {fx: {"turns": a["turns"], "sessions": len(a["rho"]), "pooled_saving": 1.0 - a["k"] / a["t"], "session_saving_sd": float(np.std(a["rho"], ddof=1)),
                     "batch_saving_min": min(b["saving"] for b in batches.values() if b["fixture"] == fx),
                     "batch_saving_max": max(b["saving"] for b in batches.values() if b["fixture"] == fx)} for fx, a in sorted(per_fixture.items())}
    return {"batches": batches, "fixtures": fixtures,
            "interval90_half_width_at_the_largest_session_sd": float(np.exp(m.Z90 * max(f["session_saving_sd"] for f in fixtures.values())) - 1.0)}


SIGNATURE_FIXTURES = {"A": "confirm3", "E1": "confirm3", "E2": "confirm3", "G1": "confirm3", "G2": "confirm3", "L": "confirm3",
                      "D": "spread20", "F": "spread20", "H": "spread20", "r25": "pkgs25"}
SIGNATURE_CATEGORIES = "RSETBO"


def before_first_edit(sig: list[str]) -> int | None:
    """Calls of a run or a task-turn before the first call that edits or writes; None when the run never calls an edit tool (the fix was made some
    other way), so its orientation phase is not defined. (The first version of this block counted such a run as all orientation and overstated the
    saving in the real packages; see the findings, item 8 of round 25.)"""
    n = 0
    for call in sig:
        if "E" in call:
            return n
        n += 1
    return None


def call_composition(res_dir: Path = RES) -> dict:
    """Where the call saving sits, by kind of work, from the stored call signatures: for the fixture's fresh runs (batches A, D and r25 hold fresh
    signatures), the first task of a session and the later tasks of a session (positions 2 and later, every session batch with a signature), the mean
    calls, the share of runs that call an edit tool, the mean number of calls that contain each tool category (R read, S search, E edit, T test run, B other
    Bash, O other tool), and the mean calls before the first edit among the runs that edit. `saved` is fresh minus later."""
    sigs = cs.load(res_dir)
    cells: dict[str, dict[str, list[list[str]]]] = {}
    for b, fx in SIGNATURE_FIXTURES.items():
        for r in sigs[b]:
            kind = "fresh" if r["kind"] == "fresh" else ("session_first" if r["pos"] == 1 else "session_later")
            cells.setdefault(fx, {}).setdefault(kind, []).append(r["sig"])
    out = {}
    for fx, c in sorted(cells.items()):
        row = {}
        for kind, sg in sorted(c.items()):
            pre = [before_first_edit(x) for x in sg]
            row[kind] = {"n": len(sg), "calls": float(np.mean([len(x) for x in sg])), "share_with_edit_call": float(np.mean([p is not None for p in pre])),
                         "calls_before_first_edit_among_editing_runs": float(np.mean([p for p in pre if p is not None])),
                         "calls_with_category": {k: float(np.mean([sum(k in call for call in x) for x in sg])) for k in SIGNATURE_CATEGORIES}}
        row["saved"] = {"calls": row["fresh"]["calls"] - row["session_later"]["calls"],
                        "calls_before_first_edit_among_editing_runs": row["fresh"]["calls_before_first_edit_among_editing_runs"] - row["session_later"]["calls_before_first_edit_among_editing_runs"],
                        "calls_with_category": {k: row["fresh"]["calls_with_category"][k] - row["session_later"]["calls_with_category"][k] for k in SIGNATURE_CATEGORIES}}
        out[fx] = row
    return out


HALF_WIDTHS = (0.05, 0.10)


def holdout_sessions_needed(res_dir: Path = RES) -> dict:
    """How many solo (no-Carpool) sessions a user's own kind of work would need, for the mean call saving of that kind to have a 90% half-width of 5 or
    10 points, if the session-to-session standard deviation of the saving in that kind is the one of the stored batches of this study (pooled by fixture,
    `cross_fixture_saving`): n = ceil((z * sd / h)^2), the normal approximation for the mean of n independent sessions. A derivation from stored numbers,
    not a test: it assumes the user's sessions are exchangeable and their saving is as spread as these fixtures'. It holds for a PAIRED design only (the same tasks
    run solo and grouped, so the spread is that of the paired saving). A real holdout compares different sessions, whose cost spreads far more (round 17,
    R17-5: a session's cost has a coefficient of variation of about 4), so these counts understate a real user's holdout by orders of magnitude."""
    fixtures = cross_fixture_saving(res_dir)["fixtures"]
    return {"z90": m.Z90, "half_widths": list(HALF_WIDTHS),
            "sessions": {fx: {"session_saving_sd": f["session_saving_sd"], **{f"half_width_{int(h * 100)}_points": int(np.ceil((m.Z90 * f["session_saving_sd"] / h) ** 2))
                                                                       for h in HALF_WIDTHS}} for fx, f in fixtures.items()}}


SCREEN_SEED = 25027
SCREEN_PERMUTATIONS = 200
SCREEN_METHODS = ("M0", "M1", "M2", "M3", "M4", "M5")
POSITION_BINS = ((2, 2), (3, 4), (5, 10 ** 6))


def _kind_turns(res_dir: Path) -> dict[str, list[dict]]:
    """Judged turns (positions 2 and later) of every stored session batch, by kind of work: the session key, position, the turn's calls `k` and the
    calls `t` the task took in the fixture's fresh runs."""
    seen = r21.load_batches(res_dir)
    truth = {"confirm3": r21.truth_calls([r for r in seen["A"] if r["kind"] == "fresh"]), "spread20": r21.truth_calls([r for r in seen["D"] if r["kind"] == "fresh"]),
             "pkgs25": r21.truth_calls(m.load(res_dir))}
    out: dict[str, list[dict]] = {}
    for name, (fx, rows) in _session_batches(res_dir).items():
        for r in rows:
            if r["pos"] >= 2:
                out.setdefault(fx, []).append({"sess": (name, r["session"]), "pos": r["pos"], "k": float(r["k"]), "t": float(truth[fx][r["task"]])})
    return out


def head_start_fit(turns: list[dict]) -> dict:
    """Parameters of the head-start models, from training turns: M1 and M5 the mean and the median calls saved per turn, M2 the pooled saving ratio, M3 the
    line saved = a + b k on a turn's own calls, M4 the mean saving by position bin."""
    d = np.array([r["t"] - r["k"] for r in turns])
    k = np.array([r["k"] for r in turns])
    t = np.array([r["t"] for r in turns])
    pos = np.array([r["pos"] for r in turns])
    b, a = np.polyfit(k, d, 1)
    bins = {}
    for lo, hi in POSITION_BINS:
        sel = (pos >= lo) & (pos <= hi)
        bins[(lo, hi)] = float(d[sel].mean()) if sel.any() else float(d.mean())
    return {"c": float(d.mean()), "c_median": float(np.median(d)), "rho": float(1.0 - k.sum() / t.sum()), "a": float(a), "b": float(b), "bins": bins}


def head_start_estimate(method: str, session: list[dict], p: dict) -> float:
    """The no-Carpool call count of one session from its own grouped calls and the fitted parameters."""
    g = sum(r["k"] for r in session)
    n = len(session)
    if method == "M0":
        return g
    if method == "M1":
        return g + p["c"] * n
    if method == "M2":
        return g / (1.0 - p["rho"])
    if method == "M3":
        return sum(r["k"] + p["a"] + p["b"] * r["k"] for r in session)
    if method == "M4":
        return g + sum(next(v for (lo, hi), v in p["bins"].items() if lo <= r["pos"] <= hi) for r in session)
    if method == "M5":
        return g + p["c_median"] * n
    raise ValueError(method)


def makarov_share_saved(solo: np.ndarray, grouped: np.ndarray) -> tuple[float, float]:
    """Bounds on the share of units with solo > grouped when only the two marginals are known (the Frechet bound on the sum solo + (-grouped), Makarov):
    P(S <= 0) >= max_x F_solo(x) + F_-grouped(-x) - 1 and <= min_x F_solo(x) + F_-grouped(-x), over the jump points and the midpoints between them."""
    pts = np.unique(np.concatenate([solo, grouped]))
    xs = np.concatenate([pts, (pts[:-1] + pts[1:]) / 2.0, [pts[0] - 1.0, pts[-1] + 1.0]])
    f_solo = np.array([np.mean(solo <= x) for x in xs])
    f_neg = np.array([np.mean(-grouped <= -x) for x in xs])
    lower_le = float(max(np.max(f_solo + f_neg - 1.0), 0.0))
    upper_le = float(min(np.min(f_solo + f_neg), 1.0))
    return 1.0 - upper_le, 1.0 - lower_le


def development_screen(res_dir: Path = RES) -> dict:
    """Six head-start estimators of a session's no-Carpool call count (from its own grouped calls and turn count; parameters fitted on the other two kinds
    of work), the placebo (the session's truth replaced by another session's per-turn truth), the spread of the session call counts in each kind and the
    Makarov bounds on the share of sessions that saved calls. Development only: three kinds of work, a few sessions each, nothing gated."""
    turns = _kind_turns(res_dir)
    kinds = sorted(turns)
    rng = np.random.default_rng(SCREEN_SEED)
    out: dict = {"methods": {}, "spread": {}, "makarov": {}}
    sessions = {}
    for fx in kinds:
        by: dict = {}
        for r in turns[fx]:
            by.setdefault(r["sess"], []).append(r)
        sessions[fx] = list(by.values())
    for fx in kinds:
        p = head_start_fit([r for other in kinds if other != fx for r in turns[other]])
        ss = sessions[fx]
        t_tot = np.array([sum(r["t"] for r in s) for s in ss])
        g_tot = np.array([sum(r["k"] for r in s) for s in ss])
        n = np.array([len(s) for s in ss])
        perms = [rng.permutation(len(ss)) for _ in range(SCREEN_PERMUTATIONS)]
        out["methods"][fx] = {"sessions": len(ss), "fitted": {"calls_saved_per_turn": p["c"], "saving_ratio": p["rho"], "slope_on_own_calls": p["b"]}}
        for nm in SCREEN_METHODS:
            f = np.array([head_start_estimate(nm, s, p) for s in ss])
            e = (f - t_tot) / t_tot
            placebo = [float(np.median(np.abs((f - t_tot[j] / n[j] * n) / (t_tot[j] / n[j] * n)))) for j in perms]
            out["methods"][fx][nm] = {"median_abs_error": float(np.median(np.abs(e))), "worst_abs_error": float(np.max(np.abs(e))), "bias": float(e.mean()),
                                      "sd_error": float(e.std(ddof=1)), "placebo_median_abs_error": float(np.median(placebo)),
                                      "saving_error_sd": float(((1.0 - g_tot / f) - (1.0 - g_tot / t_tot)).std(ddof=1))}
        solo, grp = t_tot / n, g_tot / n
        out["spread"][fx] = {"cv_solo_calls_per_turn": float(solo.std(ddof=1) / solo.mean()), "cv_grouped_calls_per_turn": float(grp.std(ddof=1) / grp.mean())}
        cv0, cv1 = out["spread"][fx]["cv_solo_calls_per_turn"], out["spread"][fx]["cv_grouped_calls_per_turn"]
        out["spread"][fx]["sessions_per_arm_for_10_points_independent_arms"] = int(np.ceil((m.Z90 * grp.mean() / solo.mean()) ** 2 * (cv0 ** 2 + cv1 ** 2) / 0.10 ** 2))
        lo, hi = makarov_share_saved(solo, grp)
        out["makarov"][fx] = {"share_saved_lower": lo, "share_saved_upper": hi, "paired_share_saved": float(np.mean(solo > grp)), "sessions": len(ss)}
    return out


def analyse(res_dir: Path = RES) -> dict:
    rows = m.load(res_dir)
    return {"label": "round 25 post hoc (descriptive, not registered; leads for a new sealed test)", "aggregate_saving": aggregate_saving(rows),
            "session_spread": session_spread(rows), "fresh_noise": fresh_noise(rows), "leave_one_package_out": leave_one_package_out(rows),
            "launch_passing_sessions": launch_passing_sessions(rows),
            "fresh_launch_noise": fresh_launch_noise(rows), "cross_fixture_saving": cross_fixture_saving(res_dir),
            "call_composition": call_composition(res_dir),
            "holdout_sessions_needed": holdout_sessions_needed(res_dir), "development_screen": development_screen(res_dir)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = analyse()
    Path(a.out).write_text(json.dumps(d, indent=1, sort_keys=True, default=float) + "\n")
    print(json.dumps({k: (v if k == "label" else "ok") for k, v in d.items()}))


if __name__ == "__main__":
    main()
