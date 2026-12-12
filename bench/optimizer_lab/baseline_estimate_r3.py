"""Round 3 of the baseline estimate: confirmation on fresh tasks (addendum D of PLAN-baseline-estimate.md).

Two steps. `collect` turns the local run map (which names transcripts and stays out of the repository) into one aggregate row per run. `score` reads those rows
plus the 242 saved runs and scores the registered claims once, on the new groups only. Rounds 1 and 2 are not changed.

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r3 collect --runs RUNMAP.json --root WORKSPACE --out bench/optimizer_lab/results/baseline-estimate-r3-runs.json
    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r3 score --runs bench/optimizer_lab/results/baseline-estimate-r3-runs.json --out bench/optimizer_lab/results/baseline-estimate-r3.json

RUNMAP.json: [{"task", "label", "transcript", "continues"}, ...] with label in default0-2, repeat0, low0-1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate as be
from bench.optimizer_lab import baseline_estimate_r2 as r2

SET = "FIX-C3"
FIXTURE = be.FIXTURES / "confirm3"
RUNS_FILE = be.RES / "baseline-estimate-r3-runs.json"
LABELS = ("default0", "default1", "default2", "repeat0", "low0", "low1")
ROLE = {"default": "base", "low": "cand", "repeat": "null"}
EST = ("E0", "E1w", "E1x", "E3", "E4", "E5", "E6", "E7", "E5u", "E6u", "E7u")
R2_LIMIT = {"usd": 10.0, "total": 13.0}      # R2: mean absolute savings error, points
R3_FACTOR = 1.5                               # R3: median savings width over the oracle's
TESTS = (("rel_err_output", "output", lambda x: abs(x["rel_err"])),
         ("savings_err_total", "total", lambda x: abs(x["s_pred"] - x["s_true"])),
         ("savings_err_usd", "usd", lambda x: abs(x["s_pred"] - x["s_true"])))


def arm_of(label: str) -> str:
    return label.rstrip("0123456789")


# ----------------------------------------------------------------------------- collect (needs the local transcripts)

def collect(runmap: list[dict], root: Path, out_path: Path | None = None) -> dict:
    """One aggregate row per run: acceptance (rechecked on fresh tests) and usage from the subagent's own transcript. No text is stored."""
    from bench.optimizer_lab import live_pilot as lp

    rows = []
    for r in runmap:
        task, label = r["task"], r["label"]
        seg = lp.segments(r["transcript"], [(task, str(root / lp.folder(task, label)))])
        t = seg["tasks"][task]
        accepted, summary = lp.check(root, task, label, FIXTURE)
        rows.append({"task": task, "arm": arm_of(label), "label": label, "accepted": accepted, "tests": summary,
                     "continues": r.get("continues", 0), "fixed_write": seg["first_call_cache_write"],
                     "models": lp.usage(r["transcript"])["models"]} | {k: t[k] for k in
                                                                       ("calls", "input", "cache_write", "cache_read", "output", "thinking", "U")})
    out = {"label": "live measurement (Claude Code subagents of one session, no key), fixtures/confirm3; U excludes the first call's cache write (fixed_write)",
           "per_run": sorted(rows, key=lambda x: (x["task"], x["label"]))}
    if out_path:
        out_path.write_text(json.dumps(out, indent=1) + "\n")
    return out


# ----------------------------------------------------------------------------- load and score

def load_fresh(rows: list[dict], accepted_only=False) -> tuple[list[dict], dict]:
    """Model runs of the new groups. A group counts with at least 3 default runs and at least 1 low run (after the accepted filter, if any)."""
    by_group: dict[str, list[dict]] = {}
    for r in rows:
        if accepted_only and not r["accepted"]:
            continue
        by_group.setdefault(r["task"], []).append(r)
    runs, kept, dropped = [], 0, []
    for task, rs in sorted(by_group.items()):
        n_base = sum(r["arm"] == "default" for r in rs)
        n_low = sum(r["arm"] == "low" for r in rs)
        if n_base < 3 or n_low < 1:
            dropped.append(task)
            continue
        kept += 1
        for r in rs:
            role = ROLE[r["arm"]]
            rep = int(r["label"][len(r["arm"]):])
            runs.append(be._run(SET, task, "bugfix", role, rep, r["output"], r["cache_read"], r["U"],
                                be._fixture_usd(r["U"], r["output"], r["cache_read"]), role == "cand", r["calls"]))
    return runs, {"groups": kept, "incomplete_groups": dropped}


def claim_r(q, pooled, u_pooled, oracle_median, test, groups):
    """Claim R for E6 on quantity q (addendum D)."""
    ok = {}
    ok["R1_coverage"] = pooled["coverage"] is not None and pooled["coverage"] >= 0.85
    ok["R2_savings_error"] = pooled["savings_err_mean_abs_pts"] <= R2_LIMIT[q]
    w = pooled["savings_width_median_pts"]
    ok["R3_width_vs_oracle"] = w is not None and oracle_median is not None and w <= R3_FACTOR * oracle_median
    fs = u_pooled["false_savings_rate"] if u_pooled else None
    ok["R4_false_savings_E6u"] = fs is not None and fs <= 0.05
    ws = pooled["wrong_sign_rate"]
    ok["R5_direction"] = ws is not None and ws <= 0.10
    ok["R6_abstain"] = pooled["abstain_rate"] <= 0.5
    ok["R7_groups"] = groups >= 20
    ok["R8_beats_E0_bh"] = bool(test["bh_significant"]) and test["mean_diff"] < 0
    enough = (u_pooled or {}).get("null_cases_with_interval", 0) >= 10 and pooled["wrong_sign_cases"] >= 10
    core = all(v for k, v in ok.items() if k != "R8_beats_E0_bh")
    if not ok["R7_groups"] or not enough:
        verdict = "INCONCLUSIVE"
    elif core and ok["R8_beats_E0_bh"]:
        verdict = "REPLICATED"
    elif core:
        verdict = "CANDIDATE"
    else:
        verdict = "NOT REPLICATED"
    return {"gates": ok, "verdict": verdict, "oracle_median_width_pts": oracle_median,
            "null_cases_with_interval_E6u": (u_pooled or {}).get("null_cases_with_interval"),
            "wrong_sign_cases": pooled["wrong_sign_cases"]}


def noise_fresh(data: be.Data):
    """Leave-one-out relative error of a default run against the mean of the group's other default runs (fresh groups)."""
    out = {}
    for q in be.QUANTITIES:
        errs = []
        for key, e in data.g.items():
            v = data.vals(key, "base", q) if key[0] == SET else []
            if len(v) >= 3:
                errs += [abs(np.mean(v[:i] + v[i + 1:]) - x) / x for i, x in enumerate(v)]
        if errs:
            out[q] = {"runs": len(errs), "mean_abs_rel_err": float(np.mean(errs)), "median_abs_rel_err": float(np.median(errs))}
    return out


def shift_table(data: be.Data):
    """Fresh against saved fixture groups, default runs: calls, cache reads per call, counted tokens and the bill per run."""
    def row(keys):
        rs = [r for k in keys for r in data.g[k]["base"]]
        if not rs:
            return None
        return {"runs": len(rs), "calls_median": float(np.median([r["calls"] for r in rs])),
                "cache_read_per_call_median": float(np.median([r["cache_read"] / r["calls"] for r in rs])),
                "U_median": float(np.median([r["uncached"] + r["output"] for r in rs])),
                "output_median": float(np.median([r["output"] for r in rs])),
                "usd_median": float(np.median([r["usd"] for r in rs])), "usd_mean": float(np.mean([r["usd"] for r in rs]))}
    return {"fresh": row([k for k in data.g if k[0] == SET]),
            "saved_fixture_sets": row([k for k in data.g if k[0].startswith("FIX") and k[0] != SET])}


def score(rows: list[dict], accepted_only=False, plan_path: Path | None = None) -> dict:
    fresh, info = load_fresh(rows, accepted_only)
    data = r2.Data2(be.load_runs() + fresh, be.task_features())
    old_keys = frozenset(k for k in data.g if k[0] != SET)
    scored = {e: be.cases(data, e, only_sets={SET}) for e in EST}
    scored["E5o"] = be.cases(data, "E5", allow_fn=lambda est, s, g, excl: old_keys, only_sets={SET})
    if not scored["E0"]:
        raise SystemExit("no complete group to score")
    tests = {}
    for label, q, key in TESTS:
        d, p, g = be.cluster_p([x for x in scored["E6"] if x["q"] == q], [x for x in scored["E0"] if x["q"] == q], key)
        tests[f"E6|{label}"] = {"mean_diff": d, "p": p, "groups": g}
    sig = be.bh({k: v["p"] for k, v in tests.items()})
    for k in tests:
        tests[k]["bh_significant"] = bool(sig[k])
    oracle = r2.oracle_ceiling(data, sets={SET})
    metrics = {e: {q: be.summarize(scored[e], q) for q in be.QUANTITIES} for e in scored}
    groups = metrics["E0"]["usd"]["groups"]
    claim = {}
    for q in be.GATED:
        pooled, u_pooled = metrics["E6"][q], metrics["E6u"][q]
        claim[q] = claim_r(q, pooled, u_pooled, oracle[q]["median_savings_width_pts"].get(SET), tests[f"E6|savings_err_{q}"], groups)
        ok, verdict = be.gates(pooled, {SET: pooled}, {"sig": tests[f"E6|savings_err_{q}"]["bh_significant"],
                                                      "better": tests[f"E6|savings_err_{q}"]["mean_diff"] < 0}, groups, q)
        claim[q]["original_gates_abcdefgh"] = {"gates": ok, "verdict_not_used": verdict}
    floors = {e: r2.floor_eval(scored[e], scored[r2.STANDIN[e]], groups, min_sets=1, label="FLOOR-CONFIRMED") for e in r2.FLOOR_ESTIMATORS}
    accept = {}
    for arm in ("default", "repeat", "low"):
        rs = [r for r in rows if r["arm"] == arm]
        accept[arm] = {"runs": len(rs), "accepted": sum(r["accepted"] for r in rs), "continues": sum(r["continues"] for r in rs)}
    out = {"accepted_only": accepted_only, "groups": groups, "incomplete_groups": info["incomplete_groups"], "acceptance": accept,
           "models": sorted({m for r in rows for m in r["models"]}),
           "tests_E6_vs_E0": tests, "claim_R_E6": claim, "claim_F_floor": floors, "metrics": metrics,
           "null_view": {e: {q: r2.null_view(scored[e], q) for q in ("total", "usd")} for e in scored},
           "oracle_ceiling": oracle, "noise_floor_default_runs": noise_fresh(data), "shift": shift_table(data)}
    return out


def run(runs_path: Path, out_path: Path | None):
    rows = json.loads(runs_path.read_text())["per_run"]
    result = score(rows)
    if any(not r["accepted"] for r in rows):
        result["sensitivity_accepted_runs_only"] = {k: v for k, v in score(rows, accepted_only=True).items()
                                                    if k in ("groups", "claim_R_E6", "claim_F_floor", "tests_E6_vs_E0")}
    plan = be.HERE / "PLAN-baseline-estimate.md"
    result |= {"plan": "bench/optimizer_lab/PLAN-baseline-estimate.md (addendum D)",
               "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
               "runs_file_sha256": hashlib.sha256(runs_path.read_bytes()).hexdigest(),
               "code_sha256": {n: hashlib.sha256((be.HERE / n).read_bytes()).hexdigest()
                               for n in ("baseline_estimate.py", "baseline_estimate_r2.py", "baseline_estimate_r3.py")}}
    if out_path:
        out_path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--runs", type=Path, required=True), c.add_argument("--root", type=Path, required=True), c.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--runs", type=Path, default=RUNS_FILE), s.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        r = collect(json.loads(a.runs.read_text()), a.root, a.out)
        print(json.dumps({"runs": len(r["per_run"])}))
    else:
        r = run(a.runs, a.out)
        if not a.out:
            print(json.dumps({k: r[k] for k in ("claim_R_E6", "claim_F_floor")}, indent=1)[:4000])


if __name__ == "__main__":
    main()
