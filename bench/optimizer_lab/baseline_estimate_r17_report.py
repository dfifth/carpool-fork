"""Print the round 17 tables (R17-1 .. R17-6) from the result file.

    PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r17_report [result.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DEFAULT = Path(__file__).parent / "results" / "baseline-estimate-r17.json"
LABEL = {"total": "total tokens", "usd": "dollars (list-price equivalent)"}
EXPECTED = {"R1": 0.95, "R2a": 0.97, "R2b": 0.45, "R2c": 0.55, "R2d": 0.02, "R2e": 0.05, "R3 n_valid exists (both)": 0.60,
            "R3 no n_use10 in the grid (both)": 0.85}


def pct(x, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def yes(b) -> str:
    return "holds" if b else "fails"


def r1(res: dict) -> str:
    sp, a = res["split"], res["R1"]
    rows = [["development users with at least one task with tokens", str(sp["dev_users"]), ""],
            ["sealed users / tasks / sessions", f"{sp['sealed_users']} / {sp['sealed_tasks']:,} / {sp['sealed_sessions']:,}", ""],
            ["R1: median within-user cv of calls per task (users with 30 or more tasks, n = " + str(a["users_used"]) + ")", f"{a['median_within_user_cv_calls']:.2f}", "at least 0.5"],
            ["R1: median calls per task", f"{a['median_calls_per_task']:.0f}", "between 1 and 5"],
            ["R1: 90th percentile of calls per task", f"{a['p90_calls_per_task']:.0f}", "at least 8"],
            ["R1 verdict", a["verdict"], ""]]
    return "### R17-1 Data, and R1: does the fixture's constant call level carry to real work?\n\n" + table(["quantity", "value", "gate"], rows)


def r2(res: dict) -> str:
    a = res["R2"]
    err = [["P0: median of the user's earlier tasks (total tokens)", pct(a["p0_total_error"]["median"]), pct(a["p0_total_error"]["p90"])],
           ["PC: the same for calls", pct(a["pc_calls_error"]["median"]), pct(a["pc_calls_error"]["p90"])],
           ["Psig: ridge on task-start signals and the history level (total tokens)", pct(a["psig_total_error"]["median"]), pct(a["psig_total_error"]["p90"])]]
    g = a["gates"]
    gates = [["R2a (reported, not in the verdict): both history levels miss by more than 25% at the median", f"{pct(a['p0_total_error']['median'])} / {pct(a['pc_calls_error']['median'])}", yes(a["R2a_history_level_fails"])],
             ["R2b: median absolute log error of Psig over that of P0, at most 0.80", f"{a['median_abs_log_error_ratio_psig_over_p0']:.3f}", yes(a["R2b"])],
             ["R2b: share of users (30 or more scored tasks) where Psig has the lower median error, at least 60%", f"{pct(a['share_users_psig_better'])} of {a['users_compared']}", "holds" if a["share_users_psig_better"] >= g["R2b_share"] else "fails"],
             ["R2c: coverage of the 90% interval, between 85% and 95%", pct(a["interval_coverage"]), yes(a["R2c"])],
             ["R2d: multiplicative half-width of the interval, at most 1.25", f"{a['multiplicative_half_width']:.2f}", yes(a["R2d"])],
             ["R2e: median error of the summed Psig against the session total (sessions with 5 or more scored tasks), at most 25%", f"{pct(a['session_total_error_median'])} over {a['sessions_scored']} sessions", yes(a["R2e"])],
             ["R2 verdict", a["verdict"], ""]]
    return ("### R17-2 R2: a zero-model-call baseline for one task, error |prediction - truth| / truth on " + f"{a['scored_tasks']:,}" + " scored sealed tasks\n\n"
            + table(["predictor", "median error", "90th percentile"], err) + "\n\n" + table(["gate", "value", "result"], gates))


def r3(res: dict) -> str:
    out = ["### R17-3 R3: the round-5 randomized holdout at the real spread (an effect is injected; sessions drawn with replacement; 1000 draws per cell)\n"]
    for q in ("total", "usd"):
        e = res["R3"][q]
        rows = []
        for n, b in e["by_n"].items():
            rows.append([n, pct(b["coverage"]), pct(b["worst_cell_coverage"]), yes(b["R3a"]), pct(b["false_saving"]), pct(b["max_user_false"]), yes(b["R3b"]),
                         pct(b["analytic_within_25pct_share"], 0), yes(b["R3c"]), pct(b["median_user_shown_share"]["D10"]), pct(b["median_user_shown_share"]["D20"])])
        out.append(f"**{LABEL[q]}: {e['verdict']}** (smallest n with every gate holding from there on: {e['n_valid']}; display at half-width 0.10 from n = {e['n_use10']}, at 0.20 from n = {e['n_use20']})\n")
        out.append(table(["n sessions", "coverage (all cells, s > 0)", "worst cell", "R3a", "false saving (all cells, s = 0)", "worst cell (s = 0)", "R3b", "width formula within 25%", "R3c", "range shown at 0.10 (median user)", "at 0.20"], rows))
        out.append("")
    return "\n".join(out)


def power(res: dict) -> str:
    cells = res["cells"]
    rows = []
    for q in ("total", "usd"):
        for n in sorted({c["n"] for c in cells}):
            cs = [c for c in cells if c["n"] == n and c["s"] == 0.25 and c["cell"] != "pooled"]
            ok = sum(c["stats"][q]["ok"] for c in cs)
            hits = sum(c["stats"][q]["false"] for c in cs)
            hs = sorted(c["stats"][q]["median_half"] for c in cs if c["stats"][q]["median_half"] is not None)
            rows.append([LABEL[q], str(n), pct(hits / ok) if ok else "n/a", f"{hs[len(hs) // 2]:.2f}" if hs else "n/a"])
    return ("### R17-4 Descriptive, from the same cells (not gated): chance that the range excludes zero when 25% is really saved, and the typical half-width\n\n"
            + table(["quantity", "n sessions", "range excludes zero (user cells)", "median half-width (user cells)"], rows))


def posthoc(res: dict) -> str:
    """Not the registered reading: the pooled coverage and false-saving rate over the user cells only, leaving out the all-sessions cell."""
    cells = res["cells"]
    rows = []
    for q in ("total", "usd"):
        for n in sorted({c["n"] for c in cells}):
            def rate(sel, key):
                cs = [c for c in cells if c["n"] == n and c["cell"] != "pooled" and sel(c)]
                ok = sum(c["stats"][q]["ok"] for c in cs)
                return sum(c["stats"][q][key] for c in cs) / ok if ok else None
            allc = res["R3"][q]["by_n"][str(n)]
            rows.append([LABEL[q], str(n), pct(allc["coverage"]), pct(rate(lambda c: c["s"] > 0, "cov")), pct(allc["false_saving"]), pct(rate(lambda c: c["s"] == 0, "false"))])
    return ("### R17-4b Post hoc, not the registered reading: pooling over the user cells only (the plan did not say whether the all-sessions cell is in the pool; the code includes it)\n\n"
            + table(["quantity", "n sessions", "coverage, all cells (registered code)", "coverage, user cells only", "false saving, all cells", "false saving, user cells only"], rows))


def needed(res: dict) -> str:
    rows = []
    for q in ("total", "usd"):
        s = res["sessions_needed"][q]
        rows.append([LABEL[q], f"{s['cv']['median']:.2f} / {s['cv']['p90']:.2f}", f"{s['half_0.20']['median']:,.0f} / {s['half_0.20']['p90']:,.0f}", f"{s['half_0.10']['median']:,.0f} / {s['half_0.10']['p90']:,.0f}"])
    users = [c for c in res["cells"] if c["n"] == min(x["n"] for x in res["cells"]) and c["s"] == 0.0 and c["cell"] != "pooled"]
    sess = sorted(c["n_sessions"] for c in users)
    return ("### R17-5 Sessions needed for a +-20 and a +-10 point range (round-5 formula at R = 1 and p = 0.5), median / 90th percentile over the "
            + f"{len(users)} sealed users with 40 or more sessions (their sessions: {sess[0]} to {sess[-1]}, median {(sess[len(sess) // 2 - 1] + sess[len(sess) // 2]) / 2:.1f})\n\n"
            + table(["quantity", "cv of a session's cost (median / p90 over users)", "sessions for +-20 points", "sessions for +-10 points"], rows))


def expectation(res: dict) -> str:
    a, r1_, r3_ = res["R2"], res["R1"], res["R3"]
    held = {"R1": r1_["verdict"] == "SUPPORTED", "R2a": a["R2a_history_level_fails"], "R2b": a["R2b"], "R2c": a["R2c"], "R2d": a["R2d"], "R2e": a["R2e"],
            "R3 n_valid exists (both)": all(r3_[q]["n_valid"] is not None for q in ("total", "usd")),
            "R3 no n_use10 in the grid (both)": all(r3_[q]["n_use10"] is None for q in ("total", "usd"))}
    rows = [[k, pct(EXPECTED[k], 0), "yes" if held[k] else "no"] for k in EXPECTED]
    rows.append(["R2 verdict: SUPPORTED 1% / CANDIDATE 30% / NOT SUPPORTED 69%", "69% for the verdict reached", a["verdict"]])
    return "### R17-6 Registered expectation against the outcome\n\n" + table(["claim", "registered probability that it holds", "held"], rows)


def main(argv=None):
    path = Path((argv or sys.argv[1:] or [str(DEFAULT)])[0])
    res = json.loads(path.read_text())
    print("\n\n".join([r1(res), r2(res), r3(res), power(res), posthoc(res), needed(res), expectation(res)]))


if __name__ == "__main__":
    main()
