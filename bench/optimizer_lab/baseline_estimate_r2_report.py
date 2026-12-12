"""Markdown tables for the round-2 result (reads results/baseline-estimate.json and results/baseline-estimate-r2.json).

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r2_report
"""
from __future__ import annotations

import json
import sys

from bench.optimizer_lab import baseline_estimate as be
from bench.optimizer_lab import baseline_estimate_r2 as r2

SETS = be.SETS


def f(x, spec=".1f"):
    return "-" if x is None else format(x, spec)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main():
    a = json.loads((be.RES / "baseline-estimate.json").read_text())
    b = json.loads((be.RES / "baseline-estimate-r2.json").read_text())
    out = []
    src = {e: a["metrics"][e] for e in ("E0", "E1w", "E1x", "E3", "E4")} | {e: b["metrics"][e] for e in r2.NEW}
    for q, title in (("output", "output tokens"), ("total", "total tokens (input incl. cache reads + output)"), ("usd", "estimated bill")):
        rows = []
        for e in ("E0", "E3", "E5", "E6", "E7"):
            p = src[e][q]["pooled"]
            rows.append([r2.NAMES[e], p["cases"], f(100 * p["rel_err_mean_abs"]) + "%", f(p["savings_err_mean_abs_pts"]),
                         f(100 * p["abstain_rate"], ".0f") + "%", f(None if p["coverage"] is None else 100 * p["coverage"], ".0f") + "%",
                         f(p["savings_width_median_pts"], ".0f"), f"{p['false_savings_count']}/{p['null_cases_with_interval']}",
                         f(None if p["wrong_sign_rate"] is None else 100 * p["wrong_sign_rate"], ".0f") + f"% of {p['wrong_sign_cases']}"])
        out += [f"### Round 2 held-out error, {title} (E0 and E3 are round 1, for comparison)",
                table(["estimator", "cases", "baseline error (mean abs)", "savings error, pts", "abstains", "90% range covers", "savings width, pts",
                       "false savings (null)", "wrong sign"], rows), ""]
    rows = []
    for e in r2.NEW:
        for q in be.GATED:
            v = b["verdicts"][e][q]
            rows.append([r2.NAMES[e], q, v["verdict"], ", ".join(k[0] for k, ok in v["gates"].items() if not ok and not k.startswith("d_beats_E0_point")) or "none"])
    out += ["### Round 2 verdicts (gates a-h as in round 1; a coverage, b savings error, c false savings, d beats E0 after BH over 24 tests, e width, f direction, g abstains, h groups)",
            table(["estimator", "quantity", "verdict", "gates missed"], rows), ""]
    rows = []
    for k, v in b["tests_vs_E0"].items():
        rows.append([k, f(100 * v["mean_diff"]) + " pts", f(v["p"], ".4f"), v["bh_significant"], v["groups"]])
    out += ["### Round 2 comparisons with E0 (BH over the 15 round-1 and 9 round-2 tests; smallest p needs to be at most 0.0021)",
            table(["test", "mean error difference (negative = better than E0)", "p (one-sided)", "BH significant", "groups"], rows), ""]
    rows = []
    for e in ("E3", "E5", "E6", "E7"):
        for q in be.GATED:
            bs = src[e][q]["by_set"]
            rows.append([r2.NAMES[e], q] + [f(bs[s]["savings_err_mean_abs_pts"]) if bs.get(s) else "-" for s in SETS])
    out += ["### Savings error in points, by set", table(["estimator", "quantity"] + list(SETS), rows), ""]
    rows = []
    for e in r2.OLD + r2.NEW + r2.UNGATED:
        for q in be.GATED:
            v = b["null_view"][e][q]
            rows.append([r2.NAMES[e], q, v["cases"], f(v["mean_est_saving_pts"]), f"{v['point_above_0']}/{v['cases']}",
                         f"{v['point_at_least_5']}/{v['cases']}", f"{v['floor_above_0']}/{v['with_interval']}"])
    out += ["### Do-nothing cases (26): what each rule prints; the three rules without the engagement rule show what the model itself says",
            table(["rule", "quantity", "cases", "mean estimated saving, pts", "point estimate above 0", "at least 5 pts", "floor above 0 (of those with a range)"], rows), ""]
    rows = []
    for e in r2.FLOOR_ESTIMATORS:
        x = b["floor"][e]
        rows.append([r2.NAMES[e], f"{x['shown_nonnull']}", f(None if x["valid_fraction"] is None else 100 * x["valid_fraction"], ".0f") + "%",
                     f"{x['real_savers_shown']}/{x['real_savers']}", x["shown_groups"], ", ".join(f"{k} {v}" for k, v in sorted(x["shown_by_set"].items())) or "-",
                     f(x["median_shown_floor_pts"]), f"{x['null_shown']}/{x['null_with_interval']}", f(100 * x["abstain_rate"], ".0f") + "%", x["verdict"],
                     ", ".join(k.split("_")[0] for k, ok in x["gates"].items() if not ok) or "none"])
    out += ["### The floor claim, on the bill (F1 valid in at least 90% of shown cases, F2 silent on do-nothing cases, F3 shown for at least 25% of real savers in 8 groups and 2 sets with a median floor of 5 points, F4 abstentions, F5 groups)",
            table(["rule", "floors shown", "floor held", "real savers shown", "groups", "by set", "median floor, pts", "do-nothing cases shown", "abstains", "verdict", "gates missed"], rows), ""]
    o = b["oracle_ceiling"]
    rows = []
    for q in be.GATED:
        for s in list(SETS[:4]) + ["ALL"]:
            if s in o[q]["median_savings_width_pts"]:
                rows.append([q, s, f(o[q]["sigma_w"][s], ".3f"), o[q]["cases"][s], f(o[q]["median_savings_width_pts"][s]), f(100 * o[q]["share_at_most_30_pts"][s], ".0f") + "%"])
    out += ["### Oracle ceiling: the narrowest 90% savings range possible at this run-to-run noise (knows the task's true baseline mean)",
            table(["quantity", "set", "within-task log sd", "cases", "median savings width, pts", "share at most 30 pts"], rows), ""]
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
