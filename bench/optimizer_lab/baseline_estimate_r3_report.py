"""Markdown tables for the round-3 (fresh-task confirmation) result. Reads results/baseline-estimate-r3.json only.

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r3_report
"""
from __future__ import annotations

import json

from bench.optimizer_lab import baseline_estimate as be
from bench.optimizer_lab import baseline_estimate_r2 as r2

QTY = (("output", "output tokens"), ("total", "total tokens (input incl. cache reads + output)"), ("usd", "estimated bill (list-price equivalent)"))
ORDER = ("E0", "E1w", "E1x", "E3", "E4", "E5", "E5o", "E6", "E7")
NAMES = r2.NAMES | {"E5o": "E5 trained on the old (Opus) groups only"}


def f(x, spec=".1f"):
    return "-" if x is None else format(x, spec)


def pct(x, spec=".1f"):
    return "-" if x is None else format(100 * x, spec) + "%"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main():
    d = json.loads((be.RES / "baseline-estimate-r3.json").read_text())
    out = []
    a = d["acceptance"]
    out += ["### Round 3 runs (all accepted: tests rechecked on a fresh copy)",
            table(["arm", "runs", "accepted", "CONTINUE messages"], [[k, v["runs"], v["accepted"], v["continues"]] for k, v in a.items()]), ""]
    for q, title in QTY:
        rows = []
        for e in ORDER:
            m = d["metrics"][e][q]
            rows.append([NAMES[e], m["cases"], pct(m["rel_err_mean_abs"]), f(m["savings_err_mean_abs_pts"]), f(m["savings_err_mean_signed_pts"]),
                         pct(m["coverage"], ".0f"), f(m["savings_width_median_pts"], ".0f"),
                         f"{m['false_savings_count']}/{m['null_cases_with_interval']}",
                         pct(m["wrong_sign_rate"], ".0f") + f" of {m['wrong_sign_cases']}"])
        out += [f"### Round 3 held-out error, {title}",
                table(["estimator", "cases", "baseline error (mean abs)", "savings error, pts", "savings bias, pts", "90% range covers", "savings width, pts",
                       "false savings (null)", "wrong sign"], rows), ""]
    rows = []
    for q in ("usd", "total"):
        c = d["claim_R_E6"][q]
        rows.append([q, c["verdict"], ", ".join(k for k, ok in c["gates"].items() if not ok) or "none", f(c["oracle_median_width_pts"]), c["wrong_sign_cases"]])
    out += ["### Claim R, E6 (R1 coverage, R2 savings error, R3 width against 1.5 x oracle, R4 false savings of the ungated E6, R5 direction, R6 abstains, R7 groups, R8 beats E0 by BH)",
            table(["quantity", "verdict", "gates missed", "oracle median width, pts", "cases with a real unit saving"], rows), ""]
    rows = []
    for k, v in d["tests_E6_vs_E0"].items():
        rows.append([k, f(100 * v["mean_diff"], ".2f") + " pts", f(v["p"], ".4f"), v["bh_significant"], v["groups"]])
    out += ["### E6 against E0 (cluster bootstrap over groups, one-sided, BH over 3 tests; negative = E6 better)",
            table(["test", "mean error difference", "p", "BH significant", "groups"], rows), ""]
    rows = []
    for e, fl in d["claim_F_floor"].items():
        rows.append([NAMES[e], fl["verdict"], ", ".join(k for k, ok in fl["gates"].items() if not ok) or "none", f"{fl['null_shown']}/{fl['null_with_interval']}",
                     f"{fl['real_savers_shown']}/{fl['real_savers']}", fl["shown_groups"], f(fl["median_shown_floor_pts"]), pct(fl["valid_fraction"], ".0f")])
    out += ["### Claim F, the floor on the bill (F1 valid, F2 silent on do-nothing runs, F3 informative, F4 abstains, F5 groups)",
            table(["estimator", "verdict", "gates missed", "do-nothing runs with a floor", "real savers with a floor", "groups with a floor", "median floor, pts", "floor valid"], rows), ""]
    rows = []
    for e in ("E0", "E1x", "E4", "E5u", "E6u", "E7u"):
        for q in ("usd", "total"):
            v = d["null_view"][e][q]
            rows.append([NAMES[e], q, v["cases"], f(v["mean_est_saving_pts"]), f"{v['point_above_0']}/{v['cases']}", f"{v['point_at_least_5']}/{v['cases']}", f"{v['floor_above_0']}/{v['cases']}"])
    out += ["### Do-nothing runs (24 repeats of the default run): what each rule would print",
            table(["rule", "quantity", "cases", "mean printed saving, pts", "point saving above 0", "point saving at least 5", "floor above 0"], rows), ""]
    rows = []
    for q, title in (("usd", "bill"), ("total", "total tokens")):
        o = d["oracle_ceiling"][q]
        rows.append([title, o["cases"]["ALL"], f(o["median_savings_width_pts"]["ALL"]), pct(o["share_at_most_30_pts"]["ALL"], ".0f"), f(o["sigma_w"]["ALL"], ".3f")])
    out += ["### Oracle ceiling on the fresh groups (knows the task's baseline mean)",
            table(["quantity", "cases", "median 90% savings width, pts", "within 30 pts", "log noise sd of one run"], rows), ""]
    rows = []
    for q in ("output", "uncached", "cache_read", "total", "usd"):
        n = d["noise_floor_default_runs"][q]
        rows.append([q, n["runs"], pct(n["median_abs_rel_err"]), pct(n["mean_abs_rel_err"])])
    out += ["### Noise floor: one default run against the mean of the group's other default runs",
            table(["quantity", "runs", "median abs error", "mean abs error"], rows), ""]
    rows = []
    for k, v in d["shift"].items():
        rows.append([k, v["runs"], f(v["U_median"], ".0f"), f(v["calls_median"], ".0f"), f(v["output_median"], ".0f"), f(v["cache_read_per_call_median"], ".0f"), f(v["usd_mean"], ".3f")])
    out += ["### Model and harness shift (descriptive)",
            table(["runs from", "runs", "median uncached U", "median calls", "median output", "median cache read per call", "mean bill, USD"], rows), ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
