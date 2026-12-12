"""Markdown tables for the round-4 result. Reads results/baseline-estimate-r4.json only.

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r4_report
"""
from __future__ import annotations

import json

from bench.optimizer_lab import baseline_estimate as be

LARGE = ("FIX-1T", "FIX-SEQ", "FIX-1RUN", "FIX-C3")


def f(x, spec=".1f"):
    return "-" if x is None else format(x, spec)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main():
    d = json.loads((be.RES / "baseline-estimate-r4.json").read_text())
    out = []
    rows = []
    for q in ("usd", "total"):
        c = d["claim_S_E8"][q]
        rows.append([q, c["verdict"], ", ".join(k for k, ok in c["gates"].items() if not ok) or "none", f(c["pooled_savings_err_pts"]["E8"]),
                     f(c["pooled_savings_err_pts"]["E0"]), f(c["pooled_savings_err_pts"]["E1w"]), f(100 * c["E8_coverage"], ".0f") + "%",
                     f"{round(c['E8u_false_savings_rate'] * c['E8u_null_cases_with_range'])}/{c['E8u_null_cases_with_range']}"])
    out += ["### Claim S, E8 (S1 tracks the better of E0 and E1w in every set, S2 not worse than E0 by more than 1 point, S3 coverage, S4 silent on do-nothing runs, S5 groups)",
            table(["quantity", "verdict", "gates missed", "E8 savings error, pts", "E0", "E1w", "E8 range covers", "E8 without the engagement rule: false savings"], rows), ""]
    rows = []
    for q in ("usd", "total"):
        for s, v in d["claim_S_E8"][q]["savings_err_pts_by_set"].items():
            rows.append([q, s, f(v["E8"]), f(v["E0"]), f(v["E1w"]), f(v["limit"]), "ok" if v["E8"] <= v["limit"] else "miss"])
    out += ["### Savings error by set, in points (S1 limit = 1.15 times the smaller of E0 and E1w)", table(["quantity", "set", "E8", "E0", "E1w", "limit", "S1"], rows), ""]
    rows = [[k, f(100 * v["mean_diff"], ".2f") + " pts", f(v["p"], ".4f"), v["bh_significant"], v["groups"]] for k, v in d["tests_E8_vs_E0"].items()]
    out += ["### E8 against E0 (cluster bootstrap over tasks, one-sided, BH over 3 tests: smallest p must be at most 0.0167; negative = E8 better)",
            table(["test", "mean error difference", "p", "BH significant", "tasks"], rows), ""]
    rows = []
    for e in ("E0", "E8"):
        for q in ("usd", "total"):
            c = d["claim_J"][e][q]
            rows.append([e, q, c["verdict"], f(100 * c["J1_share_of_cases_with_range"], ".0f") + "%", f(None if c["coverage"] is None else 100 * c["coverage"], ".0f") + "%",
                         f(c["median_log_width_ratio_vs_logt"], ".2f"), f(c["median_savings_width_pts"]), ", ".join(c["sets_with_range"])])
    out += ["### Claim J, hierarchical jackknife+ (needs 19 training tasks; J2 coverage at least 85%, J3 width at most 1.25 times the log-t range)",
            table(["estimator", "quantity", "verdict", "cases with a range", "coverage", "width ratio vs log-t", "median savings width, pts", "sets with a range"], rows), ""]
    rows = []
    for s in LARGE:
        for q in ("usd", "total", "output"):
            c = d["variance_components"][s][q]
            rows.append([s, q, c["groups"], f(c["V_B"], ".4f"), f(c["V_T"], ".4f"), f(c["C"], ".4f"), f(c["w_clipped"], ".2f"), f(c["icc_single_run"], ".2f"), f(c["sd_run_noise_log"], ".3f")])
    out += ["### The model's quantities by set (log scale): variance of the task baseline V_B, of one Carpool run V_T, their covariance C, the slope w = C/V_T, the reliability of a single run, and the run noise",
            table(["set", "quantity", "tasks", "V_B", "V_T", "C", "w", "single-run ICC", "run noise sd"], rows), ""]
    rows = []
    for q, v in d["derivation_check_P1"].items():
        for s, x in v["by_set"].items():
            rows.append([q, s, x["predicted_best"], x["realised_best"], "yes" if x["predicted_best"] == x["realised_best"] else "no",
                         " / ".join(f(x["predicted"][e], ".4f") for e in ("E0", "E1w", "E8")), " / ".join(f(x["realised_msle"][e], ".4f") for e in ("E0", "E1w", "E8"))])
        rows.append([q, "agreement", "", "", f"{v['sets_agreeing']} of {v['of']}: {'pass' if v['passes'] else 'fail'}", "", ""])
    out += ["### Derivation check P1: the model's predicted error variance against the realised leave-one-task-out mean squared log error (E0 / E1w / E8)",
            table(["quantity", "set", "predicted best", "realised best", "agree", "predicted E0 / E1w / E8", "realised E0 / E1w / E8"], rows), ""]
    rows = [[q, f(v["mean_E8_minus_E0_pts"], ".2f"), ", ".join(f(x, ".2f") for x in v["per_shuffle"]), "pass" if v["passes"] else "fail"] for q, v in d["placebo_P2"].items()]
    out += ["### Placebo P2: Carpool runs paired with the wrong task (10 shuffles); E8 minus E0 savings error, points (a gain below -1.0 would be a failure)",
            table(["quantity", "mean difference", "per shuffle", "result"], rows), ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
