"""Print the tables of results/baseline-estimate.json as Markdown (aggregates only).

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_report
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .baseline_estimate import ESTIMATORS, RES, SETS

NAMES = {"E0": "E0 historical median", "E1w": "E1w paired ratio (same set)", "E1x": "E1x paired ratio (other sets)",
         "E2": "E2 task-aware", "E3": "E3 hybrid E0+E1w", "E4": "E4 engagement-gated ratio"}


def f(x, spec=".1f", none="-"):
    return none if x is None else format(x, spec)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main(path: Path = RES / "baseline-estimate.json"):
    r = json.loads(path.read_text())
    out = []
    ds = r["dataset"]
    out += ["### Data and the measured effect in each set (descriptive)",
            table(["set", "groups", "runs", "saving in output", "in cache reads", "in uncached input", "in total tokens", "in bill", "base total CV"],
                  [[s, ds[s]["groups"], ds[s]["runs"]] + [f(ds[s][f"saving_{q}_pct"]) + "%" for q in ("output", "cache_read", "uncached", "total", "usd")]
                   + [f(ds[s]["base_total_cv_median"], ".2f")] for s in SETS]), ""]
    out += ["### Reproduction of the reported ratio-method numbers", table(
        ["set", "cases", "output error (mean abs, relative)", "direction wrong, total-token ratio", "direction wrong, output-only ratio"],
        [[s, v["cases"], f(100 * v["output_mean_abs_rel_err"]) + "%", v["direction_wrong_total_ratio"], v["direction_wrong_output_only_ratio"]]
         for s, v in r["reproduction"].items()]), ""]
    for q, title in (("output", "output tokens"), ("cache_read", "cached input read (descriptive: not gated)"),
                     ("uncached", "uncached input incl. cache writes, plus output (descriptive: not gated)"),
                     ("total", "total tokens (input incl. cache reads + output)"), ("usd", "estimated bill")):
        rows = []
        for e in ESTIMATORS:
            m = r["metrics"][e].get(q)
            if not m:
                continue
            p = m["pooled"]
            rows.append([NAMES[e], p["cases"], f(100 * p["rel_err_mean_abs"]) + "%", f(100 * p["rel_err_mean_signed"]) + "%",
                         f(p["savings_err_mean_abs_pts"]), f(p["savings_err_mean_signed_pts"]), f(100 * p["abstain_rate"], ".0f") + "%",
                         f(None if p["coverage"] is None else 100 * p["coverage"], ".0f") + "%", f(p["ratio_width_median"], ".2f"),
                         f(p["savings_width_median_pts"], ".0f"),
                         f"{p['false_savings_count']}/{p['null_cases_with_interval']}",
                         f(None if p["wrong_sign_rate"] is None else 100 * p["wrong_sign_rate"], ".0f") + f"% of {p['wrong_sign_cases']}"])
        out += [f"### Held-out error, {title}",
                table(["estimator", "cases", "baseline error (mean abs)", "(signed)", "savings error, pts (mean abs)", "(signed)", "abstains",
                       "90% interval coverage", "interval width (upper/lower)", "savings width, pts", "false savings (null cases)", "wrong sign"], rows), ""]
    rows = []
    for e in ESTIMATORS[1:]:
        for q in ("total", "usd"):
            v = r["verdicts"][e].get(q)
            if v:
                rows.append([NAMES[e], q, v["verdict"], ", ".join(k.split("_")[0] for k, ok in v["gates"].items() if not ok and k != "d_beats_E0_point") or "none"])
    for q in ("total", "usd"):
        v = r["verdicts"]["E0"].get(q)
        if v:
            rows.append([NAMES["E0"], q, "COMPARATOR", ", ".join(k.split("_")[0] for k, ok in v["gates"].items() if not ok) or "none"])
    out += ["### Verdicts and the gates each estimator misses (a coverage, b savings error, c false savings, d beats E0, e width, f direction, g abstains, h groups)",
            table(["estimator", "quantity", "verdict", "gates missed"], rows), ""]
    out += ["### Comparison with E0 (cluster bootstrap over groups; BH over 15 tests)",
            table(["test", "mean error difference (negative = better than E0)", "p (one-sided)", "BH significant", "groups"],
                  [[k.replace("|", ": "), f(v["mean_diff"] * (100 if "savings" in k else 100), ".2f") + (" pts" if "savings" in k else " pts of relative error"),
                    f(v["p"], ".4f"), v["bh_significant"], v["groups"]] for k, v in r["tests_vs_E0"].items()]), ""]
    # near-zero and null cases, including a rule that prints the point estimate without an interval
    cs = r["cases"]
    rows = []
    for e in ESTIMATORS:
        for q in ("total", "usd"):
            nul = [c for c in cs if c["est"] == e and c["q"] == q and c["null"]]
            if not nul:
                continue
            iv = [c for c in nul if not c["abstain"]]
            rows.append([NAMES[e], q, len(nul), f(100 * float(np.mean([c["s_pred"] for c in nul])), ".1f"),
                         f"{sum(c['s_pred'] > 0 for c in nul)}/{len(nul)}", f"{sum(c['s_pred'] >= 0.05 for c in nul)}/{len(nul)}",
                         f"{sum(c['s_lo'] > 0 for c in iv)}/{len(iv)}"])
    out += ["### Null cases (Carpool did nothing: PUB-NULL, and repeats of the default run): what each rule would print",
            table(["estimator", "quantity", "null cases", "mean estimated saving, pts", "point estimate above 0", "point estimate at least 5 pts",
                   "interval lower limit above 0 (of those with an interval)"], rows), ""]
    rows = []
    for e in ("E0", "E1w", "E1x", "E3", "E4"):
        for q in ("total", "usd"):
            row = [NAMES[e], q]
            for s in SETS:
                m = r["metrics"][e][q]["by_set"].get(s)
                row.append("-" if not m else f"{m['savings_err_mean_abs_pts']:.1f}" + ("" if m["coverage"] is None else f" / {100 * m['coverage']:.0f}%"))
            rows.append(row)
    out += ["### Savings error in points / interval coverage, by set", table(["estimator", "quantity"] + list(SETS), rows), ""]
    fs = r["family_split"]
    rows = []
    for e in ("E1x", "E4", "E2"):
        for q in ("output", "total", "usd"):
            m = fs[e].get(q)
            if m:
                rows.append([NAMES[e], q, m["cases"], f(100 * m["rel_err_mean_abs"]) + "%", f(m["savings_err_mean_abs_pts"]),
                             f(None if m["coverage"] is None else 100 * m["coverage"], ".0f") + "%", f(m["savings_width_median_pts"], ".0f"),
                             f"{m['false_savings_count']}/{m['null_cases_with_interval']}"])
    out += ["### Leave one family out (secondary split)",
            table(["estimator", "quantity", "cases", "baseline error", "savings error, pts", "coverage", "savings width, pts", "false savings"], rows), ""]
    if r.get("history"):
        rows = []
        for e, byq in r["history"].items():
            for q, curve in byq.items():
                for n, v in curve.items():
                    if v:
                        rows.append([NAMES[e], q, n, v["cases"], f(100 * v["abstain_rate"], ".0f") + "%",
                                     f(None if v["coverage"] is None else 100 * v["coverage"], ".0f") + "%",
                                     f(v["median_width_over_point"], ".2f"), f(v["savings_err_mean_abs_pts"])])
        out += ["### History size, pooled over the fixture sets (case mix changes with n: sets drop out when their pool is smaller than n, so do not read this as a learning curve)",
                table(["estimator", "quantity", "groups", "cases", "abstains", "coverage", "median interval width / point", "savings error, pts"], rows), ""]
        rows = []
        for e, byq in r["history"].items():
            for q, curve in byq.items():
                for n, v in curve.items():
                    for k, w in ((v or {}).get("by_set") or {}).items():
                        rows.append([NAMES[e], q, k, n, w["cases"], f(100 * w["abstain_rate"], ".0f") + "%",
                                     f(None if w["coverage"] is None else 100 * w["coverage"], ".0f") + "%",
                                     f(w["median_savings_width_pts"], ".0f"), f(w["savings_err_mean_abs_pts"])])
        rows.sort(key=lambda x: (x[0], x[1], x[2], int(x[3])))
        out += ["### History size per set (the same cases at every n within a set)",
                table(["estimator", "quantity", "set", "groups", "cases", "abstains", "coverage", "median savings width, pts (gate 30)", "savings error, pts"], rows), ""]
    nf = r["noise_floor"]
    out += ["### Noise floor: predict one run from the mean of the other runs of the same task (groups with 3 or more runs)",
            table(["arm", "quantity", "runs", "mean abs relative error", "median"],
                  [[arm, q, v["runs"], f(100 * v["mean_abs_rel_err"]) + "%", f(100 * v["median_abs_rel_err"]) + "%"]
                   for arm, d in nf.items() for q, v in d.items()]), ""]
    print("\n".join(out))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RES / "baseline-estimate.json")
