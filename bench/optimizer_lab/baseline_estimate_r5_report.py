"""Print the round-5 tables (markdown) from results/baseline-estimate-r5.json. Reads the committed result only.

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r5_report
"""
from __future__ import annotations

import json

from bench.optimizer_lab import baseline_estimate as be
from bench.optimizer_lab import baseline_estimate_r5 as r5

SET_ORDER = r5.SETS


def load():
    return json.loads((be.RES / "baseline-estimate-r5.json").read_text())


def cell(d, s, n, p, view, est):
    for c in d["cells"]:
        if (c["set"], c["n"], c["p"], c["view"], c["est"]) == (s, n, p, view, est):
            return c
    return None


def pct(x, digits=1):
    return "-" if x is None else f"{100 * x:.{digits}f}"


def claims_table(d):
    out = ["| claim | quantity | verdict | gates |", "|---|---|---|---|"]
    for q in r5.GATED_Q:
        h = d["claims"]["H"][q]
        out.append(f"| H (randomized holdout, difference in means) | {q} | **{h['verdict']}** | H1 coverage {pct(h['pooled_coverage'])}% (worst cell {pct(h['worst_cell_coverage'])}%) {'pass' if h['H1'] else 'FAIL'}; "
                   f"H2 false saving {pct(h['false_saving_pooled'])}% {'pass' if h['H2'] else 'FAIL'}; H3 formula within 25% in {pct(h['h3_share_within_25pct'], 0)}% of cells {'pass' if h['H3'] else 'FAIL'}; "
                   f"D1 coverage among shown {pct(h['coverage_among_shown'])}% ({h['n_shown']} shown) {'pass' if h['D1'] else 'FAIL'}; D2 {'pass' if h['D2'] else 'FAIL'} ({', '.join(h['d2_sets'])}) |")
    for v in ("H1a", "H1b"):
        for q in r5.GATED_Q:
            a = d["claims"]["A"][v][q]
            out.append(f"| A ({'cross-set ridge AIPW' if v == 'H1a' else 'own-sample AIPW'}) | {q} | **{a['verdict']}** | A1 coverage {pct(a['pooled_coverage'])}% {'pass' if a['A1'] else 'FAIL'}; "
                       f"A2 width ratio <= 0.90 in {len(a['sets_with_ratio_le_0.9'])} of 4 sets {'pass' if a['A2'] else 'FAIL'}; A3 false saving {pct(a['false_saving_pooled'])}% {'pass' if a['A3'] else 'FAIL'} |")
    for q in r5.GATED_Q:
        v = d["claims"]["V"][q]
        out.append(f"| V (vendor prior shrinkage) | {q} | **{v['verdict']}** | error {v['mae_plain_n12']:.3f} -> {v['mae_shrunk_n12']:.3f} (ratio {v['ratio']:.2f}); improved in {len(v['sets_improved'])} of {v['sets']} sets: {', '.join(v['sets_improved'])} |")
    return "\n".join(out)


def width_table(d, q):
    cols = [(n, p) for n in r5.NS for p in r5.PS]
    out = [f"Median half-width of the 90% range, in points of savings ({q}); `-` = fewer than 3 tasks in an arm.", "",
           "| set | distinct tasks | " + " | ".join(f"n={n}, p={p}" for n, p in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for s in SET_ORDER:
        g = {"PUB-HELP": 2, "PUB-NULL": 2, "FIX-1T": 12, "FIX-SEQ": 6, "FIX-1RUN": 24, "FIX-C3": 24}[s]
        row = []
        for n, p in cols:
            c = cell(d, s, n, p, "real", "H0")
            row.append("-" if not c or not c[q]["n_ok"] else pct(c[q]["median_half"]))
        out.append(f"| {s} | {g} | " + " | ".join(row) + " |")
    return "\n".join(out)


def power_table(d, q):
    out = [f"Share of experiments whose 90% range lies entirely above 0 ({q}); with true saving 0 this is the false-saving rate.", "",
           "| set | full-data saving % | view | n=12 | n=24 | n=48 |", "|---|---|---|---|---|---|"]
    for s in SET_ORDER:
        for view in ("real", "aa", "repeat"):
            vals = []
            for n in (12, 24, 48):
                c = cell(d, s, n, 0.5, view, "H0")
                vals.append("-" if not c or not c[q]["n_ok"] else pct(c[q]["n_false"] / c[q]["n_ok"]))
            if all(v == "-" for v in vals):
                continue
            out.append(f"| {s} | {pct(d['set_saving'][s][q])} | {view} | " + " | ".join(vals) + " |")
    return "\n".join(out)


def quantity_table(d):
    out = ["n = 24, p = 0.5: full-data saving and median half-width of the 90% range (points), one quantity per column; coverage in brackets.", "",
           "| set | " + " | ".join(r5.Q) + " |", "|---|" + "---|" * len(r5.Q)]
    for s in SET_ORDER:
        c = cell(d, s, 24, 0.5, "real", "H0")
        out.append(f"| {s} | " + " | ".join(f"{pct(d['set_saving'][s][q])} +-{pct(c[q]['median_half'])} ({c[q]['n_cov'] / c[q]['n_ok']:.2f})" for q in r5.Q) + " |")
    return "\n".join(out)


def adjustment_table(d):
    out = ["Paired half-width ratio (variant over difference in means), median over experiments, n = 24, p = 0.5; below 1 means narrower. rho^2 = squared correlation of the feature model with the group means.", "",
           "| set | H1a usd | H1a total | H1b usd | H1b total | rho^2 usd (cand / base) | width ratio predicted by 1 - rho^2 (usd) |", "|---|---|---|---|---|---|---|"]
    for s in r5.FIXTURE_SETS:
        vals = []
        for v in ("H1a", "H1b"):
            c = cell(d, s, 24, 0.5, "real", v)
            vals += [f"{c['ratio_vs_h0'][q]:.2f}" for q in r5.GATED_Q]
        r = d["rho_check"][s]["usd"]
        out.append(f"| {s} | " + " | ".join(vals) + f" | {r['rho2_cand']:.2f} / {r['rho2_base']:.2f} | {r['predicted_width_ratio']:.2f} |")
    return "\n".join(out)


def vendor_table(d):
    out = ["Vendor prior (leave-one-set-out), n = 12, p = 0.5: mean absolute error of the log ratio, plain then shrunk; w = mean weight kept on the user's own data.", "",
           "| set | usd plain -> shrunk (w) | total plain -> shrunk (w) |", "|---|---|---|"]
    for s in SET_ORDER:
        v = d["vendor"].get(s, {}).get("12", {})
        out.append(f"| {s} | " + " | ".join(f"{v[q]['mae_plain']:.3f} -> {v[q]['mae_shrunk']:.3f} ({v[q]['mean_weight']:.2f})" for q in r5.GATED_Q) + " |")
    # post-hoc robustness: leave out the noisiest set
    ph = []
    for q in r5.GATED_Q:
        rest = [d["vendor"][s]["12"][q] for s in SET_ORDER if s != "PUB-NULL" and s in d["vendor"]]
        plain = sum(x["mae_plain"] for x in rest) / len(rest)
        shr = sum(x["mae_shrunk"] for x in rest) / len(rest)
        ph.append(f"{q}: {plain:.3f} -> {shr:.3f} (ratio {shr / plain:.2f})")
    out += ["", "Post-hoc check, not registered: the same comparison without PUB-NULL (the set with the largest spread): " + "; ".join(ph) + "."]
    return "\n".join(out)


def planning_table(d):
    out = ["Tasks needed (formula of addendum F, normal quantile 1.645; add about 3 for the t quantile) for a 90% half-width of 10 and 5 points, from each set's own single-run cv.", "",
           "| set | quantity | saving % | cv Carpool | cv baseline | +-10, p=0.5 | +-10, p=0.75 | +-5, p=0.5 | +-5, p=0.75 |", "|---|---|---|---|---|---|---|---|---|"]
    for s in SET_ORDER:
        for q in r5.GATED_Q:
            x = d["planning"][s][q]
            out.append(f"| {s} | {q} | {pct(x['saving'])} | {x['cv_cand']:.2f} | {x['cv_base']:.2f} | " + " | ".join(f"{x[k]:.0f}" for k in ("tasks_for_10pts_p50", "tasks_for_10pts_p75", "tasks_for_5pts_p50", "tasks_for_5pts_p75")) + " |")
    return "\n".join(out)


def main():
    d = load()
    print("## Claims\n\n" + claims_table(d))
    for q in r5.GATED_Q:
        print(f"\n## Width ({q})\n\n" + width_table(d, q))
    for q in r5.GATED_Q:
        print(f"\n## Detection and false saving ({q})\n\n" + power_table(d, q))
    print("\n## Quantities kept apart\n\n" + quantity_table(d))
    print("\n## Adjustment\n\n" + adjustment_table(d))
    print("\n## Vendor prior\n\n" + vendor_table(d))
    print("\n## Planning\n\n" + planning_table(d))


if __name__ == "__main__":
    main()
