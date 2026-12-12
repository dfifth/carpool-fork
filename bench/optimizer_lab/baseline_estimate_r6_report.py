"""Print the round-6 tables (markdown) from results/baseline-estimate-r6.json. Reads the committed result only.

    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r6_report
"""
from __future__ import annotations

import json
import math

from bench.optimizer_lab import baseline_estimate as be
from bench.optimizer_lab import baseline_estimate_r6 as r6

POPS = list(r6.SETS) + ["MIX-FIX", "MIX-ALL"]


def load():
    return json.loads((be.RES / "baseline-estimate-r6.json").read_text())


def pct(x, digits=1):
    return "-" if x is None else f"{100 * x:.{digits}f}"


def rate(a, b):
    return a / b if b else None


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def claims_table(d):
    c, rows = d["claims"], []
    for sch in ("exact", "coin"):
        for q in r6.GATED_Q:
            x = c["G0"][sch][q]
            rows.append([f"G0 population truth, {sch} assignment", q, x["verdict"],
                         f"coverage {pct(x['pooled_coverage'])}% (worst cell {pct(x['worst_cell_coverage'])}%), false saving {pct(x['false_saving_pooled'])}%, "
                         f"coverage among shown {pct(x['coverage_among_shown'])}% ({x['n_shown']} shown)"])
    for q in r6.GATED_Q:
        x = c["G1"][q]
        rows.append(["G1a continuous checking inflates false savings", q, x["G1a"], f"ever-false {pct(x['P1_ever_false_null'])}% (display rule on: {pct(x['P1_display_ever_false_null'])}%), ever-miss {pct(x['P1_ever_miss_nonnull'])}%"])
        rows.append(["G1b three announced looks, union bound (P3)", q, x["G1b_schedule_P3"], f"ever-false {pct(x['P3']['ever_false_null'])}%, ever-miss {pct(x['P3']['ever_miss_nonnull'])}%"])
        rows.append(["G1c continuous, mixture-shaped multiplier (P4)", q, x["G1c_sequence_P4"],
                     f"ever-false {pct(x['P4']['ever_false_null'])}%, ever-miss {pct(x['P4']['ever_miss_nonnull'])}%, width {x['P4_width_ratio_n48_median']:.2f}x at n=48"])
    for q in r6.GATED_Q:
        x = c["G2"][q]
        rows.append(["G2a random assignment under drift (x2)", q, x["G2a_randomization_survives_drift"],
                     f"coverage {pct(x['G2a_detail']['pooled_coverage'])}%, false saving {pct(x['G2a_detail']['false_saving_pooled'])}%"])
        rows.append(["G2b before/after under drift (x1.5, n=24)", q, x["G2b_before_after_fails"], f"A/A false signal {pct(x['before_after_false_signal_rate_logx1.5_n24'])}%"])
    for q in r6.GATED_Q:
        x = c["G3"][q]
        rows.append(["G3a by assignment covers the policy truth", q, x["G3a_itt_covers_policy"], f"coverage {pct(x['itt_coverage_of_policy_truth'])}%"])
        rows.append(["G3b as-treated is biased (o=0.5)", q, x["G3b_as_treated_biased"], f"coverage of the full effect {x['as_treated_coverage_of_full_effect_o05'] * 100:.2f}% (gate: below 80%)"])
    for name in c["G4"]:
        for q in r6.GATED_Q:
            x = c["G4"][name][q]
            rows.append([f"G4 varied tasks, {name}", q, x["verdict"],
                         f"coverage {pct(x['pooled_coverage'])}% (worst {pct(x['worst_cell_coverage'])}%), false saving {pct(x['false_saving_pooled'])}%, "
                         f"formula within 25% in {pct(x['formula_share_within_25pct'], 0)}% of cells; coverage among shown {pct(x['coverage_among_shown'])}% ({x['n_shown']} shown)"])
    g5 = c["G5"]
    rows.append(["G5a simulator with known truth (sigma 0.3, 0.8)", "-", g5["G5a"], f"heavy tail (sigma 1.2, n=24): coverage {pct(g5['G5b_heavy_tail_n24_coverage'])}%"])
    return table(["claim", "quantity", "verdict", "numbers"], rows)


def g0_table(d):
    rows = []
    for s in r6.SETS:
        r = []
        for q in r6.GATED_Q:
            cs = [c for c in d["g0"] if c["pop"] == s and c["scheme"] == "coin" and c["n"] == 24 and c["p"] == 0.5 and c["view"] == "real"]
            x = cs[0]["stats"][q] if cs else None
            r += [pct(rate(x["n_cov"], x["n_ok"])), pct(x["median_half"])] if x else ["-", "-"]
        nulls = [c["stats"]["usd"] for c in d["g0"] if c["pop"] == s and c["scheme"] == "coin" and c["n"] >= 12 and c["view"] == "aa"]
        r.append(pct(rate(sum(x["n_false"] for x in nulls), sum(x["n_ok"] for x in nulls))))
        rows.append([s] + r)
    return table(["set (coin, n=24, p=0.5)", "bill coverage %", "bill half-width pts", "total coverage %", "total half-width pts", "A/A false saving % (bill)"], rows)


def g0_abstain(d):
    rows = []
    for n in r6.NS_G0:
        for p in r6.PS:
            for sch in ("exact", "coin"):
                cs = [c["stats"]["usd"] for c in d["g0"] if c["scheme"] == sch and c["n"] == n and c["p"] == p and c["view"] == "real"]
                rows.append([n, p, sch, pct(rate(sum(x["n_ok"] for x in cs), sum(x["draws"] for x in cs)), 0)])
    return table(["n", "p", "assignment", "share of experiments that show a range %"], rows)


def g1_table(d):
    rows = []
    for q in r6.GATED_Q:
        x = d["claims"]["G1"][q]
        for pol, name in (("P0", "one look at n=24"), ("P1", "every session (pointwise)"), ("P2", "looks at 24, 48, 96 (pointwise)"),
                          ("P3", "looks at 24, 48, 96 (union bound)"), ("P4", "every session (mixture-shaped)")):
            if pol == "P1":
                rows.append([q, f"{pol} {name}", pct(x["P1_ever_false_null"]), pct(x["P1_ever_miss_nonnull"]), "-", "-"])
                continue
            y = x[pol]
            rows.append([q, f"{pol} {name}", pct(y["ever_false_null"]), pct(y["ever_miss_nonnull"]),
                         pct(max(v for v in y["per_pop_false"].values() if v is not None)), pct(max(v for v in y["per_pop_miss"].values() if v is not None))])
    return table(["quantity", "policy", "ever-false % (null paths)", "ever-miss % (real paths)", "worst population false %", "worst population miss %"], rows)


def g1_pointwise(d):
    rows = []
    for q in r6.GATED_Q:
        for n in r6.LOOKS:
            sel = [r["res"]["P1"][q] for r in d["g1"] if r["view"] == "real" and not r["res"]["P1"][q]["null"]]
            m = sum(x[f"miss_at_{n}"] for x in sel)
            v = sum(x[f"valid_at_{n}"] for x in sel)
            hp = [r["res"]["median_half_pointwise"][q][str(n)] for r in d["g1"] if r["view"] == "real" and r["pop"] in ("FIX-C3", "FIX-1RUN", "MIX-FIX")]
            wr = [r["res"]["width_ratio_p4_over_pointwise"][q][str(n)] for r in d["g1"] if r["view"] == "real"]
            wr = sorted(x for x in wr if x is not None)
            rows.append([q, n, pct(rate(m, v)), "/".join(pct(x) for x in hp), f"{wr[len(wr) // 2]:.2f}" if wr else "-"])
    return table(["quantity", "look at n =", "pointwise miss % at that look (real paths)", "pointwise half-width pts: FIX-C3 / FIX-1RUN / MIX-FIX", "P4 over pointwise width (median)"], rows)


def g1_pops(d):
    rows = []
    q = "usd"
    x = d["claims"]["G1"][q]
    for p in POPS:
        rows.append([p] + [pct(x[pol]["per_pop_false"].get(p)) + " / " + pct(x[pol]["per_pop_miss"].get(p)) for pol in ("P2", "P3", "P4")])
    return table(["population (bill): ever-false % / ever-miss %", "P2 pointwise looks", "P3 union bound", "P4 mixture-shaped"], rows)


def g2_table(d):
    rows = []
    for q in r6.GATED_Q:
        for scheme in r6.SCHEMES:
            for delta in r6.DELTAS:
                for n in r6.NS_G2:
                    aa = [c["stats"][q] for c in d["g2"] if c["scheme"] == scheme and abs(c["delta"] - delta) < 1e-9 and c["n"] == n and c["view"] == "aa"]
                    real = [c["stats"][q] for c in d["g2"] if c["scheme"] == scheme and abs(c["delta"] - delta) < 1e-9 and c["n"] == n and c["view"] == "real"
                            and abs(c["stats"][q]["truth"]) > r6.NEAR_ZERO]
                    sig = rate(sum(x["n_false"] + x["n_false_loss"] for x in aa), sum(x["n_ok"] for x in aa))
                    cov = rate(sum(x["n_cov"] for x in real), sum(x["n_ok"] for x in real))
                    bias = sorted(x["median_bias"] for x in real)
                    rows.append([q, scheme, f"x{math.exp(delta):.2f}", n, pct(sig), pct(cov), f"{100 * bias[len(bias) // 2]:+.1f}"])
    return table(["quantity", "assignment", "drift over the experiment", "n", "A/A false signal %", "coverage % (real, non-null)", "median bias pts"], rows)


def g3_table(d):
    rows = []
    for name in list(r6.FIXTURE_SETS) + ["MIX-FIX", "MIX-ALL"]:
        for o in (0.2, 0.5):
            cs = [c for c in d["g3"] if c["pop"] == name and c["o"] == o and c["n"] == 24]
            if not cs:
                continue
            c = cs[0]
            q = "usd"
            a, b, e = c["itt_vs_policy"][q], c["at_vs_full"][q], c["itt_vs_full"][q]
            dil = c["truth_itt"][q] / c["truth_full"][q] if c["truth_full"][q] else None
            rows.append([name, o, f"{100 * c['truth_full'][q]:.1f}", f"{100 * c['truth_itt'][q]:.1f}", "-" if dil is None else f"{dil:.2f}",
                         pct(rate(a["n_cov"], a["n_ok"]), 0), pct(rate(e["n_cov"], e["n_ok"]), 0), pct(rate(b["n_cov"], b["n_ok"]), 0), f"{100 * b['median_bias']:+.1f}",
                         pct(c["override_share_of_holdout"], 0)])
    return table(["population (bill, n=24)", "override prob.", "full saving %", "policy saving %", "policy / full", "by-assignment covers policy %",
                  "by-assignment covers full %", "as-treated covers full %", "as-treated bias pts", "override share of holdout %"], rows)


def g4_table(d):
    rows = []
    pl = d["planning"]
    for name in ("MIX-FIX", "MIX-ALL"):
        for q in r6.GATED_Q:
            for p in r6.PS:
                for n in r6.NS_G4:
                    cs = [c for c in d["g4"] if c["pop"] == name and c["n"] == n and c["p"] == p and c["view"] == "real"]
                    if not cs:
                        continue
                    x = cs[0]["stats"][q]
                    an = cs[0]["analytic"][q]
                    rows.append([name, q, n, p, pct(rate(x["n_cov"], x["n_ok"])), pct(x["median_half"]), pct(an), pct(rate(x["n_shown"], x["draws"]), 0), pct(rate(x["n_cov_shown"], x["n_shown"]))])
    t1 = table(["population", "quantity", "n", "p", "coverage %", "median half-width pts", "formula pts", "share shown %", "coverage among shown %"], rows)
    rows2 = []
    for name in ("MIX-FIX", "MIX-ALL") + tuple(r6.SETS):
        for q in r6.GATED_Q:
            x = pl[name][q]
            rows2.append([name, q, pct(x["saving"]), f"{x['cv_cand']:.2f}/{x['cv_base']:.2f}", f"{x['sessions_for_10pts_p50']:.0f}", f"{x['sessions_for_5pts_p50']:.0f}",
                          f"{x['sessions_for_10pts_p75']:.0f}"])
    t2 = table(["population", "quantity", "saving %", "session cv (Carpool/holdout)", "sessions for +-10 pts (p=0.5)", "for +-5 pts (p=0.5)", "for +-10 pts (p=0.75)"], rows2)
    return t1 + "\n\n" + t2


def g5_table(d):
    rows = [[c["sigma_task"], f"{c['cv']:.2f}", c["R"], c["n"], pct(c["coverage"]), pct(c["false_saving"]), pct(c["median_half"]), pct(c["analytic_half"])] for c in d["g5"]]
    return table(["task-size sigma", "cv of a session", "R (cost ratio)", "n", "coverage %", "range above 0 % (detection if R<1, false saving if R=1)",
                  "median half-width pts", "formula pts"], rows)


def main():
    d = load()
    for title, fn in (("Claims", claims_table), ("G0 per set (population truth)", g0_table), ("G0 share of experiments that show a range", g0_abstain),
                      ("G1 policies", g1_table), ("G1 by look", g1_pointwise), ("G1 per population", g1_pops), ("G2 drift and order", g2_table),
                      ("G3 overrides", g3_table), ("G4 varied tasks", g4_table), ("G5 known truth", g5_table)):
        print(f"### {title}\n\n{fn(d)}\n")


if __name__ == "__main__":
    main()
