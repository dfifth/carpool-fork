"""Prints the round-9 tables (R9-1 to R9-5) as markdown from the committed results (aggregates only; no raw data needed).

    PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r9_report
"""
from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
FIXTURE_SD = (0.07, 0.12)       # sd of log U between repeated one-task fixture runs (rounds 3 and 8), for contrast


def pct(x, d=0):
    return "-" if x is None else f"{100 * x:.{d}f}%"


def f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def tables(r, aa):
    ho, cl, out = r["held_out"], r["claims"], []
    d = r["data"]
    out += ["### R9-1 Data and split (public OpenHands trajectories; proxies = characters / 4)", "",
            "| item | value |", "|---|---|",
            f"| trajectories / issues / repositories | {d['trajectories']} / {d['tasks']} / {d['repos']} |",
            f"| development repositories ({len(r['split']['development_repos'])}) | {', '.join(r['split']['development_repos'])} |",
            f"| held-out repositories ({len(r['split']['held_out_repos'])}) | {', '.join(r['split']['held_out_repos'])} |",
            f"| training runs / held-out runs (gpt-4o, 50 iterations, at least 5 turns) | {d['train_runs']} / {d['held_out_runs']} |",
            f"| aborted runs (under 5 turns), gpt-4o 50 / all configurations | {pct(r['aborted_share']['gpt4o_50'], 1)} / {pct(r['aborted_share']['all_configs'], 1)} |", ""]
    out += ["### R9-2 Held-out error of each predictor (log scale; ratio error = median |exp(pred - y) - 1|)", "",
            "| target | predictor | mean abs log error | R2 | median ratio error |", "|---|---|---|---|---|"]
    for t, name in (("y_out", "output"), ("y_tot", "total")):
        for k, lab in (("P0", "P0 training median"), ("P1", "P1 issue length"), ("P2", "P2 TF-IDF ridge"), ("O", "O other runs of the issue (oracle)")):
            m = ho[t][k]
            out.append(f"| {name} | {lab} | {f(m['mae_log'], 3)} | {f(m['r2'], 3)} | {pct(m['median_ratio_err'])} |")
    out += ["", f"Gates: M1 (P2 at least 10% below P0 on both targets): **{'holds' if cl['m1']['holds'] else 'fails'}** "
            f"(gain {pct(cl['m1']['mae_gain_of_P2_over_median']['y_out'], 1)} output, {pct(cl['m1']['mae_gain_of_P2_over_median']['y_tot'], 1)} total). "
            f"M2 (best median ratio error at most 30%): **{'holds' if cl['m2']['holds'] else 'fails'}** "
            f"({pct(cl['m2']['best_median_ratio_error']['y_out'])} output, {pct(cl['m2']['best_median_ratio_error']['y_tot'])} total). "
            f"Verdict: **{cl['verdict']}**.", ""]
    out += ["### R9-3 Why: the spread between runs of the same issue (held-out, issues with at least 2 runs)", "",
            "| target | issues | within-issue sd (log) | between-issue sd | ICC (most a task-level model can explain) |", "|---|---|---|---|---|"]
    for t, name in (("y_out", "output"), ("y_tot", "total")):
        v = ho[t]["variance"]
        out.append(f"| {name} | {v['tasks']} | {f(v['within_sd'])} | {f(v['between_sd'])} | {f(v['icc'], 2)} |")
    out += ["", f"For contrast, the sd of log U between repeated one-task fixture runs is {FIXTURE_SD[0]} to {FIXTURE_SD[1]}.", ""]
    if "configuration_effect" in aa:
        ce = aa["configuration_effect"]
        out += ["Configuration gap found after scoring (the two runs of an issue are mostly one of each sampling configuration, t0 and t1):", "",
                "| target | issues with both | mean log gap t1 - t0 | sd of the gap | within-issue sd if independent |", "|---|---|---|---|---|"]
        for t, name in (("y_out", "output"), ("y_tot", "total")):
            c = ce[t]
            out.append(f"| {name} | {c['tasks']} | {f(c['mean_log_gap'], 3)} | {f(c['sd_of_gap'])} | {f(c['within_sd_if_independent'])} |")
        out.append("")
    out += ["### R9-4 By held-out repository (median ratio error, output | total; P0 median against P2 text model)", "",
            "| repository | runs | P0 output | P2 output | P0 total | P2 total |", "|---|---|---|---|---|---|"]
    for repo, e in sorted(r["held_out_by_repo"].items()):
        out.append(f"| {repo} | {e['runs']} | {pct(e['y_out']['P0']['median_ratio_err'])} | {pct(e['y_out']['P2']['median_ratio_err'])} | "
                   f"{pct(e['y_tot']['P0']['median_ratio_err'])} | {pct(e['y_tot']['P2']['median_ratio_err'])} |")
    out.append("")
    out += ["### R9-5 Post hoc, not gated: two runs of the same k tasks, no treatment (A/A on real tasks)", "",
            f"{aa['data']['tasks_with_2_runs']} held-out issues with at least 2 runs, one pair each; 5,000 sets of k issues of one repository. "
            "'False 15%' = share of sets where the second run looks at least 15% cheaper.", "",
            "| quantity | k | median abs error | 90th percentile | false 15% | false 30% | ratio 5%-95% |", "|---|---|---|---|---|---|---|"]
    blocks = [("as run", aa)] + ([("setting-adjusted", aa["setting_adjusted"])] if "setting_adjusted" in aa else [])
    for lab, b in blocks:
        for name in ("output", "total"):
            for k in aa["ks"]:
                s = b[name][str(k)]
                if s:
                    out.append(f"| {name}, {lab} | {k} | {pct(s['median_abs_error'])} | {pct(s['p90_abs_error'])} | {pct(s['false_saving_15'], 1)} | "
                               f"{pct(s['false_saving_30'], 1)} | {f(s['ratio_q05'])} to {f(s['ratio_q95'])} |")
    return "\n".join(out)


def main():
    r = json.loads((RESULTS / "baseline-estimate-r9.json").read_text())
    aa = json.loads((RESULTS / "baseline-estimate-r9-aa.json").read_text())
    print(tables(r, aa))


if __name__ == "__main__":
    main()
