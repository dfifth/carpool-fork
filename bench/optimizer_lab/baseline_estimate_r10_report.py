"""Prints the round-10 tables (R10-1 to R10-5) as markdown from the committed result (aggregates only).

    PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r10_report
"""
from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
NAMES = {"P0": "P0 training median", "P1": "P1 prompt-length slope", "P2": "P2 TF-IDF ridge", "P3": "P3 gradient boosting (LightGBM)",
         "P4": "P4 frozen embedding + ridge", "P5": "P5 small neural net on the embedding", "P6": "P6 nearest neighbours on the embedding",
         "P7": "P7 mean of P2, P3, P4, P5"}


def pct(x, d=0):
    return "-" if x is None else f"{100 * x:.{d}f}%"


def f(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def tables(r):
    cl, ev, out = r["claims"], r["held_out"], []
    d = r["data"]
    out += ["### R10-1 Data and split (public Claude Code transcripts, real usage records; the model in them is not Claude)", "",
            "| item | value |", "|---|---|",
            f"| sessions scored / dropped (no usage or no prompt) | {d['sessions']} / {d['dropped_without_usage_or_prompt']} |",
            f"| development categories ({len(r['split']['development_categories'])}) | {', '.join(r['split']['development_categories'])} ({d['dev_sessions']} sessions) |",
            f"| held-out categories ({len(r['split']['held_out_categories'])}) | {', '.join(r['split']['held_out_categories'])} ({d['held_out_sessions']} sessions) |",
            f"| sd of the log target in the held-out sessions, output / total | {f(d['sd_of_log_output_held_out'], 2)} / {f(d['sd_of_log_total_held_out'], 2)} |", ""]
    out += ["### R10-2 Selection on the development categories only (leave one category out; mean absolute log error over both targets)", "",
            "| model | hyperparameter chosen | dev error |", "|---|---|---|"]
    for k in ["P0"] + [n for n in NAMES if n != "P0"]:
        e = r["dev_selection"][k]
        out.append(f"| {NAMES[k]}{' **(chosen)**' if k == cl['chosen'] else ''} | {e['hp'] if e['hp'] is not None else '-'} | {f(e['dev_loco_mae'])} |")
    out.append("")
    out += ["### R10-3 Held-out categories, every model (log scale; the gates apply to the chosen one only)", "",
            "| target | model | mean abs log error | R2 | Spearman | median ratio error |", "|---|---|---|---|---|---|"]
    for t, name in (("y_out", "output"), ("y_tot", "total")):
        for k in NAMES:
            m = ev[t][k]
            out.append(f"| {name} | {NAMES[k]}{' (chosen)' if k == cl['chosen'] else ''} | {f(m['mae_log'])} | {f(m['r2'], 2)} | {f(m['spearman'], 2)} | {pct(m['median_ratio_err'])} |")
    g1, g2 = cl["m1"]["mae_gain_over_median"], cl["m2"]["median_ratio_error"]
    out += ["", f"Chosen on the development categories: **{NAMES[cl['chosen']]}**. M1 (at least 10% below the median on both targets): **{'holds' if cl['m1']['holds'] else 'fails'}** "
            f"(gain {pct(g1['y_out'], 1)} output, {pct(g1['y_tot'], 1)} total). M2 (median ratio error at most 30%): **{'holds' if cl['m2']['holds'] else 'fails'}** "
            f"({pct(g2['y_out'])} output, {pct(g2['y_tot'])} total). Verdict: **{cl['verdict']}**.", ""]
    out += ["### R10-4 The chosen model by held-out category", "",
            "| category | sessions | output: R2 | output: median ratio error | total: R2 | total: median ratio error |", "|---|---|---|---|---|---|"]
    for c, e in sorted(r["chosen_by_category"].items()):
        out.append(f"| {c} | {e['sessions']} | {f(e['y_out']['r2'], 2)} | {pct(e['y_out']['median_ratio_err'])} | {f(e['y_tot']['r2'], 2)} | {pct(e['y_tot']['median_ratio_err'])} |")
    out.append("")
    nz = r.get("noise_floor_real_claude_code")
    if nz:
        out += ["### R10-5 Run-to-run noise of real Claude Code runs (descriptive, never gated): sessions with an identical first prompt and the same model", "",
                "| item | value |", "|---|---|",
                f"| groups / sessions | {nz['groups']} / {nz['sessions']} |",
                f"| within-group sd of log output / log total | {f((nz.get('y_out') or {}).get('within_sd'), 2)} / {f((nz.get('y_tot') or {}).get('within_sd'), 2)} |",
                f"| sessions by model | {', '.join(f'{k}: {v}' for k, v in sorted(nz['by_model'].items()))} |", ""]
    return "\n".join(out)


def main():
    print(tables(json.loads((RESULTS / "baseline-estimate-r10.json").read_text())))


if __name__ == "__main__":
    main()
