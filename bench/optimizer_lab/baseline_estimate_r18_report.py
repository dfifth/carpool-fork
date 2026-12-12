"""Print the round 18 tables (R18-1 .. R18-8) from the result file.

    PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r18_report [result.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DEFAULT = Path(__file__).parent / "results" / "baseline-estimate-r18.json"
LABEL = {"total": "total tokens", "unc": "uncached input (incl. cache writes)", "cr": "cache reads", "out": "output", "calls": "calls",
         "usd_fix": "dollars, fixture list-price formula", "recorded": "dollars, recorded cost"}
EXPECTED = {"S1": 0.85, "S2": 0.85, "S3": 0.55, "S4": 0.90, "S6 none within 0.10 up to m = 12": 0.50}


def pct(x, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def yes(b) -> str:
    return "holds" if b else "fails"


def r1(res: dict) -> str:
    d = res["data"]
    rows = [["runs included", f"{d['runs_included']:,}"], ["cells with exactly three runs (all harnesses, models, benchmarks)", f"{d['cells_three_runs']:,}"],
            ["primary cells: Claude Code, five Claude models, SWE-bench Lite and Terminal-Bench 2.0", f"{d['primary_cells']} over {d['primary_tasks']} tasks"],
            ["primary cells by benchmark", ", ".join(f"{k} {v}" for k, v in d["primary_by_benchmark"].items())], ["models", ", ".join(d["primary_models"])]]
    return "### R18-1 Data\n\n" + table(["quantity", "value"], rows)


def r2(res: dict) -> str:
    p, v = res["primary"], res["verdicts"]
    rows = [[LABEL[k], pct(p["S1"][k]["median"]), pct(p["S1"][k]["p90"])] for k in ("total", "unc", "cr", "out", "calls", "usd_fix", "recorded")]
    gate = f"S1 gate: median error of total tokens at least 20% (a noisy copy): {pct(p['S1']['total']['median'], 2)}, {yes(v['S1'])}"
    return ("### R18-2 S1: one run against the mean of the other two runs of the same task (error |run - mean| / run; 300 cells, 900 runs)\n\n"
            + table(["quantity", "median error", "90th percentile"], rows) + "\n\n" + gate)


def r3(res: dict) -> str:
    p, v = res["primary"], res["verdicts"]
    rows = [["second run at most 0.85 times the first (a false 15% saving)", pct(p["S2"]["at_0.85"])], ["second run at most 0.95 times the first (a false 5% saving)", pct(p["S2"]["at_0.95"])]]
    return ("### R18-3 S2: ordered pairs of runs of the same task, nothing changed (6 pairs per cell)\n\n" + table(["event", "share of pairs"], rows)
            + f"\n\nS2 gate: at least 10% at 0.85: {pct(p['S2']['at_0.85'])}, {yes(v['S2'])}")


def r4(res: dict) -> str:
    p, v = res["primary"], res["verdicts"]
    rows = [[LABEL[k], pct(p["S3"][k]["median"]), pct(p["S3"][k]["p90"]), pct(p["S1"][k]["median"])] for k in ("total", "cr", "usd_fix", "unc")]
    return ("### R18-4 S3: predicting a run from its own call count and the other two runs' cost per call (error of k x mean(other runs' cost per call))\n\n"
            + table(["quantity", "median error given the calls", "90th percentile", "median error without the calls (S1)"], rows)
            + f"\n\nRatio of the two medians for total tokens: {p['S3_ratio_to_S1']:.3f} (S3 gate: at most 0.5, {yes(v['S3'])}). Within-cell share of the variance of log total tokens explained by log calls: {pct(p['S3_within_r2_calls'])}.")


def r5(res: dict) -> str:
    p, v = res["primary"], res["verdicts"]
    rows = [["standard deviation across cells of the cell mean of log total tokens (S4 gate: at least 1.0)", f"{p['S4']['sd_cell_mean_log_total']:.3f}", yes(v["S4"])],
            ["share of the variance of log total tokens that lies between cells (ICC)", pct(p["S4"]["icc"]), "reported"],
            ["cells whose three call counts all lie within 20% of their mean (S5)", pct(p["S5"]["share_cells_calls_within_20pct"]), "reported"],
            ["median within-cell coefficient of variation of calls (S5)", f"{p['S5']['median_within_cell_cv_calls']:.3f}", "reported"]]
    return "### R18-5 S4 and S5: spread across tasks and stability of the call count\n\n" + table(["quantity", "value", "result"], rows)


def r6(res: dict) -> str:
    rows = [[m, pct(v["median"]), pct(v["p90"]), str(v["draws"])] for m, v in res["S6_sessions"].items()]
    best = res["S6_smallest_m_within_0.10"]
    return ("### R18-6 S6: a session of m tasks (one run per task, one model): error of the sum of the runs against the sum of the tasks' expectations (2,000 draws)\n\n"
            + table(["m tasks", "median error", "90th percentile", "draws"], rows) + f"\n\nSmallest m of the grid with a median error of at most 10%: {best if best is not None else 'none (grid ends at 12)'}.")


def r7(res: dict) -> str:
    def row(name, b):
        if "S1" not in b:
            return [name, str(b["cells"]), "n/a", "n/a", "n/a", "n/a", "n/a", "n/a"]
        return [name, str(b["cells"]), pct(b["S1"]["total"]["median"]), pct(b["S1"]["total"]["p90"]), pct(b["S2"]["at_0.85"]), pct(b["S3"]["total"]["median"]),
                pct(b["S3_within_r2_calls"]), f"{b['S4']['sd_cell_mean_log_total']:.2f}"]
    rows = [row("primary", res["primary"])]
    rows += [row(f"benchmark {k}", v) for k, v in res["by_benchmark"].items()] + [row(f"model {k}", v) for k, v in res["by_model"].items()]
    rows += [row({"pi_claude": "harness pi, Claude models", "codex_claude": "harness codex, Claude models", "cc_other_models": "Claude Code, three other models"}[k], v)
             for k, v in res["secondary"].items()]
    return ("### R18-7 The same measures by benchmark, model and harness (descriptive; only the primary row is judged)\n\n"
            + table(["set", "cells", "S1 median", "S1 p90", "S2 at 0.85", "S3 median", "within-cell R2 of calls", "SD of cell means"], rows))


def r8(res: dict) -> str:
    v = res["verdicts"]
    held = {"S1": v["S1"], "S2": v["S2"], "S3": v["S3"], "S4": v["S4"], "S6 none within 0.10 up to m = 12": res["S6_smallest_m_within_0.10"] is None}
    rows = [[k, pct(EXPECTED[k], 0), "yes" if held[k] else "no"] for k in EXPECTED]
    return "### R18-8 Registered expectation against the outcome\n\n" + table(["claim", "registered probability that it holds", "held"], rows)


def main(argv=None):
    path = Path((argv or sys.argv[1:] or [str(DEFAULT)])[0])
    res = json.loads(path.read_text())
    print("\n\n".join(f(res) for f in (r1, r2, r3, r4, r5, r6, r7, r8)))


if __name__ == "__main__":
    main()
