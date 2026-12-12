"""Print the round 11 tables (R11-1 .. R11-5) from the result file.

    PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r11_report [result.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DEFAULT = Path(__file__).parent / "results" / "baseline-estimate-r11.json"
QS = ("usd", "total", "unc", "out", "cr", "calls")


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def r1(res: dict) -> str:
    rows = [[p, f'{v["computed"]:.4f}', f'{v["card"]:.2f}', "yes" if v["ok"] else "NO"]
            for p, v in res["l0"]["per_policy"].items()]
    head = f'R11-1. Integrity: runs D1 {res["data"]["d1_runs"]}, D2 {res["data"]["d2_runs"]}; recomputed mean cost (USD) against the dataset card\n\n'
    return head + table(["tasks per session", "recomputed", "card", "within 0.01"], rows)


def floor_rows(block: dict, qs) -> list[list[str]]:
    return [[q, str(block[q]["pairs"]), f'{block[q]["median_abs_log"]:.3f}',
             pct(block[q]["median_ratio_error"]), pct(block[q]["false_saving_share"])] for q in qs]


def r2(res: dict) -> str:
    v = res["l1"]["verdict"]
    s = "R11-2. The single-run floor (pairs of runs of the same policy; a printed 15% saving is a false saving)\n\n"
    s += "D1 (12-task runs, Claude Code, claude-sonnet-5):\n\n"
    s += table(["quantity", "pairs", "median abs log ratio", "median ratio error", "false 15% saving"],
               floor_rows(res["l1"]["d1"], QS)) + "\n\n"
    s += "Per policy, usd (coefficient of variation, median abs log ratio, false 15% saving):\n\n"
    bg = res["l1"]["d1"]["usd"]["by_group"]
    s += table(["tasks per session", "cv", "median abs log", "false 15% saving"],
               [[p, f'{x["cv"]:.3f}', f'{x["median_abs_log"]:.3f}', pct(x["false_saving_share"])]
                for p, x in bg.items()]) + "\n\n"
    s += "D2 (one small task, same setting, Claude Code with Opus 5.5):\n\n"
    s += table(["quantity", "pairs", "median abs log ratio", "median ratio error", "false 15% saving"],
               floor_rows(res["l1"]["d2"], ("usd", "total", "out"))) + "\n\n"
    s += f'L1a (usd median abs log <= 0.13): **{v["L1a"]}**. L1b (false 15% saving <= 10% for usd and total): **{v["L1b"]}**.'
    return s


def r3(res: dict) -> str:
    s = "R11-3. Direction of the saving per counter, grouped policy against one task per session (ratio of means, 90% range; previously seen, not tested)\n\n"
    rows = []
    for g, cell in res["l2"].items():
        row = [g]
        for q in QS:
            c = cell[q]
            row.append(f'{pct(c["saving"])} [{pct(c["saving_lo"])}, {pct(c["saving_hi"])}]')
        row.append("yes" if cell["sign_total_vs_usd_differ"] else "no")
        row.append("yes" if cell["usd_near_zero"] else "no")
        rows.append(row)
    s += table(["tasks per session"] + [f"saving {q}" for q in QS] + ["sign differs (total vs usd)", "usd near zero"], rows)
    return s


def r4(res: dict) -> str:
    if "l3" not in res:
        return "R11-4. Not scored (L0 failed)."
    s = "R11-4. A ratio shipped from a benchmark with the same tasks, applied to one grouped run (300 predictions per quantity)\n\n"
    rows = []
    for q, v in res["l3"].items():
        rows.append([q, f'{pct(v["limit_median"], 0)} / {pct(v["limit_p90"], 0)}',
                     pct(v["estimator"]["median"]), pct(v["estimator"]["p90"]),
                     pct(v["placebo_kappa_1"]["median"]), pct(v["placebo_other_policy"]["median"]),
                     v["verdict"]])
    s += table(["quantity", "limit median / p90", "median error", "p90 error", "placebo kappa=1 median",
                "placebo other policy median", "verdict"], rows) + "\n\nMedian error by grouped policy:\n\n"
    s += table(["quantity"] + list(next(iter(res["l3"].values()))["by_policy_median"]),
               [[q] + [pct(x) for x in v["by_policy_median"].values()] for q, v in res["l3"].items()])
    return s


def r5(res: dict) -> str:
    if "l4" not in res:
        return "R11-5. Not scored (L0 failed)."
    l4 = res["l4"]
    u = l4["unc"]
    s = "R11-5. The launch identity on the uncached counter (input + cache write): baseline = grouped run + launch x missing sessions\n\n"
    s += table(["", "median error", "p90 error", "max"],
               [["identity", pct(u["estimator"]["median"]), pct(u["estimator"]["p90"]), pct(u["estimator"]["max"])],
                ["placebo: no launch term", pct(u["placebo_no_launch"]["median"]),
                 pct(u["placebo_no_launch"]["p90"]), pct(u["placebo_no_launch"]["max"])]]) + "\n\n"
    s += "Launch size (slope per session) and per-task part (intercept) fitted without policy 1 and without the evaluated policy:\n\n"
    s += table(["evaluated policy", "launch per session", "intercept", "median error"],
               [[g, f'{u["slope_by_leave_out"][g]:,.0f}', f'{u["intercept_by_leave_out"][g]:,.0f}',
                 pct(u["by_policy_median"][g])] for g in u["slope_by_leave_out"]]) + "\n\n"
    for q in ("cr", "calls"):
        x = l4["reported_not_gated"][q]
        s += f'{q}: median error {pct(x["estimator"]["median"])}, p90 {pct(x["estimator"]["p90"])} (not gated).  '
    s += f'\n\nL4 verdict: **{l4["verdict"]}**. Overall verdict: **{res["verdict"]}**.'
    return s


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    res = json.loads(path.read_text())
    print("\n\n".join(f(res) for f in (r1, r2, r3, r4, r5)))


if __name__ == "__main__":
    main()
