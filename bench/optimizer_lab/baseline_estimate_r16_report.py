"""Print the round 16 tables (R16-1 .. R16-6) from the result file.

    PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r16_report [result.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DEFAULT = Path(__file__).parent / "results" / "baseline-estimate-r16.json"
ESTS = ("E0", "E2", "E3", "E8", "E9", "E9a")
LABEL = {"E0": "E0 placebo (the grouped run's own usage)", "E2": "E2 replay, calls held fixed (round 13)",
         "E3": "E3 whole-session ratio from the other sessions", "E8": "E8 outside call ratio 0.72",
         "E9": "E9 history call level 4.625 (primary)", "E9a": "E9a the session's own first-task calls"}
JUDGED = ("E9", "E9a", "E8", "E2")


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def r1(res: dict) -> str:
    m0, d = res["m0"], res["descriptive"]
    dev = m0["launch_deviation_max"]
    cr = d["call_ratio"]
    rows = [["fresh arm complete (96 runs, 24 tasks x 4)", "yes" if m0["fresh_complete"] else "NO"],
            ["grouped arm complete (4 sessions x 6 tasks, labels c1 to c4)", "yes" if m0["grouped_complete"] else "NO"],
            ["launch comparable (largest gap: call-1 context / call-1 write / call-2 context)",
             f'{"yes" if m0["launch_comparable"] else "NO"} ({pct(dev["ctx1"], 2)} / {pct(dev["cw1"], 2)} / {pct(dev["ctx2"], 2)})'],
            ["cache identity (largest gap of a call's cache read to the previous context, tokens)",
             f'{"yes" if m0["cache_identity"] else "NO"} ({m0["gap_max"]}); cache-miss calls {m0["cache_miss_calls"]}'],
            ["grouped tasks accepted / continue messages / sessions re-run", f'{d["accepted"]["grouped"]} of {d["accepted"]["of"]} / {d["continues"]} / 0'],
            ["calls per task, fresh / grouped (all six positions)", f'{d["calls_per_task"]["fresh"]:.2f} / {d["calls_per_task"]["grouped"]:.2f}'],
            ["first-task calls by session (history level used by E9: " + f'{d["first_task_calls"]["K"]})',
             ", ".join(f"{s} {n}" for s, n in d["first_task_calls"]["sessions"].items())],
            ["call ratio of later tasks (grouped / fresh), pooled and by session",
             f'{cr["pooled"]["ratio"]:.3f}; ' + ", ".join(f'{s} {v["ratio"]:.2f}' for s, v in cr["by_session"].items())],
            ["list-price equivalent of the four scored sessions (USD)", " + ".join(f"{v:.2f}" for v in d["session_usd"].values())
             + f' = {sum(d["session_usd"].values()):.2f}']]
    return "R16-1. Data checks (M0) and the scored sessions\n\n" + table(["check", "result"], rows)


def r2(res: dict) -> str:
    t = res["task_level"]
    rows = []
    for e in ESTS:
        cells = [f'{pct(t[q][e]["median"])} / {pct(t[q][e]["p90"])} ({pct(t[q][e]["signed_median"])})' for q in ("unc", "cr", "total", "usd", "out")]
        rows.append([LABEL[e]] + cells)
    lim = ["limit (median / p90)"] + [f'{pct(t[q]["limit_median"], 0)} / {pct(t[q]["limit_p90"])}' for q in ("unc", "cr", "total", "usd", "out")]
    rows.append(lim)
    return (f'R16-2. Batch C, {res["n_cases"]} grouped tasks at positions 2 to 6: median / 90th percentile of |estimate / truth - 1| '
            "(signed median in brackets)\n\n"
            + table(["estimator", "uncached", "cache read", "total", "dollars", "output (placebo within limit: not informative)"], rows))


def r3(res: dict) -> str:
    s = res["session_level"]
    rows = []
    for e in ESTS + ("B1",):
        name = LABEL.get(e, "B1 six times the first task")
        tot, usd = s["total"][e], s["usd"][e]
        rows.append([name, f'{pct(tot["median"])} / {pct(tot["max"])}', ", ".join(pct(x) for x in tot["signed"]),
                     f'{pct(usd["median"])} / {pct(usd["max"])}', ", ".join(pct(x) for x in usd["signed"])])
    lim = ["limit (median / max)", f'{pct(s["total"]["limit_median"], 0)} / {pct(s["total"]["limit_max"], 0)}', "",
           f'{pct(s["usd"]["limit_median"], 0)} / {pct(s["usd"]["limit_max"], 0)}', ""]
    rows.append(lim)
    return (f'R16-3. Batch C, {s["total"]["n"]} sessions of six tasks: median / maximum of |estimate / truth - 1| '
            "(signed by session c1 to c4 beside it)\n\n"
            + table(["estimator", "total, median / max", "total, signed", "dollars, median / max", "dollars, signed"], rows))


def r4(res: dict) -> str:
    rows = []
    for e in JUDGED:
        j = res["judged"][e]
        g4 = j["G4"]["total"]
        g5 = j["G5"]
        rows.append([e, j["verdict"], "pass" if j["G0"] else "FAIL", "pass" if j["G1"] else "FAIL", "pass" if j["G2"] else "FAIL",
                     "pass" if j["G3"] else "FAIL",
                     f'{g4["n_false"]} printed of {g4["n_below_15"]} cases below 15%' + ("" if g4["testable"] else " (fewer than 5: not testable)"),
                     f'{pct(g5["total"]["share"], 0)} total, {pct(g5["usd"]["share"], 0)} dollars',
                     f'{j["near_zero"]["n_printing_15"]} of {j["near_zero"]["n"]} print 15%'])
    return ("R16-4. Registered gates of addendum Q (the rules of addendum P), estimators judged on batch C (G0 launch check, G1 task "
            "level, G2 against the whole-session ratio and the replay, G3 session level, G4 false savings, G5 interval coverage at the "
            "effective p90 limit)\n\n"
            + table(["estimator", "verdict", "G0", "G1", "G2", "G3", "G4 (total tokens)", "G5 coverage", "near-zero cases"], rows))


def r5(res: dict) -> str:
    d = res["descriptive"]
    sp, ss = d["signed_by_position"]["E9"], d["signed_by_session"]["E9"]
    rows = []
    for q in ("total", "usd"):
        rows.append([f"E9 {q}, signed median by position 2 to 6"] + [pct(sp[q][f"pos={p}"]["signed_median"]) for p in range(2, 7)])
    cc = d["same_call_count"]
    rows2 = [[f'E2 against fresh runs with the same call count ({cc["cases_scored"]} of {sum(cc["by_calls"].values())} grouped tasks had one)',
              f'{pct(cc["total"]["median"])} / {pct(cc["total"]["p90"])}'],
             ["E9 at the frozen level 4.625 on batch B (exposed in round 15; descriptive)",
              pct(d["batch_B_at_this_level"]["task_total_median"]) + " median"]]
    return ("R16-5. Where E9's error sits, and the same-call-count check\n\n"
            + table(["", "2", "3", "4", "5", "6"], rows) + "\n\n"
            + table(["check", "total tokens per task, median / p90"], rows2)
            + "\n\nE9 total tokens, signed median by session: " + ", ".join(f"{k.split('=')[1]} {pct(v['signed_median'])}" for k, v in ss["total"].items()))


def r6(res: dict) -> str:
    d = res["descriptive"]
    ks = d["k_sensitivity"]
    rows = [[k, pct(v["task_total_median"]), pct(v["task_total_p90"]), pct(v["session_total_median"]), pct(v["session_total_max"])]
            for k, v in ks.items()]
    pb = d["pooled_B_C"]["by_estimator"]
    rows2 = []
    for e in ("E9", "E9a", "E8", "E2"):
        g = pb[e]["total"]
        rows2.append([e, f'{g["n_false"]} of {g["n_below_15"]}', pct(g["share"], 0)])
    return ("R16-6. Reporting only (not gated): E9 at other history levels on batch C, and false savings pooled over batches B and C\n\n"
            + table(["level K", "task total, median", "task total, p90", "session total, median", "session total, max"], rows)
            + "\n\n" + table(["estimator", "cases below 15% true saving that print 15% or more (B and C pooled)", "share"], rows2))


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    res = json.loads(path.read_text())
    print("\n\n".join(f(res) for f in (r1, r2, r3, r4, r5, r6)))


if __name__ == "__main__":
    main()
