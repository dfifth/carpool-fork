"""Print the round 13 tables (R13-1 .. R13-5) from the result file.

    PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r13_report [result.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DEFAULT = Path(__file__).parent / "results" / "baseline-estimate-r13.json"
QS = ("unc", "usd", "cr", "total", "out")
ESTS = ("E0", "E1", "E2", "E3", "E5")


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def r1(res: dict) -> str:
    m0, d = res["m0"], res["descriptive"]
    dev = m0["launch_deviation_max"]
    rows = [["fresh arm complete (96 runs, 24 tasks x 4, Sonnet 5.5)", "yes" if m0["fresh_complete"] else "NO"],
            ["grouped arm complete (4 sessions x 6 tasks)", "yes" if m0["grouped_complete"] else "NO"],
            ["launch comparable (largest gap: call-1 context / call-1 write / call-2 context)",
             f'{"yes" if m0["launch_comparable"] else "NO"} ({pct(dev["ctx1"], 2)} / {pct(dev["cw1"], 2)} / {pct(dev["ctx2"], 2)})'],
            ["cache identity (largest gap of a call's cache read to the previous context, tokens)",
             f'{"yes" if m0["cache_identity"] else "NO"} ({m0["gap_max"]}); cache-miss calls {m0["cache_miss_calls"]}'],
            ["grouped tasks accepted / continue messages", f'{d["accepted"]["grouped"]} of {d["accepted"]["of"]} / {d["continues"]}'],
            ["calls per task, fresh / grouped", f'{d["calls_per_task"]["fresh"]:.2f} / {d["calls_per_task"]["grouped"]:.2f}'],
            ["list-price equivalent of the four scored sessions (USD)", " + ".join(f"{v:.2f}" for v in d["session_usd"].values())
             + f' = {sum(d["session_usd"].values()):.2f}']]
    return "R13-1. Data checks (M0) and the scored sessions\n\n" + table(["check", "result"], rows)


def r2(res: dict) -> str:
    rows = []
    for q in QS:
        c = res["task_level"][q]
        row = [q, pct(c["aa_median"]), f'{pct(c["limit_median"])} / {pct(c["limit_p90"])}']
        row += [f'{pct(c[e]["median"])} / {pct(c[e]["p90"])}' for e in ESTS]
        row.append(c["E2"]["verdict"])
        rows.append(row)
    head = ["quantity", "noise of one fresh run (median)", "effective limit (median / p90)",
            "E0 no saving", "E1 replay", "E2 replay + launch", "E3 plain ratio", "E5 E2 shrunk", "E2 verdict"]
    return (f'R13-2. Task level, {res["n_cases"]} grouped tasks at positions 2 to 6: median / 90th percentile of |estimate / truth - 1|\n\n'
            + table(head, rows))


def r3(res: dict) -> str:
    rows = []
    for q in QS:
        c = res["session_level"][q]
        row = [q] + [f'{pct(c[e]["median"])} / {pct(c[e]["max"])}' for e in ("E0", "E2", "B1")]
        row.append(c.get("verdict", "not gated"))
        row.append(" ".join(f"{100 * x:+.1f}" for x in c["E2"]["signed"]))
        rows.append(row)
    return ("R13-3. Session level, 4 sessions of six tasks against 6 x the mean of fresh runs: median / max |error|, E2 signed errors in points\n\n"
            + table(["quantity", "E0 no saving", "E2", "B1 six times the first task", "verdict", "E2 signed"], rows))


def r4(res: dict) -> str:
    rows = []
    for est in ("E2", "E5"):
        j = res[est]
        rows.append([est, j["verdict"], str(j["G0"]), str(j["G1"]), str(j["G2"]), str(j["G3"]),
                     "; ".join(f'{q} {v["n_false"]}/{v["n_below_15"]}' for q, v in j["G4"].items()),
                     "; ".join(f'{q} {pct(v["share"], 0)} (width {pct(v["width"], 0)})' for q, v in j["G5"].items()),
                     f'{j["near_zero"]["n_printing_15"]} of {j["near_zero"]["n"]}'])
    return ("R13-4. Gates: G4 = false 15% savings / cases with true saving below 15%; G5 = share of cases inside x(1 +- p90 limit); "
            "near zero = printed 15% savings among cases within 5% of the truth\n\n"
            + table(["estimator", "verdict", "G0 data", "G1 task level", "G2 beats E3, E1", "G3 session", "G4", "G5", "near zero"], rows))


def r5(res: dict) -> str:
    d = res["descriptive"]
    rows = [["all grouped tasks, positions 1 to 6"] + [pct(d["saving_all"][q]) for q in QS],
            ["positions 2 to 6 (the 20 cases)"] + [pct(d["saving_cases"][q]) for q in QS]]
    rows += [[k] + [pct(v[q]) for q in QS] for k, v in d["by_position"].items()]
    rows += [[k] + [pct(v[q]) for q in QS] for k, v in d["by_session"].items()]
    return ("R13-5. What the grouped sessions saved against the mean of the fresh runs (measured, not estimated; negative = more)\n\n"
            + table(["rows"] + list(QS), rows))


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    res = json.loads(path.read_text())
    print("\n\n".join(f(res) for f in (r1, r2, r3, r4, r5)))


if __name__ == "__main__":
    main()
