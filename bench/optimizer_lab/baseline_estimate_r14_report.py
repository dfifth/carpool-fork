"""Print the round 14 tables (R14-1 .. R14-4) from the result file.

    PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r14_report [result.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DEFAULT = Path(__file__).parent / "results" / "baseline-estimate-r14.json"
ESTS = ("E2", "E7c", "E8@0.69", "E8@0.775", "E8@0.86", "E8@1")
LABEL = {"E2": "E2 replay (calls held fixed)", "E7c": "E7c fresh mean calls known (not a product input)",
         "E8@0.69": "E8 ratio 0.69", "E8@0.775": "E8 ratio 0.775", "E8@0.86": "E8 ratio 0.86",
         "E8@1": "E8 ratio 1 (no change in calls)"}


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def r1(res: dict) -> str:
    a, mp, b = res["call_ratio"]["arsentev"], res["call_ratio"]["mpeker"], res["call_ratio"]["batch_a"]
    ke = res["call_ratio"]["kenseii"]
    rows = []
    for p, v in sorted(a["per_p"].items(), key=lambda kv: int(kv[0])):
        lo, hi = a["per_p_ci95"][p]
        rows.append([f"arsentev, {p} tasks per session", f"{v:.2f}", f"{lo:.2f} to {hi:.2f}"])
    lo, hi = a["pooled_ci95"]
    rows.append(["arsentev, pooled over session lengths", f'{a["pooled"]:.2f}', f"{lo:.2f} to {hi:.2f}"])
    rows.append([f'm-peker, {mp["sessions"]} sessions of six tasks', f'{mp["ratio"]:.2f}', "not computed"])
    cells = ke["by_cell"].values()
    rows.append([f'kenseii, a question after 5 to 30 chat turns against a cleared session ({ke["n_continue"]} continued runs); cells {min(cells):.2f} to {max(cells):.2f}',
                 f'{ke["ratio"]:.2f}', "not computed"])
    rows.append(["batch A, pooled", f'{b["pooled"]["ratio"]:.2f}', "not computed"])
    for s, v in b["by_session"].items():
        rows.append([f"batch A, session {s}", f'{v["ratio"]:.2f}', "not computed"])
    for p, v in b["by_position"].items():
        rows.append([f"batch A, position {p}", f'{v["ratio"]:.2f}', "not computed"])
    return ("R14-1. Calls per later task in a grouped session divided by calls per one-task session (the call ratio)\n\n"
            + table(["data", "ratio", "95% interval"], rows))


def r2(res: dict) -> str:
    t = res["scores"]["task_level"]
    rows = [[LABEL[e]] + [f'{pct(t[e][q]["median"])} / {pct(t[e][q]["p90"])} ({pct(t[e][q]["signed_median"])})'
                          for q in ("unc", "cr", "total", "usd")] for e in ESTS]
    return (f'R14-2. Batch A (exposed), {res["scores"]["n_task_cases"]} grouped tasks at positions 2 to 6: median / 90th percentile '
            "of |estimate / truth - 1| (signed median in brackets); round-13 limits: uncached 10 / 20%, cache read 10 / 30.2%, "
            "total 10 / 26.9%, dollars 12 / 25%\n\n"
            + table(["estimator", "uncached", "cache read", "total", "dollars"], rows))


def r3(res: dict) -> str:
    s = res["scores"]["session_level"]
    rows = []
    for e in ESTS:
        tot, usd = s[e]["total"], s[e]["usd"]
        rows.append([LABEL[e], f'{pct(tot["median"])} / {pct(tot["max"])}', ", ".join(pct(x) for x in tot["signed"]),
                     f'{pct(usd["median"])} / {pct(usd["max"])}'])
    return (f'R14-3. Batch A (exposed), {res["scores"]["n_sessions"]} sessions: median / maximum of |estimate / truth - 1|; round-13 limits: '
            "total 10 / 20%, dollars 12 / 25%\n\n"
            + table(["estimator", "total, median / max", "total, signed by session", "dollars, median / max"], rows))


def r4(res: dict) -> str:
    c = res["same_call_count"]
    rows = [[q, pct(c[q]["median"]), pct(c[q]["p90"]), pct(c[q]["signed_median"])] for q in ("unc", "cr", "total", "usd")]
    return (f'R14-4. E2 against fresh runs of the same task that made the same number of calls: {c["cases_scored"]} cases scored, '
            f'{c["cases_without_match"]} without such a run (grouped tasks by calls: {c["by_calls"]})\n\n'
            + table(["quantity", "median |error|", "p90 |error|", "signed median"], rows))


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    res = json.loads(path.read_text())
    print("\n\n".join(f(res) for f in (r1, r2, r3, r4)))


if __name__ == "__main__":
    main()
