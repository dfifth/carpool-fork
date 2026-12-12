"""Print the round 12 tables (R12-1 .. R12-5) from the result file.

    PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r12_report [result.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DEFAULT = Path(__file__).parent / "results" / "baseline-estimate-r12.json"
QS = ("cr", "total", "usd", "unc", "out")


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def r1(res: dict) -> str:
    rows = []
    for name, key in (("D3 (m-peker)", "d3"), ("D4 (kenseii)", "d4")):
        m0 = res[key]["m0"]
        rows.append([name, "yes" if m0.get("all_ok") else "NO", f'{100 * m0["cost_identity_max_rel"]:.2f}%',
                     str(res[key].get("n_predictions", "-")), res[key]["verdict"]])
    return ("R12-1. Data checks (M0), the largest gap between the priced counters and the dataset's own cost, "
            "number of predictions, dataset verdict\n\n"
            + table(["dataset", "M0 passes", "cost gap", "predictions", "verdict"], rows))


def eval_rows(block: dict) -> list[list[str]]:
    rows = []
    for q in QS:
        c = block["evaluation"][q]
        row = [q, pct(c["aa_median"]), f'{pct(c["limit_median"])} / {pct(c["limit_p90"])}']
        for e in ("E0", "E1", "E2", "E3"):
            row.append(f'{pct(c[e]["median"])} / {pct(c[e]["p90"])}')
        row.append(c["E2"]["verdict"])
        rows.append(row)
    return rows


def r2(res: dict) -> str:
    head = ["quantity", "noise of one fresh run (median)", "effective limit (median / p90)",
            "E0 no saving", "E1 replay", "E2 replay + ratio", "E3 plain ratio", "E2 verdict"]
    s = "R12-2. Error of each estimator against the fresh-session baseline (median / 90th percentile of |e|)\n\n"
    for name, key in (("D3 m-peker (30 predictions: 5 sequences x 6 steps)", "d3"),
                      ("D4 kenseii (27 predictions: continue runs)", "d4")):
        if "evaluation" not in res[key]:
            s += f"{name}: not scored ({res[key]['verdict']})\n\n"
            continue
        s += name + "\n\n" + table(head, eval_rows(res[key])) + "\n\n"
    return s.rstrip()


def r3(res: dict) -> str:
    s = "R12-3. Session level (D3: the six tasks of a sequence against six fresh sessions) and the floor property\n\n"
    d3 = res["d3"]
    if "session" not in d3:
        return s + "not scored"
    rows = []
    for q in ("total", "usd"):
        c = d3["session"][q]
        rows.append([q, pct(c["aa_median"]), f'{pct(c["limit_median"])} / {pct(c["limit_max"])}',
                     f'{pct(c["E0"]["median"])} / {pct(c["E0"]["p90"])}',
                     f'{pct(c["E2"]["median"])} / {pct(c["E2"]["p90"])}', c["verdict"]])
    s += table(["quantity", "noise of a fresh set (median)", "limit (median / max)",
                "E0 no saving (median / max)", "E2 (median / max)", "verdict"], rows) + "\n\n"
    rows = []
    for key in ("d3", "d4"):
        if "evaluation" not in res[key]:
            continue
        for q in ("cr", "total", "usd"):
            c = res[key]["evaluation"][q]["E1"]
            rows.append([key.upper(), q, pct(c["signed_median"]), pct(c["share_at_or_below_truth"])])
    return s + "E1 (replay, calls held fixed): signed median error and the share of predictions at or below the truth\n\n" \
        + table(["dataset", "quantity", "signed median e", "share E1 <= truth"], rows)


def r4(res: dict) -> str:
    rows = []
    for key in ("d3", "d4"):
        j = res[key].get("judgement")
        if not j:
            continue
        for q in ("total", "usd"):
            g4, g5 = j["G4"][q], j["G5"][q]
            rows.append([key.upper(), q, f'{g4["n_false"]} of {g4["n_below_15"]}',
                         "-" if g4["share"] is None else pct(g4["share"]),
                         "yes" if g4["testable"] else "not testable", pct(g5["share"]), pct(g5["width"])])
        nz = j["near_zero"]
        rows.append([key.upper(), "near-zero cases", f'{nz["n_printing_15"]} of {nz["n"]}', "", "", "", ""])
    return ("R12-4. A printed 15% saving where the truth is below 15% (E2), the interval (the effective p90 limit as a "
            "half-width) and its coverage\n\n"
            + table(["dataset", "quantity", "false / below 15%", "share", "judged", "coverage", "width"], rows))


def r5(res: dict) -> str:
    rows = []
    for key in ("d3", "d4"):
        d = res[key].get("descriptive")
        if not d:
            continue
        for name, cell in d.items():
            rows.append([key.upper(), name] + [pct(cell[q]) for q in ("cr", "total", "usd", "unc", "out")])
    s = "R12-5. The saving of the grouped run against the fresh sessions (1 - observed / truth; negative = it cost more)\n\n"
    s += table(["dataset", "cell", "cr", "total", "usd", "unc", "out"], rows)
    d4 = res["d4"]
    if "by_n_median_abs_error_E2" in d4:
        s += "\n\nD4, median |e| of E2 and of the plain ratio E3 by N (total, usd)\n\n"
        rows = [[n, pct(d4["by_n_median_abs_error_E2"][n]["total"]), pct(d4["by_n_median_abs_error_E3"][n]["total"]),
                 pct(d4["by_n_median_abs_error_E2"][n]["usd"]), pct(d4["by_n_median_abs_error_E3"][n]["usd"])]
                for n in sorted(d4["by_n_median_abs_error_E2"], key=int)]
        s += table(["N turns", "E2 total", "E3 total", "E2 usd", "E3 usd"], rows)
    return s


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    res = json.loads(path.read_text())
    print(f'Overall verdict: {res["verdict"]}\n')
    for fn in (r1, r2, r3, r4, r5):
        print(fn(res) + "\n")


if __name__ == "__main__":
    main()
