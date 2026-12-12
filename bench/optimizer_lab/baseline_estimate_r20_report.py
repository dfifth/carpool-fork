"""Print the round 20 tables (R20-1 .. R20-9) from the scoring result file and the aggregate rows.

    PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r20_report [result.json [runs.json]]

Only aggregates and public fixture ids are read or printed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DEFAULT = HERE / "results" / "baseline-estimate-r20.json"
RUNS = HERE / "results" / "baseline-estimate-r20-runs.json"
MANIFEST = HERE / "fixtures" / "spread20" / "manifest.json"
ESTS = ("E10", "E8", "E9", "E2", "E3", "E0")
LABEL = {"E10": "E10 outside call ratio 0.72, lambda 0.8 (primary)", "E8": "E8 outside call ratio 0.72, lambda 0.2", "E9": "E9 history call level 4.625",
         "E2": "E2 replay, the task's own calls held fixed", "E3": "E3 whole-session ratio from the other sessions", "E0": "E0 placebo (the grouped run's own usage)"}
QTY = {"total": "total tokens", "unc": "uncached input (incl. cache writes)", "cr": "cache reads", "out": "output", "usd": "dollars, fixture list-price formula"}
EXPECTED = {"probe GO": 0.55, "H1 holds on stage 1 (given GO)": 0.65, "E10 SUPPORTED (given H1)": 0.35, "E10 CANDIDATE (given H1)": 0.20,
            "E10 NOT SUPPORTED (given H1)": 0.35, "E10 INVALID (given H1)": 0.10, "E9 NOT SUPPORTED": 0.95}


def pct(x, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def spct(x, digits: int = 1) -> str:
    if x is None:
        return "n/a"
    text = f"{100 * x:+.{digits}f}%"
    return text.replace("-0%", "0%").replace("+0%", "0%") if digits == 0 else text


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def yes(b) -> str:
    return "holds" if b else "fails"


def r1(res: dict, rows: list[dict]) -> str:
    m0, d = res["m0"], res["descriptive"]
    dev = m0["launch_deviation_max"]
    fresh = [r for r in rows if r["kind"] == "fresh"]
    t = [["fresh arm complete (24 tasks x 2 runs, labels u1 and u2)", yes(m0["fresh_complete"])],
         ["grouped arm complete (4 sessions x 6 tasks, labels d1 to d4)", yes(m0["grouped_complete"])],
         ["launch comparable (largest gap: call-1 context / call-1 write / call-2 context)", f'{yes(m0["launch_comparable"])} ({pct(dev["ctx1"], 3)} / {pct(dev["cw1"], 3)} / {pct(dev["ctx2"], 3)})'],
         ["cache identity (largest gap of a call's cache read to the previous context, tokens)", f'{yes(m0["cache_identity"])} ({m0["gap_max"]}); cache-miss calls {m0["cache_miss_calls"]}'],
         ["runs accepted, fresh / grouped", f'{d["accepted"]["fresh"]} of {d["accepted"]["fresh_of"]} / {d["accepted"]["grouped"]} of {d["accepted"]["of"]}'],
         ["continue messages, fresh / grouped", f'{d["continues"]["fresh"]} / {d["continues"]["grouped"]}'],
         ["cache misses", str(d["misses"])],
         ["rows in the aggregate file (fresh / grouped)", f'{len(rows)} ({len(fresh)} / {len(rows) - len(fresh)})'],
         ["tasks judged (positions 2 to 6 of four sessions)", str(res["n_cases"])],
         ["spend, list-price equivalent, all 72 rows (cap 55 for the round)", f'USD {d["spend_usd_list_price_equivalent"]:.2f}']]
    return "### R20-1 Data and measurement checks (M0)\n\n" + table(["check", "result"], t)


def r2(res: dict) -> str:
    h1, d = res["h1"], res["descriptive"]
    man = json.loads(MANIFEST.read_text())["tasks"]
    by: dict[str, list[float]] = {}
    for task, calls in d["calls_fresh_by_task"].items():
        by.setdefault(man[task]["variant"], []).append(calls)
    order = [k for k in ("fix1", "fix2", "fix4", "fix8") if k in by]
    rows = [[k, str(len(by[k])), f"{np.mean(by[k]):.2f}", f"{min(by[k]):.1f} to {max(by[k]):.1f}"] for k in order]
    t = [["cv of the task-mean calls (48 fresh runs, 24 tasks)", f'{h1["cv"]:.3f}', "at least 0.40", yes(h1["cv"] >= 0.40)],
         ["90th percentile of task means over their median", f'{h1["p90_over_median"]:.3f}', "at least 1.8", yes(h1["p90_over_median"] >= 1.8)],
         ["task-mean calls: min / median / max", f'{h1["min_calls"]:.1f} / {h1["median_calls"]:.2f} / {h1["max_calls"]:.1f}', "none", "reported"],
         ["share of the variance of log calls between tasks (ICC)", f'{d["call_icc_log"]:.3f}', "none", "reported"],
         ["H1", yes(h1["ok"]), "", ""]]
    return ("### R20-2 H1 and the calls of the fresh runs\n\n" + table(["quantity", "value", "registered limit", "result"], t)
            + "\n\nTask-mean calls of the fresh runs by fault count:\n\n" + table(["kind", "tasks", "mean calls", "range of task means"], rows)
            + f"\n\nFresh calls per task {d['calls_per_task']['fresh']:.2f}, grouped {d['calls_per_task']['grouped']:.2f} (all six positions).")


def r3(res: dict) -> str:
    tl = res["task_level"]
    rows = []
    for q in ("unc", "usd", "cr", "total", "out"):
        for e in ESTS:
            x = tl[q][e]
            rows.append([QTY[q] if e == ESTS[0] else "", LABEL[e], pct(x["median"]), pct(x["p90"]), spct(x["signed_median"]), x["verdict"]])
        rows.append(["", f'limits (A/A-aware): median {pct(tl[q]["limit_median"], 1)}, p90 {pct(tl[q]["limit_p90"], 1)}', "", "", "", ""])
    return ("### R20-3 Task-level error of the estimated no-Carpool quantity against the mean of the two fresh runs (20 tasks at positions 2 to 6; |error| = |estimate - truth| / truth)\n\n"
            + table(["quantity", "estimator", "median", "90th percentile", "signed median (+ = overstates the fresh cost)", "verdict"], rows))


def r4(res: dict) -> str:
    sl = res["session_level"]
    rows = []
    for q in ("total", "usd"):
        for e in ("E2", "E10", "E8", "E9", "E3", "B1"):
            x = sl[q][e]
            rows.append([QTY[q] if e == "E2" else "", LABEL.get(e, "B1 one-task session scaled by the number of tasks"), pct(x["median"]), pct(x["max"]),
                         ", ".join(spct(s, 0) for s in x["signed"]), x.get("verdict", "")])
        rows.append(["", f'limits: median {pct(sl[q]["limit_median"], 0)}, max {pct(sl[q]["limit_max"], 1)}', "", "", "", ""])
    return ("### R20-4 Session-level error (four sessions of six tasks; the estimator's sum over positions 2 to 6 plus the first task, against the sum of the fresh runs)\n\n"
            + table(["quantity", "estimator", "median", "max", "signed, d1 to d4", "verdict"], rows))


def r5(res: dict) -> str:
    j = res["judged"]
    rows = []
    for e in ("E10", "E8", "E9", "E2"):
        g = j[e]
        g4, g5 = g["G4"], g["G5"]
        rows.append([LABEL[e], yes(g["G1"]), yes(g["G2"]), yes(g["G3"]),
                     f'{g4["total"]["n_false"]} of {g4["total"]["n_below_15"]} ({pct(g4["total"]["share"], 0)}); {g4["usd"]["n_false"]} of {g4["usd"]["n_below_15"]} ({pct(g4["usd"]["share"], 0)})',
                     f'{pct(g5["total"]["share"], 0)} / {pct(g5["usd"]["share"], 0)}', g["verdict"]])
    return ("### R20-5 Gates G1 to G5 and the verdicts (G4 counts cases below 15% true saving that print 15% or more, total tokens; dollars. G5 is the share of true values inside the interval, total tokens / dollars)\n\n"
            + table(["estimator", "G1", "G2", "G3", "G4 false savings: total; dollars", "G5 coverage: total / dollars", "verdict"], rows)
            + f'\n\nG0 (all measurement checks) holds for every estimator: {all(j[e]["G0"] for e in j)}. Near-zero cases: {j["E10"]["near_zero"]["n"]}; printing 15% or more: '
            + ", ".join(f'{e} {j[e]["near_zero"]["n_printing_15"]}' for e in ("E10", "E8", "E9", "E2")) + ".")


def r6(res: dict) -> str:
    cr = res["descriptive"]["call_ratio"]
    d = res["descriptive"]
    pooled = cr["pooled"]
    rows = [["pooled (20 tasks)", f'{pooled["fresh_mean"]:.2f}', f'{pooled["grouped_mean"]:.2f}', f'{pooled["ratio"]:.3f}']]
    for k, v in d["call_ratio_by_variant"].items():
        rows.append([f"by fault count: {k} ({v['n']} tasks)", f'{v["fresh_calls"] / v["n"]:.2f}', f'{v["grouped_calls"] / v["n"]:.2f}', f'{v["ratio"]:.3f}'])
    for k, v in d["call_ratio_by_tertile"].items():
        label = {"tertile=0": "lowest third of fresh calls", "tertile=1": "middle third", "tertile=2": "highest third"}[k]
        rows.append([f"by fresh calls: {label} ({v['n']} tasks)", f'{v["fresh_calls"] / v["n"]:.2f}', f'{v["grouped_calls"] / v["n"]:.2f}', f'{v["ratio"]:.3f}'])
    for k, v in cr["by_position"].items():
        rows.append([f"by position {k} ({v['n']} tasks)", f'{v["fresh_mean"]:.2f}', f'{v["grouped_mean"]:.2f}', f'{v["ratio"]:.3f}'])
    for k, v in cr["by_session"].items():
        rows.append([f"by session {k} ({v['n']} tasks)", f'{v["fresh_mean"]:.2f}', f'{v["grouped_mean"]:.2f}', f'{v["ratio"]:.3f}'])
    return ("### R20-6 The call ratio (grouped calls over fresh calls, positions 2 to 6; the registered constant is 0.72)\n\n"
            + table(["group", "fresh calls per task", "grouped calls per task", "ratio"], rows)
            + f'\n\nFirst-task call counts of the sessions: ' + ", ".join(f"{k} {v}" for k, v in cr["first_task_k"].items()) + f"; mean fresh calls over the 24 tasks {cr['fresh_k_mean']:.2f} (E9 uses 4.625, {pct(4.625 / cr['fresh_k_mean'], 0)} of it).")


def r7(res: dict) -> str:
    d = res["descriptive"]
    rows = [[QTY[q], spct(d["saving_all"][q]), spct(d["saving_cases"][q]), pct(d["noise_floor"][q]["aa_median"]), pct(d["noise_floor"][q]["aa_p90"])] for q in ("unc", "usd", "cr", "total", "out")]
    ref = d["round18_reference"]
    return ("### R20-7 What a six-task session saved against fresh runs of the same tasks (measured, descriptive; saving = 1 - grouped / fresh, so a negative saving is a cost) and the A/A noise floor\n\n"
            + table(["quantity", "saving, all 24 tasks", "saving, the 20 judged tasks", "A/A median error", "A/A 90th percentile"], rows)
            + f'\n\nRound 18 reference (public replicates): total tokens median {pct(ref["total_median"])}, 90th percentile {pct(ref["total_p90"])}, dollars median {pct(ref["dollars_median"])}.'
            + "\n\nSession dollars (list-price equivalent): " + ", ".join(f"{k} {v:.2f}" for k, v in d["session_usd"].items()) + ".")


def r8(res: dict) -> str:
    s = res["descriptive"]["sensitivity_E10"]
    rows = [[k.replace("lambda=", "lambda ").replace(",rho=", ", ratio "), pct(v["unc"]["median"]), pct(v["usd"]["median"]), pct(v["cr"]["median"]), pct(v["total"]["median"]), pct(v["total"]["p90"])]
            for k, v in s.items()]
    p = res["task_level"]["total"]["E10"]
    rows.insert(2, ["lambda 0.8, ratio 0.72 (registered)", pct(res["task_level"]["unc"]["E10"]["median"]), pct(res["task_level"]["usd"]["E10"]["median"]), pct(res["task_level"]["cr"]["E10"]["median"]),
                    pct(p["median"]), pct(p["p90"])])
    return ("### R20-8 Sensitivity of E10 to its two constants (descriptive, never gated; nothing here was used to change an estimator)\n\n"
            + table(["constants", "uncached median error", "dollars median error", "cache reads median error", "total median error", "total 90th percentile"], rows))


def r9(res: dict) -> str:
    v = res["verdicts"]
    held = {"probe GO": True, "H1 holds on stage 1 (given GO)": res["h1"]["ok"], "E10 SUPPORTED (given H1)": v["E10"] == "SUPPORTED",
            "E10 CANDIDATE (given H1)": v["E10"] == "CANDIDATE", "E10 NOT SUPPORTED (given H1)": v["E10"] == "NOT SUPPORTED", "E10 INVALID (given H1)": v["E10"] == "INVALID",
            "E9 NOT SUPPORTED": v["E9"] == "NOT SUPPORTED"}
    rows = [[k, pct(EXPECTED[k], 0), "yes" if held[k] else "no"] for k in EXPECTED]
    by = res["descriptive"]["call_ratio_by_variant"]
    low, high = by["fix1"]["ratio"], by["fix8"]["ratio"]
    direction = low < high
    level = 0.6 <= low <= 0.75 and 0.8 <= high <= 0.95
    return ("### R20-9 Registered expectation against the outcome (not gates)\n\n" + table(["claim", "registered probability", "happened"], rows)
            + f"\n\nRegistered direction of the call ratio (rises with the fault count): {'yes' if direction else 'no'}. Registered level (0.6 to 0.75 on fix1, 0.8 to 0.95 on fix8): "
            + f"{'yes' if level else 'no'}, the ratios are {low:.2f} and {high:.2f}.")


def render(res: dict, rows: list[dict]) -> str:
    return "\n\n".join([r1(res, rows), r2(res), r3(res), r4(res), r5(res), r6(res), r7(res), r8(res), r9(res)])


def main(argv=None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    path = Path(args[0]) if args else DEFAULT
    runs = Path(args[1]) if len(args) > 1 else RUNS
    print(render(json.loads(path.read_text()), json.loads(runs.read_text())["rows"]))


if __name__ == "__main__":
    main()
