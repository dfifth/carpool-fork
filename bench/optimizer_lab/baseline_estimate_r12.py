"""Round 12 (addendum M): the replay counterfactual, read from one grouped run's own per-step counters.

Two public step-level Claude Code datasets, offline, counters only (no text, no model call):

  D3  m-peker/claude-code-token-efficiency-benchmark: six tasks, each in a fresh session
      (``baseline``, 5 replicates) or all six in one resumed session (``long_session``, 5
      sequences, fixed order). Per-step counters, first-call context, last-call context.
  D4  kenseii1/claude-code-limits-tests: after N = 5, 15 or 30 chat turns a question is asked in
      the same session (``continue``) or after a clear (``clear``); 3 chains x 3 questions.

Estimators (frozen in addendum M before this module existed), per component unc = input + cache
write, out, cr = cache read:
  E0 placebo (no saving: the observed counters)
  E1 replay (cache reads minus calls x (inherited context - launch); unc and out as observed)
  E2 replay x a ratio taken from other tasks (D3) or other questions and chains (D4)
  E3 comparator: the same ratio without the replay (a plain shipped ratio)

Run:  PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r12 \
          --mpeker <runs.jsonl> --kenseii <runs.csv> --out <json>
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from bench.optimizer_lab.baseline_estimate_r11 import gate_l3, summarize_abs

# --- frozen constants (addendum M) ---------------------------------------------------
PRICES_D3 = {"in": 2.00, "out": 10.00, "cr": 0.20, "cw": 4.00}    # USD per million tokens
PRICES_D4 = {"in": 2.00, "out": 10.00, "cr": 0.10, "cw": 4.00}
LIMITS = {                 # (median, p90): the round-11 L3 limits
    "unc": (0.10, 0.20),
    "out": (0.15, 0.30),
    "cr": (0.10, 0.20),
    "total": (0.10, 0.20),
    "usd": (0.12, 0.25),
}
COMPONENTS = ("unc", "out", "cr")
QUANTITIES = ("unc", "out", "cr", "total", "usd")
ESTIMATORS = ("E0", "E1", "E2", "E3")
GATED = ("cr", "total", "usd")          # G1: these three must be SUPPORTED
SAVE_LIMIT = 0.15
FALSE_MAX = 0.10
MIN_DENOM = 5
COVER_MIN = 0.80
NEAR_ZERO = 0.05
M0_COST_D3 = 0.01
M0_COST_D4 = 0.05
D3_ORDER = ("t1", "t2", "t3", "t4", "t6", "t5")
D3_REPS = 5
D4_N = (5, 15, 30)
D4_QUESTIONS = ("q4", "q7", "q9")
D4_CHAINS = (1, 2, 3)
D4_PATTERN = re.compile(r"^N(05|15|30)-(clear|continue)-([123])q(\d+)-r\d+$")


# --- quantities ----------------------------------------------------------------------
def usd_of(prices: dict, inp: float, out: float, cr: float, cw: float) -> float:
    return (prices["in"] * inp + prices["out"] * out + prices["cr"] * cr + prices["cw"] * cw) / 1e6


def quantities(prices: dict, inp: float, out: float, cr: float, cw: float) -> dict:
    return {"unc": float(inp + cw), "out": float(out), "cr": float(cr),
            "total": float(inp + out + cr + cw), "usd": usd_of(prices, inp, out, cr, cw)}


def assemble(prices: dict, comp: dict) -> dict:
    """Total tokens and dollars from the three components (unc is priced as a cache write)."""
    unc, out, cr = comp["unc"], comp["out"], comp["cr"]
    return {"unc": unc, "out": out, "cr": cr, "total": unc + out + cr,
            "usd": (prices["cw"] * unc + prices["out"] * out + prices["cr"] * cr) / 1e6}


# --- D3 loading -----------------------------------------------------------------------
def load_d3(path: str | Path) -> tuple[dict, dict]:
    """Returns ({"fresh": [...], "steps": [...]}, m0). Only counters and ids are read."""
    raw_fresh, raw_long = [], []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("condition") not in ("baseline", "long_session"):
                continue
            rec = {
                "task": str(r["task"]).split("_")[0], "rep": int(r["rep"]), "ts": str(r["ts"]),
                "ok": r.get("status") == "ok",
                "inp": int(r["main_input"]), "out": int(r["main_output"]),
                "cw": int(r["main_cache_write"]), "cr": int(r["main_cache_read"]),
                "calls_cum": int(r["api_calls"]), "cost": float(r["cost_usd"]),
                "first": int(r["first_context"]), "peak": int(r["peak_context"]),
            }
            (raw_fresh if r["condition"] == "baseline" else raw_long).append(rec)
    fresh = []
    for r in raw_fresh:
        q = quantities(PRICES_D3, r["inp"], r["out"], r["cr"], r["cw"])
        fresh.append({"task": r["task"], "rep": r["rep"], "calls": r["calls_cum"], **q})
    steps, mono, first_const, cost_dev, orders_ok = [], True, True, 0.0, True
    seqs: dict[int, list] = {}
    for r in raw_long:
        seqs.setdefault(r["rep"], []).append(r)
    for rep in sorted(seqs):
        seq = sorted(seqs[rep], key=lambda r: r["ts"])
        if tuple(r["task"] for r in seq) != D3_ORDER:
            orders_ok = False
        if len({r["first"] for r in seq}) != 1:
            first_const = False
        prev_calls, prev_cost, prev_peak = 0, 0.0, None
        for i, r in enumerate(seq):
            calls = r["calls_cum"] - prev_calls
            if calls <= 0 or (prev_peak is not None and r["peak"] < prev_peak):
                mono = False
            launch = r["first"]
            cstart = launch if prev_peak is None else prev_peak
            q = quantities(PRICES_D3, r["inp"], r["out"], r["cr"], r["cw"])
            inc = r["cost"] - prev_cost
            if inc > 0:
                cost_dev = max(cost_dev, abs(q["usd"] - inc) / inc)
            else:
                cost_dev = float("inf")
            steps.append({"task": r["task"], "rep": rep, "step": i, "calls": calls,
                          "launch": float(launch), "cstart": float(cstart),
                          "growth": float(r["peak"] - cstart), **q})
            prev_calls, prev_cost, prev_peak = r["calls_cum"], r["cost"], r["peak"]
    base_design = sorted((f["task"], f["rep"]) for f in fresh) == sorted(
        (t, i) for t in D3_ORDER for i in range(1, D3_REPS + 1))
    m0 = {
        "n_fresh": len(raw_fresh), "n_long": len(raw_long),
        "all_status_ok": all(r["ok"] for r in raw_fresh + raw_long),
        "design_ok": bool(base_design and orders_ok and len(seqs) == D3_REPS
                          and all(len(v) == len(D3_ORDER) for v in seqs.values())),
        "monotone": mono, "first_context_constant": first_const,
        "cost_identity_max_rel": cost_dev,
    }
    # design_ok fixes the rows: 6 tasks x 5 fresh replicates and 5 sequences of the 6 tasks (30 + 30)
    m0["all_ok"] = bool(m0["all_status_ok"] and m0["design_ok"] and mono and first_const
                        and cost_dev <= M0_COST_D3)
    return {"fresh": fresh, "steps": steps}, m0


# --- D4 loading -----------------------------------------------------------------------
def load_d4(path: str | Path) -> tuple[dict, dict]:
    clear, cont = [], []
    total_ok, cost_dev, ctx_ok = True, 0.0, True
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["test"] != "session":
                continue
            m = D4_PATTERN.match(r["run"])
            if not m:
                continue
            inp, out = int(r["input"]), int(r["output"])
            cr, cw = int(r["cache_read"]), int(r["cache_creation"])
            if inp + out + cr + cw != int(r["tokens_total"]):
                total_ok = False
            ctx = int(r["context_last_call"])
            growth = inp + cw
            if ctx < growth:
                ctx_ok = False
            q = quantities(PRICES_D4, inp, out, cr, cw)
            cost = float(r["cost_usd_list"])
            cost_dev = max(cost_dev, abs(q["usd"] - cost) / cost)
            rec = {"n": int(m.group(1)), "chain": int(m.group(3)), "q": r["question"],
                   "cstart": float(ctx - growth), "growth": float(growth), **q}
            (clear if m.group(2) == "clear" else cont).append(rec)
    cells = {(arm, n): 0 for arm in ("clear", "continue") for n in D4_N}
    for arm, rows in (("clear", clear), ("continue", cont)):
        for r in rows:
            cells[(arm, r["n"])] = cells.get((arm, r["n"]), 0) + 1
    design_ok = all(c == 9 for c in cells.values()) and all(
        sum(1 for r in rows if r["n"] == n and r["chain"] == c and r["q"] == q) == 1
        for rows in (clear, cont) for n in D4_N for c in D4_CHAINS for q in D4_QUESTIONS)
    m0 = {"n_clear": len(clear), "n_continue": len(cont), "design_ok": bool(design_ok),
          "totals_equal_counter_sum": total_ok, "context_at_least_growth": ctx_ok,
          "cost_identity_max_rel": cost_dev}
    # design_ok fixes the rows: nine runs in each of the six (N, arm) cells, one per chain and question
    m0["all_ok"] = bool(design_ok and total_ok and ctx_ok and cost_dev <= M0_COST_D4)
    return {"clear": clear, "cont": cont}, m0


# --- estimators -----------------------------------------------------------------------
def replay_cr(cr: float, cstart: float, growth: float, launch: float,
              calls: float | None) -> float:
    """Cache reads a fresh session would have made, holding the calls fixed.

    With the calls observed: cr - calls x (inherited context - launch) (R-calls). Without them:
    cr x (C + A/2 - e) / (C + A/2) with e = inherited context - launch (R-ctx). Floored at 0;
    nothing is removed when the step's start context is not above the launch."""
    e = max(0.0, cstart - launch)
    if calls is not None:
        return max(0.0, cr - calls * e)
    mid = cstart + growth / 2.0
    return cr * (mid - e) / mid          # (mid - e) = launch + growth / 2 > 0: no floor needed


def e1_components(step: dict, launch: float, mode: str) -> dict:
    cr = replay_cr(step["cr"], step["cstart"], step["growth"], launch,
                   step["calls"] if mode == "calls" else None)
    return {"unc": step["unc"], "out": step["out"], "cr": cr}


def ratio_from(truth: dict, pred: dict, groups: list, comp: str) -> float:
    """Sum of the groups' fresh means over the sum of their predictions (a shipped ratio)."""
    return sum(truth[g][comp] for g in groups) / sum(pred[g][comp] for g in groups)


def mean_of(rows: list[dict], key) -> dict:
    return {c: float(np.mean([key(r)[c] for r in rows])) for c in COMPONENTS}


def d3_predictions(data: dict, mode: str = "calls") -> list[dict]:
    """One record per grouped step: observed, truth, and the four estimators. The test task never
    enters the ratio (whole-task hold-out)."""
    fresh, steps = data["fresh"], data["steps"]
    tasks = sorted({s["task"] for s in steps})
    truth_c = {t: mean_of([f for f in fresh if f["task"] == t], lambda r: r) for t in tasks}
    truth_q = {t: {q: float(np.mean([f[q] for f in fresh if f["task"] == t])) for q in QUANTITIES}
               for t in tasks}
    e1 = [e1_components(s, s["launch"], mode) for s in steps]
    mean_e1 = {t: mean_of([e1[i] for i, s in enumerate(steps) if s["task"] == t], lambda r: r)
               for t in tasks}
    mean_obs = {t: mean_of([s for s in steps if s["task"] == t], lambda r: r) for t in tasks}
    recs = []
    for i, s in enumerate(steps):
        others = [u for u in tasks if u != s["task"]]
        k2 = {c: ratio_from(truth_c, mean_e1, others, c) for c in COMPONENTS}
        k3 = {c: ratio_from(truth_c, mean_obs, others, c) for c in COMPONENTS}
        obs = {c: s[c] for c in COMPONENTS}
        recs.append({
            "group": s["task"], "rep": s["rep"], "step": s["step"],
            "obs": {q: s[q] for q in QUANTITIES}, "truth": truth_q[s["task"]],
            "E0": {q: s[q] for q in QUANTITIES},
            "E1": assemble(PRICES_D3, e1[i]),
            "E2": assemble(PRICES_D3, {c: k2[c] * e1[i][c] for c in COMPONENTS}),
            "E3": assemble(PRICES_D3, {c: k3[c] * obs[c] for c in COMPONENTS}),
        })
    return recs


def d4_predictions(data: dict) -> list[dict]:
    """One record per continue run. Ratio and launch come from other questions and other chains
    (whole-question and whole-chain hold-out); the truth is the mean of all nine clear runs."""
    clear, cont = data["clear"], data["cont"]
    questions = sorted({r["q"] for r in clear})
    truth_q = {q: {k: float(np.mean([r[k] for r in clear if r["q"] == q])) for k in QUANTITIES}
               for q in questions}
    recs = []
    for chain, q in sorted({(r["chain"], r["q"]) for r in cont}):
        others = [u for u in questions if u != q]
        allowed_clear = [r for r in clear if r["chain"] != chain]
        allowed_cont = [r for r in cont if r["chain"] != chain]
        launch = float(np.median([r["cstart"] for r in allowed_clear if r["q"] != q]))
        truth_c = {u: mean_of([r for r in allowed_clear if r["q"] == u], lambda r: r)
                   for u in others}

        def e1_of(r):
            return e1_components({**r, "calls": None}, launch, "ctx")

        mean_e1 = {u: mean_of([r for r in allowed_cont if r["q"] == u], e1_of) for u in others}
        mean_obs = {u: mean_of([r for r in allowed_cont if r["q"] == u], lambda r: r)
                    for u in others}
        k2 = {c: ratio_from(truth_c, mean_e1, others, c) for c in COMPONENTS}
        k3 = {c: ratio_from(truth_c, mean_obs, others, c) for c in COMPONENTS}
        for r in (r for r in cont if r["chain"] == chain and r["q"] == q):
            e1 = e1_of(r)
            recs.append({
                "group": q, "n": r["n"], "chain": chain,
                "obs": {k: r[k] for k in QUANTITIES}, "truth": truth_q[q],
                "E0": {k: r[k] for k in QUANTITIES},
                "E1": assemble(PRICES_D4, e1),
                "E2": assemble(PRICES_D4, {c: k2[c] * e1[c] for c in COMPONENTS}),
                "E3": assemble(PRICES_D4, {c: k3[c] * r[c] for c in COMPONENTS}),
            })
    return recs


# --- noise floor and gates ---------------------------------------------------------------
def aa_errors(groups: dict[str, list[dict]]) -> dict[str, list[float]]:
    """|value / mean of the other fresh runs of the same task or question - 1| per quantity."""
    out = {q: [] for q in QUANTITIES}
    for runs in groups.values():
        for i, r in enumerate(runs):
            rest = [x for j, x in enumerate(runs) if j != i]
            for q in QUANTITIES:
                out[q].append(abs(r[q] / float(np.mean([x[q] for x in rest])) - 1))
    return out


def effective_limits(q: str, aa: list[float], use_max: bool = False) -> tuple[float, float]:
    a = np.asarray(aa, dtype=float)
    lim_med, lim_p90 = LIMITS[q]
    tail = float(np.max(a)) if use_max else float(np.percentile(a, 90, method="linear"))
    return max(lim_med, float(np.median(a))), max(lim_p90, tail)


def evaluate(recs: list[dict], aa: dict[str, list[float]]) -> dict:
    res = {}
    for q in QUANTITIES:
        lim_med, lim_p90 = effective_limits(q, aa[q])
        errs = {e: [r[e][q] / r["truth"][q] - 1 for r in recs] for e in ESTIMATORS}
        summ = {e: summarize_abs(errs[e]) for e in ESTIMATORS}
        cell = {"limit_median": round(lim_med, 6), "limit_p90": round(lim_p90, 6),
                "aa_median": round(float(np.median(aa[q])), 6),
                "aa_p90": round(float(np.percentile(aa[q], 90, method="linear")), 6)}
        for e in ESTIMATORS:
            informative, passes, verdict = gate_l3(summ[e], summ["E0"], lim_med, lim_p90)
            cell[e] = {**summ[e], "verdict": verdict, "gate_passes": bool(passes),
                       "placebo_informative": bool(informative),
                       "signed_median": round(float(np.median(errs[e])), 6)}
        cell["E1"]["share_at_or_below_truth"] = round(float(np.mean([x <= 0 for x in errs["E1"]])), 6)
        res[q] = cell
    return res


def saving(obs: float, base: float) -> float:
    return 1.0 - obs / base


def false_saving(recs: list[dict], q: str, est: str = "E2") -> dict:
    """Among records whose true saving is below 15%, the share where the estimator prints 15%+."""
    den = [r for r in recs if saving(r["obs"][q], r["truth"][q]) < SAVE_LIMIT]
    false = [r for r in den if saving(r["obs"][q], r[est][q]) >= SAVE_LIMIT]
    testable = len(den) >= MIN_DENOM
    share = len(false) / len(den) if den else None
    return {"n_below_15": len(den), "n_false": len(false),
            "share": None if share is None else round(share, 6),
            "testable": bool(testable), "ok": bool((not testable) or share <= FALSE_MAX)}


def coverage(recs: list[dict], q: str, w: float, est: str = "E2") -> dict:
    hit = [r[est][q] * (1 - w) <= r["truth"][q] <= r[est][q] * (1 + w) for r in recs]
    share = float(np.mean(hit))
    return {"half_width": round(w, 6), "width": round(2 * w, 6), "share": round(share, 6),
            "ok": bool(share >= COVER_MIN)}


def near_zero(recs: list[dict], est: str = "E2") -> dict:
    sel = [r for r in recs if abs(saving(r["obs"]["total"], r["truth"]["total"])) <= NEAR_ZERO]
    false = [r for r in sel if saving(r["obs"]["total"], r[est]["total"]) >= SAVE_LIMIT]
    return {"n": len(sel), "n_printing_15": len(false)}


def saving_of(recs: list[dict], q: str) -> float:
    return 1.0 - sum(r["obs"][q] for r in recs) / sum(r["truth"][q] for r in recs)


def judge(ev: dict, recs: list[dict], session: dict | None) -> dict:
    """The dataset verdict of addendum M."""
    g1 = all(ev[q]["E2"]["verdict"] == "SUPPORTED" for q in GATED)
    g2 = all(ev[q]["E2"]["median"] <= ev[q]["E3"]["median"] for q in GATED)
    g4 = {q: false_saving(recs, q) for q in ("total", "usd")}
    g5 = {q: coverage(recs, q, ev[q]["limit_p90"]) for q in ("total", "usd")}
    g3 = None if session is None else all(session[q]["verdict"] == "SUPPORTED" for q in ("total", "usd"))
    g4_ok = all(v["ok"] for v in g4.values())
    g5_ok = all(v["ok"] for v in g5.values())
    uninformative = all(ev[q]["E2"]["verdict"] == "NOT INFORMATIVE" for q in ("total", "usd"))
    full = g1 and g2 and g4_ok and g5_ok and (g3 is None or g3)
    if uninformative:
        verdict = "NOT INFORMATIVE"
    elif full:
        verdict = "SUPPORTED"
    elif ev["cr"]["E2"]["verdict"] == "SUPPORTED" and g2:
        verdict = "CANDIDATE"
    else:
        verdict = "NOT SUPPORTED"
    return {"verdict": verdict, "G1": bool(g1), "G2": bool(g2), "G3": g3, "G4": g4, "G5": g5,
            "near_zero": near_zero(recs)}


def overall(d3_verdict: str, d4_verdict: str) -> str:
    v = (d3_verdict, d4_verdict)
    if v == ("SUPPORTED", "SUPPORTED"):
        return "SUPPORTED AND USABLE ON THESE SUITES"
    if any(x in ("SUPPORTED", "CANDIDATE") for x in v):
        return "CANDIDATE"
    return "NOT SUPPORTED"


# --- D3 session level ---------------------------------------------------------------------
def d3_session(recs: list[dict], data: dict) -> dict:
    fresh = data["fresh"]
    tasks = sorted({f["task"] for f in fresh})
    reps = sorted({f["rep"] for f in fresh})
    out = {}
    for q in ("total", "usd"):
        truth = sum(np.mean([f[q] for f in fresh if f["task"] == t]) for t in tasks)
        sets = [sum(next(f[q] for f in fresh if f["task"] == t and f["rep"] == r) for t in tasks)
                for r in reps]
        aa = [abs(s / float(np.mean([x for j, x in enumerate(sets) if j != i])) - 1)
              for i, s in enumerate(sets)]
        lim_med, lim_max = effective_limits(q, aa, use_max=True)
        seq = sorted({r["rep"] for r in recs})
        e = {est: [sum(r[est][q] for r in recs if r["rep"] == s) / truth - 1 for s in seq]
             for est in ("E0", "E2")}
        summ = {est: {"median": float(np.median(np.abs(v))), "p90": float(np.max(np.abs(v)))}
                for est, v in e.items()}
        informative, passes, verdict = gate_l3(summ["E2"], summ["E0"], lim_med, lim_max)
        out[q] = {"n": len(seq), "limit_median": round(lim_med, 6), "limit_max": round(lim_max, 6),
                  "aa_median": round(float(np.median(aa)), 6), "aa_max": round(float(np.max(aa)), 6),
                  "E0": {k: round(v, 6) for k, v in summ["E0"].items()},
                  "E2": {k: round(v, 6) for k, v in summ["E2"].items()},
                  "E2_signed": [round(float(x), 6) for x in e["E2"]],
                  "placebo_informative": bool(informative), "gate_passes": bool(passes),
                  "verdict": verdict}
    return out


# --- run ------------------------------------------------------------------------------------
def by_group(rows: list[dict], key: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r[key], []).append(r)
    return out


def descriptive(recs: list[dict], by: str | None = None) -> dict:
    def cell(rs):
        return {q: round(saving_of(rs, q), 6) for q in QUANTITIES}
    out = {"all": cell(recs)}
    if by:
        for v in sorted({r[by] for r in recs}):
            out[f"{by}={v}"] = cell([r for r in recs if r[by] == v])
    return out


def run_d3(path) -> dict:
    data, m0 = load_d3(path)
    if not m0["all_ok"]:
        return {"m0": m0, "verdict": "NOT SCORED: M0 failed"}
    recs = d3_predictions(data, "calls")
    aa = aa_errors(by_group(data["fresh"], "task"))
    ev = evaluate(recs, aa)
    session = d3_session(recs, data)
    res = {"m0": m0, "n_predictions": len(recs), "evaluation": ev, "session": session,
           "descriptive": descriptive(recs), "judgement": judge(ev, recs, session)}
    ctx = d3_predictions(data, "ctx")
    ev_ctx = evaluate(ctx, aa)
    res["ctx_variant_not_gated"] = {q: {e: {k: ev_ctx[q][e][k] for k in ("median", "p90", "signed_median")}
                                        for e in ("E1", "E2")} for q in QUANTITIES}
    res["verdict"] = res["judgement"]["verdict"]
    return res


def run_d4(path) -> dict:
    data, m0 = load_d4(path)
    if not m0["all_ok"]:
        return {"m0": m0, "verdict": "NOT SCORED: M0 failed"}
    recs = d4_predictions(data)
    aa = aa_errors(by_group(data["clear"], "q"))
    ev = evaluate(recs, aa)
    res = {"m0": m0, "n_predictions": len(recs), "evaluation": ev,
           "descriptive": descriptive(recs, "n"), "judgement": judge(ev, recs, None)}
    res["by_n_median_abs_error_E2"] = {
        str(n): {q: round(float(np.median([abs(r["E2"][q] / r["truth"][q] - 1)
                                           for r in recs if r["n"] == n])), 6) for q in QUANTITIES}
        for n in D4_N}
    res["by_n_median_abs_error_E3"] = {
        str(n): {q: round(float(np.median([abs(r["E3"][q] / r["truth"][q] - 1)
                                           for r in recs if r["n"] == n])), 6) for q in QUANTITIES}
        for n in D4_N}
    res["verdict"] = res["judgement"]["verdict"]
    return res


def run(mpeker_path, kenseii_path) -> dict:
    d3, d4 = run_d3(mpeker_path), run_d4(kenseii_path)
    return {"addendum": "M", "d3": d3, "d4": d4, "verdict": overall(d3["verdict"], d4["verdict"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mpeker", required=True)
    ap.add_argument("--kenseii", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = run(a.mpeker, a.kenseii)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n")
    print(res["verdict"])


if __name__ == "__main__":
    main()
