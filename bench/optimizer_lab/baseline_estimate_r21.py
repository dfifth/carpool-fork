"""Round 21 (addendum V): an estimator of the no-Carpool call count derived from the papers, scored on the four paired batches.

Model (plan addendum V): log k = mu_a + d_t + g_ta + e, arm a in {F (one task per session), G (grouped)}. The task effect d_t cancels in
log g_t - Delta, so the only thing a grouped session cannot tell is the arm shift Delta = mu_G - mu_F (the call ratio rho = exp Delta). It
is estimated from a randomized holdout (unpaired: other tasks in each arm), from an outside prior (other fixtures) or from both.

Estimators on calls (zero model calls), judged on the grouped task-turns at positions 2 to 6 of a session whose own tasks never enter
the calibration:

  K0   placebo, ratio 1                    K3   local ratio with shrinkage w = 0.8 on the task's own deviation
  K1   outside ratio (prior mean)          K4   K2 and the outside prior by precision weights (primary)
  K2   local ratio from N_CAL grouped task-turns and N_CAL other tasks' fresh runs (one random fresh run each)
  E0h  history level: geometric mean of the fresh calls of the N_CAL fresh-arm tasks;   E10  rho 0.72, lambda 0.8 (reference)

Run:  PYTHONPATH=. python3 -m bench.optimizer_lab.baseline_estimate_r21 score --out bench/optimizer_lab/results/baseline-estimate-r21.json

Reads only stored aggregate rows (`results/baseline-estimate-r13-runs.json`, `-r15-`, `-r16-`, `-r20-runs.json`), the stored outside ratios
(`results/prior-art-call-count.json`) and `results/baseline-estimate-r17.json` (for the real-user spread). No model call, no text.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r14 as r14
from bench.optimizer_lab.baseline_estimate_r11 import gate_l3, summarize_abs

RES = Path(__file__).parent / "results"

# --- frozen constants (addendum V) ---------------------------------------------------------------------------
SEED = 21021
N_CAL = 9                          # grouped task-turns and fresh-arm tasks in the calibration
N_DRAWS = 200                      # random calibration splits per session
N_GRID = (3, 6, 9)                 # holdout sizes of the descriptive curve and of D2
W_SHRINK = 0.8                     # K3 (inherited from E8 and E10, not fitted here)
RHO_E10, LAMBDA_E10 = 0.72, 0.8
VAR_FLOOR = 0.0025                 # a floor on K2's log variance (sd 0.05): only a calibration sample of identical counts reaches it
T90_DF8 = 1.8595                   # Student t, 0.95 quantile, 8 degrees of freedom (K4 interval)
T90_DF7 = 1.8946                   # the same with 7 degrees of freedom (leave-one-out table of the outside draws)
Z_MEDIAN = 0.6745
P1_LIMITS = (0.10, 0.20)           # session calls: (median, 90th percentile) of the absolute error
P2_BASE = (0.15, 0.35)             # task calls, before the A/A floor
SAVE_PRINT = 0.15                  # a call saving of 15% or more is "printed"
FALSE_MAX = 0.10
COVER_MIN = 0.85
HALF_WIDTH_MAX = 0.25
D1_FACTOR = 1.3
D2_TOL = 0.25
ESTIMATORS = ("K0", "K1", "K2", "K3", "K4", "E0h", "E10")
PRIMARY = "K4"
BATCHES = {"A": "baseline-estimate-r13-runs.json", "B": "baseline-estimate-r15-runs.json",
           "C": "baseline-estimate-r16-runs.json", "D": "baseline-estimate-r20-runs.json"}
FIXTURE_OF = {"A": "confirm3", "B": "confirm3", "C": "confirm3", "D": "spread20"}
POOL_IDS = ("noreset-opus", "noreset-gpt", "noreset-deepseek", "study-arsentev-later", "codeunlimited-run",
            "study-mpeker-later", "study-kenseii-later")
PRICED = ("K0", "K2", "K4", "E10")


# --- data ----------------------------------------------------------------------------------------------------
def load_batches(res_dir: Path = RES) -> dict[str, list[dict]]:
    return {b: json.loads((res_dir / f).read_text())["rows"] for b, f in BATCHES.items()}


def fresh_by_task(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        if r["kind"] == "fresh":
            out.setdefault(r["task"], []).append(r)
    return out


def truth_calls(rows: list[dict]) -> dict[str, float]:
    return {t: float(np.mean([x["k"] for x in v])) for t, v in fresh_by_task(rows).items()}


def ratio_of_sums(rows_list: list[list[dict]]) -> float:
    """Grouped calls over the mean fresh calls of the same tasks, positions 2 to 6, pooled over the row lists."""
    g = f = 0.0
    for rows in rows_list:
        tc = truth_calls(rows)
        for r in rows:
            if r["kind"] == "grouped" and r["pos"] >= 2:
                g += r["k"]
                f += tc[r["task"]]
    return g / f


def fixture_draws(batches: dict[str, list[dict]]) -> dict[str, float]:
    return {"confirm3": ratio_of_sums([batches[b] for b in ("A", "B", "C")]), "spread20": ratio_of_sums([batches["D"]])}


def outside_draws(prior_art: dict) -> dict[str, float]:
    by = {e["id"]: e for e in prior_art["call_ratios"]}
    return {i: float(by[i]["ratio_low"]) for i in POOL_IDS}


def prior_of(draws: dict[str, float], held_out: str) -> dict:
    """Mean and sd of the log ratios of every draw but the held-out fixture's own."""
    logs = np.log([v for k, v in draws.items() if k != held_out])
    return {"mu": float(np.mean(logs)), "theta": float(np.std(logs, ddof=1)), "n": int(len(logs))}


def noise_var(rows: list[dict]) -> tuple[float, int]:
    """Pooled within-task variance of log fresh calls and the number of fresh runs per task (the smallest)."""
    groups = fresh_by_task(rows)
    v = [np.var(np.log([x["k"] for x in runs]), ddof=1) for runs in groups.values() if len(runs) >= 2]
    return float(np.mean(v)), min(len(r) for r in groups.values())


# --- estimators ----------------------------------------------------------------------------------------------
def local_delta(log_g: np.ndarray, log_f: np.ndarray) -> tuple[float, float]:
    """Unpaired arm shift (mean log grouped - mean log fresh) and its variance."""
    n_g, n_f = len(log_g), len(log_f)
    if n_g < 2 or n_f < 2:
        raise ValueError("each arm needs at least two calibration tasks")
    var = float(np.var(log_g, ddof=1) / n_g + np.var(log_f, ddof=1) / n_f)
    return float(np.mean(log_g) - np.mean(log_f)), max(var, VAR_FLOOR)


def pool(delta_loc: float, var_loc: float, mu: float, theta: float) -> tuple[float, float]:
    """Precision-weighted combination of the local estimate and the outside prior; returns (Delta, variance)."""
    if var_loc <= 0 or theta <= 0:
        raise ValueError("variances must be positive")
    p_loc, p_pri = 1.0 / var_loc, 1.0 / theta ** 2
    return (delta_loc * p_loc + mu * p_pri) / (p_loc + p_pri), 1.0 / (p_loc + p_pri)


def estimates(k: np.ndarray, kbar: float, log_g_cal: np.ndarray, log_f_cal: np.ndarray, prior: dict) -> dict:
    """Per estimator: the fresh call counts of the judged tasks, plus the K4 log-scale variance and the shifts."""
    d_loc, v_loc = local_delta(log_g_cal, log_f_cal)
    d_post, v_post = pool(d_loc, v_loc, prior["mu"], prior["theta"])
    mean_g, mean_f = float(np.mean(log_g_cal)), float(np.mean(log_f_cal))
    out = {
        "K0": k.astype(float),
        "K1": k / np.exp(prior["mu"]),
        "K2": k / np.exp(d_loc),
        "K3": np.exp(mean_f + W_SHRINK * (np.log(k) - mean_g)),
        "K4": k / np.exp(d_post),
        "E0h": np.full(len(k), np.exp(mean_f)),
        "E10": np.array([r14.khat(float(x), kbar, RHO_E10, LAMBDA_E10) for x in k]),
    }
    return {"est": out, "d_loc": d_loc, "v_loc": v_loc, "d_post": d_post, "v_post": v_post}


# --- calibration draws ---------------------------------------------------------------------------------------
def draw_calibration(others: list[dict], fresh: dict[str, list[dict]], rng: np.random.Generator, n: int = N_CAL):
    """N_CAL grouped task-turns at positions >= 2 of the other sessions, and the other tasks of those sessions as the fresh
    arm (one random fresh run each). The two arms hold different tasks. Returns (G rows, F tasks, F run index)."""
    elig = [r for r in others if r["pos"] >= 2]
    if len(elig) < n:
        raise ValueError("not enough grouped task-turns to calibrate")
    perm = rng.permutation(len(elig))
    g_rows = [elig[i] for i in perm[:n]]
    g_tasks = {r["task"] for r in g_rows}
    rest = sorted({r["task"] for r in others} - g_tasks)
    if len(rest) < n:
        raise ValueError("not enough tasks for the fresh arm")
    f_tasks = [rest[i] for i in rng.permutation(len(rest))[:n]]
    f_idx = [int(rng.integers(len(fresh[t]))) for t in f_tasks]
    return g_rows, f_tasks, f_idx


def session_cases(rows: list[dict], prior: dict, rng: np.random.Generator, aa: bool = False, priced: bool = False) -> list[dict]:
    """One record per (session, draw). With `aa`, the grouped calls (calibration and judged) are other fresh runs of the same
    tasks and the truth is the mean of the task's remaining runs (a true ratio of 1)."""
    sess = r13.session_rows(rows)
    fresh = fresh_by_task(rows)
    tc = truth_calls(rows)
    sig2, m_f = noise_var(rows)
    cases = []
    for s in sorted(sess):
        rs = sess[s]
        judged = [r for r in rs if r["pos"] >= 2]
        others = [r for u in sorted(sess) if u != s for r in sess[u]]
        launch = r13.launch_of(rs[0])
        for d in range(N_DRAWS):
            g_rows, f_tasks, f_idx = draw_calibration(others, fresh, rng)
            if aa:
                g_k = [float(fresh[r["task"]][int(rng.integers(len(fresh[r["task"]])))]["k"]) for r in g_rows]
                j_idx = [int(rng.integers(len(fresh[r["task"]]))) for r in judged]
                k = np.array([float(fresh[r["task"]][i]["k"]) for r, i in zip(judged, j_idx)])
                truth_t = np.array([float(np.mean([x["k"] for j, x in enumerate(fresh[r["task"]]) if j != i]))
                                    for r, i in zip(judged, j_idx)])
            else:
                g_k = [float(r["k"]) for r in g_rows]
                k = np.array([float(r["k"]) for r in judged])
                truth_t = np.array([tc[r["task"]] for r in judged])
            f_k = [float(fresh[t][i]["k"]) for t, i in zip(f_tasks, f_idx)]
            kbar = float(np.mean(k))
            rec = {"session": s, "draw": d, "truth_t": truth_t, "k": k, "by_n": {}}
            for n in N_GRID:
                e = estimates(k, kbar, np.log(g_k[:n]), np.log(f_k[:n]), prior)
                if n == N_CAL:
                    rec["est"] = e["est"]
                    rec["d_loc"], rec["d_post"], rec["v_post"], rec["v_loc"] = e["d_loc"], e["d_post"], e["v_post"], e["v_loc"]
                rec["by_n"][n] = float(e["est"]["K2"].sum() / truth_t.sum() - 1)
            half = T90_DF8 * np.sqrt(rec["v_post"] + sig2 * (1.0 + 1.0 / m_f) / len(judged))
            rec["half"] = float(half)
            if priced and not aa:
                rec["priced"] = _priced(judged, rec["est"], launch, rows)
            cases.append(rec)
    return cases


def _priced(judged: list[dict], est: dict, launch: dict, rows: list[dict]) -> dict:
    """Total tokens and dollars of a fresh run with the estimated number of calls (the replay chain of rounds 14 to 20), by session."""
    fresh = fresh_by_task(rows)
    truth = {q: 0.0 for q in ("total", "usd")}
    for r in judged:
        mq = r13.mean_quantities([r13.assemble(r13.row_components(x)) for x in fresh[r["task"]]])
        for q in truth:
            truth[q] += mq[q]
    out = {}
    for name in PRICED:
        tot = {q: 0.0 for q in truth}
        for r, kk in zip(judged, est[name]):
            a = r13.assemble(r14.e8_components(r, launch, float(kk)))
            for q in tot:
                tot[q] += a[q]
        out[name] = {q: tot[q] / truth[q] - 1 for q in truth}
    return out


# --- scoring -------------------------------------------------------------------------------------------------
def abs_stats(errs) -> dict:
    return summarize_abs(errs)


def aa_floor(rows: list[dict]) -> tuple[float, float]:
    """|run / mean of the task's other runs - 1| on calls: median and 90th percentile."""
    errs = []
    for runs in fresh_by_task(rows).values():
        ks = [x["k"] for x in runs]
        for i, v in enumerate(ks):
            errs.append(abs(v / float(np.mean([x for j, x in enumerate(ks) if j != i])) - 1))
    return float(np.median(errs)), float(np.percentile(errs, 90, method="linear"))


def session_errors(cases: list[dict]) -> dict[str, list[float]]:
    return {e: [float(c["est"][e].sum() / c["truth_t"].sum() - 1) for c in cases] for e in ESTIMATORS}


def task_errors(cases: list[dict]) -> dict[str, list[float]]:
    return {e: [float(x) for c in cases for x in (c["est"][e] / c["truth_t"] - 1)] for e in ESTIMATORS}


def formula_median(rows_list: list[list[dict]]) -> dict:
    """D1: the plan's formula for K2: 0.6745 sqrt(s_G^2 / n + s_F^2 / n + sigma^2 (1 + 1 / m_f) / m), logs, sd over the fixture."""
    g = np.log([r["k"] for rows in rows_list for r in rows if r["kind"] == "grouped" and r["pos"] >= 2])
    f = np.log([r["k"] for rows in rows_list for r in rows if r["kind"] == "fresh"])
    sig2 = float(np.mean([noise_var(rows)[0] for rows in rows_list]))
    m_f = min(noise_var(rows)[1] for rows in rows_list)
    v = float(np.var(g, ddof=1) / N_CAL + np.var(f, ddof=1) / N_CAL + sig2 * (1 + 1 / m_f) / 5)
    return {"s_g": float(np.std(g, ddof=1)), "s_f": float(np.std(f, ddof=1)), "sigma2": sig2, "m_f": m_f,
            "median": Z_MEDIAN * float(np.sqrt(v))}


def sample_size(s: float, limit: float) -> int:
    """Holdout tasks per arm for a median error of `limit` when each arm's log sd is s (K2 with the task noise ignored)."""
    return int(np.ceil(2.0 * (Z_MEDIAN * s / limit) ** 2))


def fixture_block(name: str, batches: dict[str, list[dict]], letters: tuple[str, ...], draws: dict[str, float], rng) -> dict:
    prior = prior_of(draws, name)
    cases, aa_cases = [], []
    for b in letters:
        cases += session_cases(batches[b], prior, rng, priced=True)
    for b in letters:
        aa_cases += session_cases(batches[b], prior, rng, aa=True)
    rows_list = [batches[b] for b in letters]
    sess = session_errors(cases)
    task = task_errors(cases)
    aa_med, aa_p90 = zip(*(aa_floor(r) for r in rows_list))
    lim2 = (max(P2_BASE[0], float(np.mean(aa_med))), max(P2_BASE[1], float(np.mean(aa_p90))))
    summ_s = {e: abs_stats(v) for e, v in sess.items()}
    summ_t = {e: abs_stats(v) for e, v in task.items()}
    informative, p1_pass, p1_verdict = gate_l3(summ_s[PRIMARY], summ_s["K0"], P1_LIMITS[0], P1_LIMITS[1])
    p2_pass = summ_t[PRIMARY]["median"] <= lim2[0] and summ_t[PRIMARY]["p90"] <= lim2[1]
    printed = {e: float(np.mean([float(np.exp(c["d_post"]) <= 1 - SAVE_PRINT) if e == "K4" else float(np.exp(c["d_loc"]) <= 1 - SAVE_PRINT)
                                  for c in aa_cases])) for e in ("K2", "K4")}
    p3_pass = printed["K4"] <= FALSE_MAX
    cover = float(np.mean([abs(np.log(c["est"]["K4"].sum() / c["truth_t"].sum())) <= c["half"] for c in cases]))
    half_w = float(np.median([np.exp(c["half"]) - 1 for c in cases]))
    p4_pass = cover >= COVER_MIN and half_w <= HALF_WIDTH_MAX
    p5 = {e: bool(summ_s[PRIMARY]["median"] < summ_s[e]["median"]) for e in ("K0", "E0h", "E10")}
    form = formula_median(rows_list)
    sim_med = float(np.median([abs(np.log(c["est"]["K2"].sum() / c["truth_t"].sum())) for c in cases]))
    d1_ratio = sim_med / form["median"]
    by_n = {str(n): abs_stats([c["by_n"][n] for c in cases])["median"] for n in N_GRID}
    d2_ratios = {"n3_over_n9": by_n["3"] / by_n["9"], "n6_over_n9": by_n["6"] / by_n["9"]}
    d2_expect = {"n3_over_n9": float(np.sqrt(3.0)), "n6_over_n9": float(np.sqrt(1.5))}
    d2_pass = all(abs(d2_ratios[k] / d2_expect[k] - 1) <= D2_TOL for k in d2_ratios)
    priced = {e: {q: abs_stats([c["priced"][e][q] for c in cases]) for q in ("total", "usd")} for e in PRICED}
    per_session = {s: float(np.median(np.abs([x for c, x in zip(cases, sess[PRIMARY]) if c["session"] == s]))) for s in sorted({c["session"] for c in cases})}
    return {
        "prior": prior, "n_sessions": len({(c["session"]) for c in cases}), "n_cases": len(cases),
        "session": summ_s, "task": summ_t, "limits": {"session": list(P1_LIMITS), "task": list(lim2),
                                                      "aa_median": float(np.mean(aa_med)), "aa_p90": float(np.mean(aa_p90))},
        "signed_median_session": {e: float(np.median(v)) for e, v in sess.items()},
        "P1": {"informative": bool(informative), "passes": bool(p1_pass), "verdict": p1_verdict},
        "P2": {"passes": bool(p2_pass)},
        "P3": {"printed_share": printed, "passes": bool(p3_pass), "limit": FALSE_MAX, "n_cases": len(aa_cases)},
        "P4": {"coverage": cover, "median_half_width": half_w, "passes": bool(p4_pass)},
        "P5": {"beats": p5, "passes": bool(all(p5.values()))},
        "D1": {**form, "simulated_median_log": sim_med, "ratio": d1_ratio, "passes": bool(1 / D1_FACTOR <= d1_ratio <= D1_FACTOR)},
        "D2": {"median_by_n": by_n, "ratios": d2_ratios, "expected": d2_expect, "passes": bool(d2_pass)},
        "priced_session": priced, "median_error_by_session": per_session,
    }


def loo_table(draws: dict[str, float]) -> dict:
    """K1 on its own: each draw predicted from the others (log scale), the interval of the prior and whether it covers."""
    rows = {}
    for k in sorted(draws):
        p = prior_of(draws, k)
        half = T90_DF7 * p["theta"] * np.sqrt(1 + 1.0 / p["n"])
        err = float(np.log(draws[k]) - p["mu"])
        rows[k] = {"ratio": draws[k], "prior_ratio": float(np.exp(p["mu"])), "log_error": err, "half": float(half), "covered": bool(abs(err) <= half)}
    return {"draws": rows, "coverage": float(np.mean([v["covered"] for v in rows.values()])),
            "median_abs_log_error": float(np.median([abs(v["log_error"]) for v in rows.values()]))}


def verdicts(fx: dict, d2_ok: bool) -> dict:
    c, s = fx["confirm3"], fx["spread20"]

    def gates(b):
        return b["P1"]["verdict"] == "SUPPORTED" and b["P2"]["passes"] and b["P3"]["passes"] and b["P4"]["passes"] and b["P5"]["passes"]

    d1_ok = c["D1"]["passes"] and s["D1"]["passes"]
    derivation = d1_ok and d2_ok
    if gates(c) and gates(s) and derivation:
        v = "SUPPORTED"
    elif gates(c) and derivation:
        v = "CANDIDATE"
    else:
        v = "NOT SUPPORTED"
    return {"primary": PRIMARY, "estimator": v, "derivation": "HOLDS" if derivation else "DOES NOT HOLD",
            "gates_confirm3": bool(gates(c)), "gates_spread20": bool(gates(s)), "D1": bool(d1_ok), "D2": bool(d2_ok)}


def score(batches: dict[str, list[dict]], prior_art: dict, r17: dict) -> dict:
    rng = np.random.default_rng(SEED)
    draws = outside_draws(prior_art) | fixture_draws(batches)
    fx = {"confirm3": fixture_block("confirm3", batches, ("A", "B", "C"), draws, rng),
          "spread20": fixture_block("spread20", batches, ("D",), draws, rng)}
    cv = float(r17["R1"]["median_within_user_cv_calls"])
    s_real = float(np.sqrt(np.log(1 + cv ** 2)))
    sizes = {name: {"s": s, "n_per_arm_median_10": sample_size(s, 0.10), "n_per_arm_median_20": sample_size(s, 0.20)}
             for name, s in (("confirm3", fx["confirm3"]["D1"]["s_f"]), ("spread20", fx["spread20"]["D1"]["s_f"]),
                             ("real_users_round17", s_real))}
    return {
        "label": "round 21 (addendum V): call-count estimators derived from the papers, scored once on the stored rows; no model call",
        "constants": {"seed": SEED, "n_cal": N_CAL, "n_draws": N_DRAWS, "w_shrink": W_SHRINK, "rho_e10": RHO_E10, "lambda_e10": LAMBDA_E10,
                      "p1_limits": list(P1_LIMITS), "p2_base": list(P2_BASE), "save_print": SAVE_PRINT, "false_max": FALSE_MAX,
                      "cover_min": COVER_MIN, "half_width_max": HALF_WIDTH_MAX, "d1_factor": D1_FACTOR, "d2_tol": D2_TOL},
        "draws": draws, "fixtures": fx, "outside_loo": loo_table(draws), "sample_size": sizes,
        "verdicts": verdicts(fx, fx["spread20"]["D2"]["passes"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    batches = load_batches()
    result = score(batches, json.loads((RES / "prior-art-call-count.json").read_text()),
                   json.loads((RES / "baseline-estimate-r17.json").read_text()))
    Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps(result["verdicts"]))


if __name__ == "__main__":
    main()
