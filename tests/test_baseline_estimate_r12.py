"""Synthetic tests for round 12 (addendum M): loaders, replay, ratios, hold-outs, gates, verdicts."""
from __future__ import annotations

import copy
import csv
import json

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r12 as m

L = 20000
TASKS = {"t1": (4, 2000), "t2": (5, 2500), "t3": (4, 3000), "t4": (6, 2000), "t5": (3, 4000),
         "t6": (4, 3500)}                       # task -> (calls, growth per call)
ORDER = m.D3_ORDER


# --- synthetic D3 -----------------------------------------------------------------------
def d3_rows(grouped_calls=None, out_noise=None, cr_noise=None, tamper=None):
    """Fresh runs and long sequences from one mechanism: context at call j is C + j g."""
    rows, ts = [], 0

    def counters(k, g, c, out):
        return {"main_input": 10, "main_output": out, "main_cache_write": k * g,
                "main_cache_read": int(sum(c + j * g for j in range(k)))}

    for task, (k, g) in TASKS.items():
        for rep in range(1, 6):
            out = 600 * k + (out_noise.get((task, rep), 0) if out_noise else 0)
            cnt = counters(k, g, L, out)
            if cr_noise:
                cnt["main_cache_read"] += cr_noise.get((task, rep), 0)
            q = m.quantities(m.PRICES_D3, 10, out, cnt["main_cache_read"], cnt["main_cache_write"])
            ts += 1
            rows.append({"condition": "baseline", "task": f"{task}_x", "rep": rep,
                         "ts": f"2026-12-10T00:{ts:04d}", "status": "ok", **cnt,
                         "api_calls": k, "cost_usd": q["usd"], "first_context": L,
                         "peak_context": L + k * g})
    for rep in range(1, 6):
        c, calls, cost = L, 0, 0.0
        for task in ORDER:
            k, g = TASKS[task]
            kk = grouped_calls[task] if grouped_calls else k
            out = 600 * kk
            cnt = counters(kk, g, c, out)
            q = m.quantities(m.PRICES_D3, 10, out, cnt["main_cache_read"], cnt["main_cache_write"])
            calls += kk
            cost += q["usd"]
            ts += 1
            rows.append({"condition": "long_session", "task": f"{task}_x", "rep": rep,
                         "ts": f"2026-12-10T01:{ts:04d}", "status": "ok", **cnt,
                         "api_calls": calls, "cost_usd": cost, "first_context": L,
                         "peak_context": c + kk * g})
            c = c + kk * g
    rows.append({"condition": "plan_mode", "task": "t1_x", "rep": 1, "ts": "x", "status": "rate_limited"})
    if tamper:
        tamper(rows)
    return rows


def write_jsonl(path, rows):
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return path


# --- synthetic D4 -----------------------------------------------------------------------
Q_SPEC = {"q4": (6, 6000), "q7": (4, 4000), "q9": (3, 3000)}      # question -> (calls, growth)
CSV_HEAD = ["test", "run", "question", "model", "effort", "template", "mcp", "tokens_total", "input",
            "output", "cache_read", "cache_creation", "cost_usd_list", "turns",
            "context_last_call", "wall_s", "correct"]


def d4_rows(clear_launch=12000, jitter=False, tamper=None):
    rows, rep = [], 0
    for n in m.D4_N:
        for arm in ("clear", "continue"):
            for chain in m.D4_CHAINS:
                for q, (k, a) in Q_SPEC.items():
                    start = clear_launch if arm == "clear" else 12000 + 8000 * n
                    inp, out = 10, 300 * k
                    cw = a - inp
                    cr = int(k * (start + a / 2))
                    rep += 1
                    if jitter:
                        f = 1 + 0.05 * ((rep * 7) % 5 - 2)
                        cr, out = int(cr * f), int(out * (2 - f))
                    qs = m.quantities(m.PRICES_D4, inp, out, cr, cw)
                    rows.append({"test": "session", "run": f"N{n:02d}-{arm}-{chain}{q}-r{rep}",
                                 "question": q, "model": "sonnet", "effort": "medium",
                                 "template": "plain", "mcp": "strict",
                                 "tokens_total": int(qs["total"]), "input": inp, "output": out,
                                 "cache_read": cr, "cache_creation": cw,
                                 "cost_usd_list": qs["usd"], "turns": 2 * k,
                                 "context_last_call": int(start + a), "wall_s": 1.0, "correct": 1})
    rows.append({"test": "caveman", "run": "caveman-q1-r1", "question": "q1", "model": "sonnet",
                 "effort": "m", "template": "t", "mcp": "s", "tokens_total": 1, "input": 1,
                 "output": 0, "cache_read": 0, "cache_creation": 0, "cost_usd_list": 1.0,
                 "turns": 1, "context_last_call": 1, "wall_s": 1, "correct": 1})
    rows.append({"test": "session", "run": "build-r1-t01", "question": "", "model": "sonnet",
                 "effort": "m", "template": "t", "mcp": "s", "tokens_total": 1, "input": 1,
                 "output": 0, "cache_read": 0, "cache_creation": 0, "cost_usd_list": 1.0,
                 "turns": 1, "context_last_call": 1, "wall_s": 1, "correct": ""})
    if tamper:
        tamper(rows)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_HEAD)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


# --- pure helpers ---------------------------------------------------------------------
def test_quantities_and_assemble():
    q = m.quantities(m.PRICES_D3, 10, 1000, 200000, 5000)
    assert q["unc"] == 5010 and q["out"] == 1000 and q["cr"] == 200000
    assert q["total"] == 206010
    assert q["usd"] == pytest.approx((2 * 10 + 10 * 1000 + 0.2 * 200000 + 4 * 5000) / 1e6)
    a = m.assemble(m.PRICES_D4, {"unc": 5000, "out": 1000, "cr": 200000})
    assert a["total"] == 206000
    assert a["usd"] == pytest.approx((4 * 5000 + 10 * 1000 + 0.1 * 200000) / 1e6)


def test_replay_with_calls():
    assert m.replay_cr(1_000_000, 50000, 8000, 20000, 4) == 1_000_000 - 4 * 30000


def test_replay_floor_and_no_inherited_context():
    assert m.replay_cr(100_000, 50000, 8000, 20000, 10) == 0.0
    assert m.replay_cr(100_000, 15000, 8000, 20000, 4) == 100_000
    assert m.replay_cr(100_000, 15000, 8000, 20000, None) == 100_000


def test_replay_ctx_value():
    mid = 50000 + 5000
    assert m.replay_cr(800_000, 50000, 10000, 20000, None) == pytest.approx(800_000 * (mid - 30000) / mid)


def test_ratio_from_hand():
    truth = {"a": {"unc": 10.0}, "b": {"unc": 30.0}, "c": {"unc": 99.0}}
    pred = {"a": {"unc": 5.0}, "b": {"unc": 10.0}, "c": {"unc": 1.0}}
    assert m.ratio_from(truth, pred, ["a", "b"], "unc") == pytest.approx(40 / 15)
    assert m.ratio_from(truth, pred, ["b"], "unc") == pytest.approx(3.0)


def test_aa_errors_hand():
    runs = [{q: v for q in m.QUANTITIES} for v in (10.0, 20.0, 30.0)]
    out = m.aa_errors({"g": runs})
    assert out["usd"] == pytest.approx([0.6, 0.0, 1.0])


def test_effective_limits_take_the_larger():
    aa = [0.0, 0.5, 0.5, 0.5, 0.5]
    med, p90 = m.effective_limits("usd", aa)
    assert med == 0.5 and p90 == pytest.approx(0.5)
    med2, p902 = m.effective_limits("usd", [0.01] * 5)
    assert (med2, p902) == (0.12, 0.25)
    assert m.effective_limits("total", [0.01, 0.02, 0.03, 0.04, 0.9], use_max=True)[1] == 0.9
    assert m.effective_limits("total", [0.01, 0.02, 0.03, 0.04, 0.9])[1] < 0.9


def test_saving_and_saving_of():
    assert m.saving(80.0, 100.0) == pytest.approx(0.2)
    recs = [{"obs": {"usd": 80.0}, "truth": {"usd": 100.0}}, {"obs": {"usd": 120.0}, "truth": {"usd": 100.0}}]
    assert m.saving_of(recs, "usd") == pytest.approx(0.0)


def rec(obs, truth, pred, q="total"):
    return {"obs": {q: obs}, "truth": {q: truth}, "E2": {q: pred}}


def test_false_saving_boundaries():
    # 10 records with true saving below 15%; one prints 15%+ -> share 0.10, still ok
    recs = [rec(100.0, 100.0, 100.0) for _ in range(9)] + [rec(100.0, 100.0, 117.7)]
    out = m.false_saving(recs, "total")
    assert out["n_below_15"] == 10 and out["n_false"] == 1 and out["share"] == 0.1 and out["ok"]
    recs[0] = rec(100.0, 100.0, 118.0)
    out = m.false_saving(recs, "total")
    assert out["n_false"] == 2 and not out["ok"]


def test_false_saving_exactly_fifteen_percent_counts_and_true_saving_excluded():
    recs = [rec(85.0, 100.0, 100.0)] + [rec(100.0, 100.0, 100.0)] * 4
    out = m.false_saving(recs, "total")
    assert out["n_below_15"] == 4                   # true saving exactly 15% is not below 15%
    recs2 = [rec(100.0, 100.0, 100 / 0.85)] + [rec(100.0, 100.0, 100.0)] * 4
    assert m.false_saving(recs2, "total")["n_false"] == 1     # printed saving 15.0% counts


def test_false_saving_not_testable_below_five():
    recs = [rec(100.0, 100.0, 200.0)] * 4 + [rec(50.0, 100.0, 50.0)] * 3
    out = m.false_saving(recs, "total")
    assert out["n_below_15"] == 4 and not out["testable"] and out["ok"]
    assert m.false_saving([], "total")["share"] is None


def test_coverage_inclusive_and_width():
    recs = [rec(1.0, 90.0, 100.0), rec(1.0, 110.0, 100.0), rec(1.0, 111.0, 100.0), rec(1.0, 80.0, 100.0)]
    out = m.coverage(recs, "total", 0.10)
    assert out["share"] == 0.5 and out["width"] == 0.2 and not out["ok"]
    out = m.coverage(recs[:2], "total", 0.10)
    assert out["share"] == 1.0 and out["ok"]
    four_of_five = [rec(1.0, 100.0, 100.0)] * 4 + [rec(1.0, 500.0, 100.0)]
    assert m.coverage(four_of_five, "total", 0.2)["ok"]       # 0.8 is enough
    assert not m.coverage([rec(1.0, 100.0, 100.0)] * 3 + [rec(1.0, 500.0, 100.0)] * 2, "total", 0.2)["ok"]


def test_near_zero_counts_printed_savings():
    recs = [rec(100.0, 103.0, 120.0), rec(100.0, 96.0, 100.0), rec(100.0, 100.0, 116.0), rec(60.0, 100.0, 100.0)]
    out = m.near_zero(recs)
    assert out == {"n": 3, "n_printing_15": 1}


# --- gates, evaluation, verdicts ------------------------------------------------------------
def make_recs(e2_err, e0_err, e3_err=None, n=10):
    out = []
    for _ in range(n):
        base = {"unc": 100.0, "out": 100.0, "cr": 100.0, "total": 100.0, "usd": 100.0}
        out.append({"obs": dict(base), "truth": dict(base),
                    "E0": {q: 100.0 * (1 + e0_err) for q in m.QUANTITIES},
                    "E1": {q: 100.0 for q in m.QUANTITIES},
                    "E2": {q: 100.0 * (1 + e2_err) for q in m.QUANTITIES},
                    "E3": {q: 100.0 * (1 + (e3_err if e3_err is not None else e2_err)) for q in m.QUANTITIES}})
    return out


ZERO_AA = {q: [0.0] * 5 for q in m.QUANTITIES}


def test_evaluate_gate_and_strict_placebo():
    ev = m.evaluate(make_recs(0.05, 0.30), ZERO_AA)
    assert ev["usd"]["E2"]["verdict"] == "SUPPORTED"
    ev = m.evaluate(make_recs(0.13, 0.30), ZERO_AA)
    assert ev["usd"]["E2"]["verdict"] == "NOT SUPPORTED" and ev["total"]["E2"]["verdict"] == "NOT SUPPORTED"
    ev = m.evaluate(make_recs(0.0, 0.12), ZERO_AA)                  # placebo exactly at the usd limit
    assert ev["usd"]["E2"]["verdict"] == "NOT INFORMATIVE"
    assert ev["total"]["E2"]["verdict"] == "SUPPORTED"               # 0.12 > the 0.10 total limit


def test_evaluate_noise_widens_limits():
    aa = {q: [0.30] * 5 for q in m.QUANTITIES}
    ev = m.evaluate(make_recs(0.25, 0.50), aa)
    assert ev["usd"]["limit_median"] == 0.30 and ev["usd"]["E2"]["verdict"] == "SUPPORTED"
    ev = m.evaluate(make_recs(0.25, 0.30), aa)                       # placebo not above the noise
    assert ev["usd"]["E2"]["verdict"] == "NOT INFORMATIVE"


def test_evaluate_reports_floor_share_and_signed_median():
    recs = make_recs(0.0, 0.5)
    for r, f in zip(recs, [90.0] * 4 + [100.0] * 2 + [110.0] * 4):
        r["E1"] = {q: f for q in m.QUANTITIES}
    ev = m.evaluate(recs, ZERO_AA)
    assert ev["total"]["E1"]["share_at_or_below_truth"] == pytest.approx(0.6)
    assert ev["total"]["E1"]["signed_median"] == pytest.approx(0.0)


def fake_ev(e2_verdicts, e2_med=0.05, e3_med=0.2, p90=0.2):
    ev = {}
    for q in m.QUANTITIES:
        ev[q] = {"limit_p90": p90, "E2": {"verdict": e2_verdicts.get(q, "SUPPORTED"), "median": e2_med},
                 "E3": {"median": e3_med}}
    return ev


def good_recs():
    return [{"obs": {"total": 100.0, "usd": 100.0}, "truth": {"total": 100.0, "usd": 100.0},
             "E2": {"total": 100.0, "usd": 100.0}} for _ in range(10)]


GOOD_SESSION = {"total": {"verdict": "SUPPORTED"}, "usd": {"verdict": "SUPPORTED"}}


def test_judge_supported_and_each_failure_mode():
    assert m.judge(fake_ev({}), good_recs(), GOOD_SESSION)["verdict"] == "SUPPORTED"
    assert m.judge(fake_ev({}), good_recs(), None)["verdict"] == "SUPPORTED"
    # total fails but cr supported and the structure beats the plain ratio -> candidate
    assert m.judge(fake_ev({"total": "NOT SUPPORTED"}), good_recs(), GOOD_SESSION)["verdict"] == "CANDIDATE"
    # cr fails -> not supported
    assert m.judge(fake_ev({"cr": "NOT SUPPORTED"}), good_recs(), GOOD_SESSION)["verdict"] == "NOT SUPPORTED"
    # structure no better than a plain ratio -> not supported
    assert m.judge(fake_ev({}, e2_med=0.2, e3_med=0.1), good_recs(), GOOD_SESSION)["verdict"] == "NOT SUPPORTED"
    # equal medians still satisfy G2
    assert m.judge(fake_ev({}, e2_med=0.1, e3_med=0.1), good_recs(), GOOD_SESSION)["verdict"] == "SUPPORTED"
    # session level fails -> candidate
    bad_session = {"total": {"verdict": "NOT SUPPORTED"}, "usd": {"verdict": "SUPPORTED"}}
    out = m.judge(fake_ev({}), good_recs(), bad_session)
    assert out["verdict"] == "CANDIDATE" and out["G3"] is False


def test_judge_false_saving_and_coverage_block_support():
    recs = good_recs()
    for r in recs[:3]:
        r["E2"] = {"total": 200.0, "usd": 200.0}                      # prints 50% saving, true 0
    out = m.judge(fake_ev({}), recs, None)
    assert out["verdict"] == "CANDIDATE" and not out["G4"]["total"]["ok"]
    recs = good_recs()
    for r in recs[:3]:
        r["truth"] = {"total": 1000.0, "usd": 1000.0}                 # outside the interval
    out = m.judge(fake_ev({}), recs, None)
    assert not out["G5"]["usd"]["ok"] and out["verdict"] == "CANDIDATE"


def test_judge_not_informative_when_placebos_fail():
    ev = fake_ev({"total": "NOT INFORMATIVE", "usd": "NOT INFORMATIVE"})
    assert m.judge(ev, good_recs(), None)["verdict"] == "NOT INFORMATIVE"
    ev = fake_ev({"total": "NOT INFORMATIVE"})
    assert m.judge(ev, good_recs(), None)["verdict"] != "NOT INFORMATIVE"


def test_overall_table():
    assert m.overall("SUPPORTED", "SUPPORTED") == "SUPPORTED AND USABLE ON THESE SUITES"
    assert m.overall("SUPPORTED", "NOT SUPPORTED") == "CANDIDATE"
    assert m.overall("NOT SUPPORTED", "CANDIDATE") == "CANDIDATE"
    assert m.overall("CANDIDATE", "CANDIDATE") == "CANDIDATE"
    assert m.overall("NOT SUPPORTED", "NOT SUPPORTED") == "NOT SUPPORTED"
    assert m.overall("NOT SCORED: M0 failed", "NOT INFORMATIVE") == "NOT SUPPORTED"
    assert m.overall("NOT SCORED: M0 failed", "SUPPORTED") == "CANDIDATE"


# --- D3 loading --------------------------------------------------------------------------
def test_load_d3_steps_and_checks(tmp_path):
    data, m0 = m.load_d3(write_jsonl(tmp_path / "r.jsonl", d3_rows()))
    assert m0["all_ok"] and m0["n_fresh"] == 30 and m0["n_long"] == 30
    assert len(data["fresh"]) == 30 and len(data["steps"]) == 30
    s = [x for x in data["steps"] if x["rep"] == 1]
    assert [x["task"] for x in s] == list(ORDER)
    assert s[0]["cstart"] == L and s[0]["growth"] == 4 * 2000 and s[0]["calls"] == 4
    assert s[1]["cstart"] == L + 4 * 2000 and s[1]["calls"] == 5          # previous peak; calls diff
    assert s[1]["growth"] == 5 * 2500
    assert all(x["launch"] == L for x in s)
    assert m0["cost_identity_max_rel"] < 1e-9


def test_load_d3_ignores_other_conditions(tmp_path):
    rows = d3_rows()
    rows.append({"condition": "model_haiku", "task": "t1_x", "rep": 1, "ts": "z", "status": "ok"})
    _, m0 = m.load_d3(write_jsonl(tmp_path / "r.jsonl", rows))
    assert m0["all_ok"]


@pytest.mark.parametrize("name,tamper", [
    ("drop a row", lambda rows: rows.remove(next(r for r in rows if r["condition"] == "baseline"))),
    ("status", lambda rows: next(r for r in rows if r["condition"] == "long_session").update(status="rate_limited")),
    ("peak decreases", lambda rows: [r for r in rows if r["condition"] == "long_session"][3].update(peak_context=100)),
    ("calls stall", lambda rows: [r for r in rows if r["condition"] == "long_session"][2].update(api_calls=4)),
    ("cost off by 2%", lambda rows: [r for r in rows if r["condition"] == "long_session"][0].update(
        cost_usd=[r for r in rows if r["condition"] == "long_session"][0]["cost_usd"] * 1.02)),
    ("first context moves", lambda rows: [r for r in rows if r["condition"] == "long_session"][4].update(first_context=L + 1)),
    ("order changes", lambda rows: [r for r in rows if r["condition"] == "long_session"][5].update(ts="2026-12-10T00:0000")),
])
def test_load_d3_m0_fails(tmp_path, name, tamper):
    _, m0 = m.load_d3(write_jsonl(tmp_path / "r.jsonl", d3_rows(tamper=tamper)))
    assert not m0["all_ok"], name


def test_load_d3_cost_tolerance_is_one_percent(tmp_path):
    def tweak(rows):
        r = [x for x in rows if x["condition"] == "long_session"][0]
        r["cost_usd"] *= 1.005
    _, m0 = m.load_d3(write_jsonl(tmp_path / "r.jsonl", d3_rows(tamper=tweak)))
    assert m0["all_ok"]


# --- D3 estimators --------------------------------------------------------------------------
def test_d3_replay_reproduces_fresh_reads_when_calls_match(tmp_path):
    data, _ = m.load_d3(write_jsonl(tmp_path / "r.jsonl", d3_rows()))
    recs = m.d3_predictions(data, "calls")
    assert len(recs) == 30
    for r in recs:
        assert r["E1"]["cr"] == pytest.approx(r["truth"]["cr"])
        assert r["E2"]["total"] == pytest.approx(r["truth"]["total"])
        assert r["E2"]["usd"] == pytest.approx(r["truth"]["usd"], rel=1e-3)   # input priced as unc
        assert r["E0"] == r["obs"]
    later = [r for r in recs if r["step"] > 0]
    assert all(abs(r["E3"]["cr"] / r["truth"]["cr"] - 1) > 0.05 for r in later)
    assert all(r["E0"]["cr"] > r["truth"]["cr"] for r in later)


def test_d3_ratio_corrects_a_constant_call_shortfall(tmp_path):
    # a fresh session makes 1 more call than the grouped step in every task: the replay is low
    # and the ratio, learned on the other tasks, puts most of it back
    k_grouped = {t: TASKS[t][0] - 1 for t in TASKS}
    data, _ = m.load_d3(write_jsonl(tmp_path / "r.jsonl", d3_rows(grouped_calls=k_grouped)))
    recs = m.d3_predictions(data, "calls")
    assert all(r["E1"]["cr"] < r["truth"]["cr"] for r in recs)
    e1 = np.median([abs(r["E1"]["cr"] / r["truth"]["cr"] - 1) for r in recs])
    e2 = np.median([abs(r["E2"]["cr"] / r["truth"]["cr"] - 1) for r in recs])
    assert e2 < e1


def test_d3_whole_task_holdout(tmp_path):
    base = d3_rows()
    data, _ = m.load_d3(write_jsonl(tmp_path / "a.jsonl", base))
    ref = {(r["rep"], r["step"]): r["E2"] for r in m.d3_predictions(data)}
    # change the fresh runs of task t3: predictions for t3 do not move, other tasks' do
    def bump(task):
        rows = copy.deepcopy(base)
        for r in rows:
            if r["condition"] == "baseline" and r["task"] == f"{task}_x":
                r["main_cache_read"] *= 3
                r["cost_usd"] *= 3
        return rows
    d_t3, _ = m.load_d3(write_jsonl(tmp_path / "b.jsonl", bump("t3")))
    new = {(r["rep"], r["step"]): r["E2"] for r in m.d3_predictions(d_t3)}
    t3_idx = ORDER.index("t3")
    for (rep, step), est in new.items():
        if step == t3_idx:
            assert est == ref[(rep, step)]
        else:
            assert est["cr"] != ref[(rep, step)]["cr"]


def test_d3_ctx_mode_is_available_and_close(tmp_path):
    data, _ = m.load_d3(write_jsonl(tmp_path / "r.jsonl", d3_rows()))
    recs = m.d3_predictions(data, "ctx")
    assert len(recs) == 30 and all(r["E1"]["cr"] > 0 for r in recs)
    assert recs[0]["E1"]["cr"] == recs[0]["obs"]["cr"]          # first step: nothing inherited


def test_d3_session_sums_hand(tmp_path):
    data, _ = m.load_d3(write_jsonl(tmp_path / "r.jsonl", d3_rows()))
    recs = m.d3_predictions(data)
    s = m.d3_session(recs, data)
    truth = sum(np.mean([f["total"] for f in data["fresh"] if f["task"] == t]) for t in TASKS)
    obs = sum(r["obs"]["total"] for r in recs if r["rep"] == 1)
    assert s["total"]["E0"]["median"] == pytest.approx(abs(obs / truth - 1), abs=1e-5)
    assert s["total"]["E2"]["median"] < 1e-6 and s["total"]["verdict"] == "SUPPORTED"
    assert s["total"]["n"] == 5 and s["usd"]["verdict"] == "SUPPORTED"


def test_d3_session_uses_max_not_p90(tmp_path):
    k_grouped = {t: TASKS[t][0] for t in TASKS}
    rows = d3_rows(grouped_calls=k_grouped)
    # one sequence is much worse in its last step
    last = [r for r in rows if r["condition"] == "long_session" and r["rep"] == 5][-1]
    last["main_cache_read"] *= 4
    last["cost_usd"] += 1.0
    data, _ = m.load_d3(write_jsonl(tmp_path / "r.jsonl", rows)) if False else (None, None)
    path = tmp_path / "r.jsonl"
    write_jsonl(path, rows)
    data, m0 = m.load_d3(path)
    recs = m.d3_predictions(data)
    s = m.d3_session(recs, data)
    assert s["total"]["E2"]["p90"] == pytest.approx(max(abs(x) for x in s["total"]["E2_signed"]), abs=1e-5)


# --- D4 --------------------------------------------------------------------------------------
def test_load_d4_filters_and_checks(tmp_path):
    data, m0 = m.load_d4(write_csv(tmp_path / "r.csv", d4_rows()))
    assert m0["all_ok"] and len(data["clear"]) == 27 and len(data["cont"]) == 27
    c = data["clear"][0]
    assert c["cstart"] == 12000 and c["growth"] == Q_SPEC[c["q"]][1]
    assert m0["cost_identity_max_rel"] < 1e-6


@pytest.mark.parametrize("name,tamper", [
    ("total", lambda rows: next(r for r in rows if r["test"] == "session" and "continue" in r["run"]).update(tokens_total=5)),
    ("missing cell", lambda rows: rows.remove(next(r for r in rows if "N15-clear-2q7" in r["run"]))),
    ("cost", lambda rows: next(r for r in rows if "N30-continue-1q4" in r["run"]).update(
        cost_usd_list=float(next(r for r in rows if "N30-continue-1q4" in r["run"])["cost_usd_list"]) * 1.2)),
    ("context below growth", lambda rows: next(r for r in rows if "N05-clear-1q9" in r["run"]).update(context_last_call=5)),
])
def test_load_d4_m0_fails(tmp_path, name, tamper):
    _, m0 = m.load_d4(write_csv(tmp_path / "r.csv", d4_rows(tamper=tamper)))
    assert not m0["all_ok"], name


def test_load_d4_cost_tolerance_is_five_percent(tmp_path):
    def tweak(rows):
        r = next(x for x in rows if "N30-continue-1q4" in x["run"])
        r["cost_usd_list"] = float(r["cost_usd_list"]) * 1.03
    _, m0 = m.load_d4(write_csv(tmp_path / "r.csv", d4_rows(tamper=tweak)))
    assert m0["all_ok"]


def test_d4_replay_exact_when_fresh_start_matches(tmp_path):
    data, _ = m.load_d4(write_csv(tmp_path / "r.csv", d4_rows()))
    recs = m.d4_predictions(data)
    assert len(recs) == 27
    for r in recs:
        assert r["E1"]["cr"] == pytest.approx(r["truth"]["cr"], rel=1e-4)
        assert r["E2"]["usd"] == pytest.approx(r["truth"]["usd"], rel=1e-3)
        assert r["E0"]["cr"] > 1.5 * r["truth"]["cr"]


def test_d4_launch_constant_is_learned_from_other_questions_and_chains(tmp_path):
    rows = d4_rows()
    data, _ = m.load_d4(write_csv(tmp_path / "a.csv", rows))
    ref = {(r["chain"], r["group"], r["n"]): r["E1"]["cr"] for r in m.d4_predictions(data)}

    def odd_launch(pick):
        alt = copy.deepcopy(rows)
        for r in alt:
            if r["test"] == "session" and "-clear-" in r["run"] and pick(r):
                r["context_last_call"] = int(r["context_last_call"]) + 30000
        d, _ = m.load_d4(write_csv(tmp_path / "b.csv", alt))
        return {(r["chain"], r["group"], r["n"]): r["E1"]["cr"] for r in m.d4_predictions(d)}

    # every clear run of question q4 is odd: q4's own launch never sees them; q7 and q9 do
    new = odd_launch(lambda r: r["question"] == "q4")
    for (chain, q, n), v in ref.items():
        if q == "q4":
            assert new[(chain, q, n)] == pytest.approx(v)
        else:
            assert new[(chain, q, n)] != pytest.approx(v)
    # every clear run of chain 1 is odd: chain 1's own launch never sees them; chains 2 and 3 do
    new = odd_launch(lambda r: r["run"].split("-")[2][0] == "1")
    for (chain, q, n), v in ref.items():
        if chain == 1:
            assert new[(chain, q, n)] == pytest.approx(v)
        else:
            assert new[(chain, q, n)] != pytest.approx(v)


def test_d4_whole_chain_holdout_of_the_ratio(tmp_path):
    rows = d4_rows()
    data, _ = m.load_d4(write_csv(tmp_path / "a.csv", rows))
    ref = {(r["chain"], r["group"], r["n"]): r["E2"] for r in m.d4_predictions(data)}
    for variant, chain_hit in (("same chain, other question", 2), ("other chain", 3)):
        alt = copy.deepcopy(rows)
        for r in alt:
            if r["test"] == "session" and "-continue-" in r["run"] and r["run"].split("-")[2][0] == str(chain_hit) \
                    and r["question"] == "q7":
                r["cache_read"] = int(r["cache_read"]) * 2
                r["tokens_total"] = int(r["tokens_total"]) + int(r["cache_read"]) // 2
                r["cost_usd_list"] = float(r["cost_usd_list"]) * 2
        d2, _ = m.load_d4(write_csv(tmp_path / "b.csv", alt))
        new = {(r["chain"], r["group"], r["n"]): r["E2"] for r in m.d4_predictions(d2)}
        for key, est in ref.items():
            chain, q, _n = key
            if chain == chain_hit and q != "q7":
                assert new[key] == est, (variant, key)       # same chain: never used to calibrate
            elif chain != chain_hit and q != "q7":
                assert new[key]["cr"] != pytest.approx(est["cr"]), (variant, key)


def test_d4_truth_is_all_nine_clear_runs(tmp_path):
    rows = d4_rows()
    for r in rows:
        if r["test"] == "session" and "N30-clear-3q9" in r["run"]:
            r["cache_read"] = int(r["cache_read"]) + 90000
    data, _ = m.load_d4(write_csv(tmp_path / "r.csv", rows))
    recs = m.d4_predictions(data)
    r = next(x for x in recs if x["group"] == "q9" and x["chain"] == 3)
    clear9 = [c["cr"] for c in data["clear"] if c["q"] == "q9"]
    assert len(clear9) == 9 and r["truth"]["cr"] == pytest.approx(np.mean(clear9))


# --- end to end -----------------------------------------------------------------------------
def test_run_end_to_end_and_json_clean(tmp_path):
    p3 = write_jsonl(tmp_path / "a.jsonl", d3_rows())
    p4 = write_csv(tmp_path / "b.csv", d4_rows())
    res = m.run(p3, p4)
    assert res["verdict"] == "SUPPORTED AND USABLE ON THESE SUITES"
    assert res["d3"]["verdict"] == "SUPPORTED" and res["d4"]["verdict"] == "SUPPORTED"
    assert res["d3"]["n_predictions"] == 30 and res["d4"]["n_predictions"] == 27
    text = json.dumps(res, default=float)
    assert str(tmp_path) not in text and "tmp" not in text
    assert res["d3"]["ctx_variant_not_gated"]["cr"]["E2"]["median"] >= 0


def test_run_not_scored_when_m0_fails(tmp_path):
    p3 = write_jsonl(tmp_path / "a.jsonl", d3_rows(tamper=lambda rows: rows.pop(0)))
    p4 = write_csv(tmp_path / "b.csv", d4_rows())
    res = m.run(p3, p4)
    assert res["d3"]["verdict"].startswith("NOT SCORED") and res["verdict"] == "CANDIDATE"
    p4b = write_csv(tmp_path / "c.csv", d4_rows(tamper=lambda rows: rows.pop(2)))
    assert m.run(p3, p4b)["verdict"] == "NOT SUPPORTED"


def test_hostile_world_is_not_supported(tmp_path):
    # the grouped steps make half the calls a fresh session needs: the replay cannot know
    k_grouped = {t: max(1, TASKS[t][0] // 2) for t in TASKS}
    noise = {(t, r): (r * 37) for t in TASKS for r in range(1, 6)}
    p3 = write_jsonl(tmp_path / "a.jsonl", d3_rows(grouped_calls=k_grouped, out_noise=noise))
    res = m.run_d3(p3)
    assert res["evaluation"]["cr"]["E1"]["share_at_or_below_truth"] > 0.5
    assert res["verdict"] in ("NOT SUPPORTED", "CANDIDATE")


def test_main_writes_json(tmp_path, capsys):
    p3 = write_jsonl(tmp_path / "a.jsonl", d3_rows())
    p4 = write_csv(tmp_path / "b.csv", d4_rows())
    out = tmp_path / "o.json"
    import sys
    argv = sys.argv
    sys.argv = ["x", "--mpeker", str(p3), "--kenseii", str(p4), "--out", str(out)]
    try:
        m.main()
    finally:
        sys.argv = argv
    assert json.loads(out.read_text())["addendum"] == "M"
    assert "SUPPORTED" in capsys.readouterr().out


# --- additions after the first mutation run: pins, boundaries and independent references ---------
def test_limits_are_the_round_11_limits():
    from bench.optimizer_lab import baseline_estimate_r11 as r11
    assert m.LIMITS == r11.L3_LIMITS
    assert m.LIMITS == {"unc": (0.10, 0.20), "out": (0.15, 0.30), "cr": (0.10, 0.20),
                        "total": (0.10, 0.20), "usd": (0.12, 0.25)}
    assert (m.SAVE_LIMIT, m.FALSE_MAX, m.MIN_DENOM, m.COVER_MIN, m.NEAR_ZERO) == (0.15, 0.10, 5, 0.80, 0.05)
    assert (m.M0_COST_D3, m.M0_COST_D4) == (0.01, 0.05)
    assert m.GATED == ("cr", "total", "usd")
    assert m.PRICES_D3 == {"in": 2.0, "out": 10.0, "cr": 0.2, "cw": 4.0}
    assert m.PRICES_D4 == {"in": 2.0, "out": 10.0, "cr": 0.1, "cw": 4.0}


def test_near_zero_band_is_five_percent():
    inside = rec(100.0, 104.0, 100.0)
    outside = rec(100.0, 107.0, 100.0)
    assert m.near_zero([inside, outside])["n"] == 1


def test_exact_boundaries_with_binary_fractions(monkeypatch):
    monkeypatch.setattr(m, "SAVE_LIMIT", 0.5)
    monkeypatch.setattr(m, "NEAR_ZERO", 0.5)
    # a true saving of exactly the limit is not "below" it
    assert m.false_saving([rec(50.0, 100.0, 100.0)] * 5, "total")["n_below_15"] == 0
    assert m.false_saving([rec(60.0, 100.0, 100.0)] * 5, "total")["n_below_15"] == 5
    # a printed saving of exactly the limit counts
    assert m.false_saving([rec(100.0, 100.0, 200.0)] * 5, "total")["n_false"] == 5
    assert m.false_saving([rec(100.0, 100.0, 199.0)] * 5, "total")["n_false"] == 0
    # near-zero band is inclusive and so is the printed saving
    assert m.near_zero([rec(50.0, 100.0, 100.0)]) == {"n": 1, "n_printing_15": 1}
    assert m.near_zero([rec(40.0, 100.0, 100.0)])["n"] == 0
    assert m.near_zero([rec(50.0, 100.0, 99.0)])["n_printing_15"] == 0


def test_false_saving_is_judged_from_five_records_up():
    out = m.false_saving([rec(100.0, 100.0, 200.0)] * 5, "total")
    assert out["testable"] and not out["ok"] and out["share"] == 1.0


def test_coverage_bounds_are_inclusive_for_exact_fractions():
    recs = [rec(1.0, 50.0, 100.0), rec(1.0, 150.0, 100.0)]
    assert m.coverage(recs, "total", 0.5)["share"] == 1.0
    assert m.coverage([rec(1.0, 49.0, 100.0), rec(1.0, 151.0, 100.0)], "total", 0.5)["share"] == 0.0


def test_saving_of_sign_and_value():
    recs = [{"obs": {"usd": 80.0}, "truth": {"usd": 100.0}}]
    assert m.saving_of(recs, "usd") == pytest.approx(0.2)
    recs = [{"obs": {"usd": 130.0}, "truth": {"usd": 100.0}}]
    assert m.saving_of(recs, "usd") == pytest.approx(-0.3)


def test_judge_needs_every_quantity_not_one():
    # G2 holds for cr and usd but not total
    ev = fake_ev({})
    ev["total"]["E2"]["median"], ev["total"]["E3"]["median"] = 0.3, 0.1
    out = m.judge(ev, good_recs(), None)
    assert out["verdict"] == "NOT SUPPORTED" and not out["G2"]
    # G1: only cr supported
    ev = fake_ev({"total": "NOT SUPPORTED", "usd": "NOT SUPPORTED"})
    assert not m.judge(ev, good_recs(), None)["G1"]
    # G4: false saving only in usd
    recs = good_recs()
    for r in recs[:4]:
        r["E2"] = {"total": 100.0, "usd": 300.0}
    out = m.judge(fake_ev({}), recs, None)
    assert out["G4"]["total"]["ok"] and not out["G4"]["usd"]["ok"] and out["verdict"] == "CANDIDATE"
    # G5: interval misses only for total
    recs = good_recs()
    for r in recs[:4]:
        r["truth"] = {"total": 1000.0, "usd": 100.0}
    out = m.judge(fake_ev({}), recs, None)
    assert not out["G5"]["total"]["ok"] and out["G5"]["usd"]["ok"] and out["verdict"] == "CANDIDATE"
    # G3: total supported, usd not
    bad = {"total": {"verdict": "SUPPORTED"}, "usd": {"verdict": "NOT SUPPORTED"}}
    out = m.judge(fake_ev({}), good_recs(), bad)
    assert out["G3"] is False and out["verdict"] == "CANDIDATE"
    # G3 with a supported total but a failing usd must not hide behind the total
    assert m.judge(fake_ev({}), good_recs(), GOOD_SESSION)["G3"] is True


def test_judge_uses_the_p90_limit_for_the_interval_width():
    ev = fake_ev({}, p90=0.3)
    ev["total"]["limit_median"] = 0.01
    out = m.judge(ev, good_recs(), None)
    assert out["G5"]["total"]["half_width"] == 0.3 and out["G5"]["total"]["width"] == 0.6


@pytest.mark.parametrize("name,tamper", [
    ("calls equal the previous step", lambda rows: [r for r in rows if r["condition"] == "long_session"][2].update(api_calls=9)),
    ("last cost 3% too high", lambda rows: [r for r in rows if r["condition"] == "long_session" and r["rep"] == 5][-1].update(
        cost_usd=[r for r in rows if r["condition"] == "long_session" and r["rep"] == 5][-1]["cost_usd"] * 1.03)),
    ("two tasks swapped in a sequence", lambda rows: (
        [r for r in rows if r["condition"] == "long_session" and r["rep"] == 1][2].update(task="t4_x"),
        [r for r in rows if r["condition"] == "long_session" and r["rep"] == 1][3].update(task="t3_x"))),
    ("a fresh run duplicated", lambda rows: next(r for r in rows if r["condition"] == "baseline" and r["rep"] == 2).update(rep=1)),
])
def test_load_d3_m0_fails_more(tmp_path, name, tamper):
    _, m0 = m.load_d3(write_jsonl(tmp_path / "r.jsonl", d3_rows(tamper=tamper)))
    assert not m0["all_ok"], name


@pytest.mark.parametrize("name,tamper", [
    ("cost 7% off", lambda rows: next(r for r in rows if "N30-continue-1q4" in r["run"]).update(
        cost_usd_list=float(next(r for r in rows if "N30-continue-1q4" in r["run"])["cost_usd_list"]) * 1.07)),
    ("a duplicate cell replaces another", lambda rows: next(r for r in rows if "N15-clear-2q7" in r["run"]).update(
        run="N15-clear-2q4-r999", question="q4")),
])
def test_load_d4_m0_fails_more(tmp_path, name, tamper):
    _, m0 = m.load_d4(write_csv(tmp_path / "r.csv", d4_rows(tamper=tamper)))
    assert not m0["all_ok"], name


def test_load_d4_ignores_a_fourth_chain_and_other_session_rows(tmp_path):
    rows = d4_rows()
    extra = copy.deepcopy(next(r for r in rows if "N05-clear-1q4" in r["run"]))
    extra["run"] = "N05-clear-4q4-r98"
    rows.append(extra)
    _, m0 = m.load_d4(write_csv(tmp_path / "r.csv", rows))
    assert m0["all_ok"] and m0["n_clear"] == 27


# independent loop references ------------------------------------------------------------------
def ref_mean(xs):
    return sum(xs) / len(xs)


def ref_assemble(prices, unc, out, cr):
    return {"unc": unc, "out": out, "cr": cr, "total": unc + out + cr,
            "usd": (prices["cw"] * unc + prices["out"] * out + prices["cr"] * cr) / 1e6}


def test_d3_estimators_match_an_independent_loop(tmp_path):
    k_grouped = {"t1": 4, "t2": 3, "t3": 5, "t4": 6, "t5": 2, "t6": 4}
    out_noise = {(t, r): 90 * ((r * 3 + len(t)) % 5) for t in TASKS for r in range(1, 6)}
    cr_noise = {(t, r): 3000 * ((r * 2 + int(t[1])) % 4) for t in TASKS for r in range(1, 6)}
    data, _ = m.load_d3(write_jsonl(tmp_path / "r.jsonl",
                                    d3_rows(grouped_calls=k_grouped, out_noise=out_noise, cr_noise=cr_noise)))
    recs = m.d3_predictions(data, "calls")
    fresh, steps = data["fresh"], data["steps"]
    tasks = sorted({s["task"] for s in steps})
    truth = {t: {c: ref_mean([f[c] for f in fresh if f["task"] == t]) for c in m.QUANTITIES} for t in tasks}

    def e1(s):
        e = max(0.0, s["cstart"] - s["launch"])
        return {"unc": s["unc"], "out": s["out"], "cr": max(0.0, s["cr"] - s["calls"] * e)}
    mean_e1 = {t: {c: ref_mean([e1(s)[c] for s in steps if s["task"] == t]) for c in m.COMPONENTS} for t in tasks}
    mean_ob = {t: {c: ref_mean([s[c] for s in steps if s["task"] == t]) for c in m.COMPONENTS} for t in tasks}
    for rec_, s in zip(recs, steps):
        others = [u for u in tasks if u != s["task"]]
        k2 = {c: sum(truth[u][c] for u in others) / sum(mean_e1[u][c] for u in others) for c in m.COMPONENTS}
        k3 = {c: sum(truth[u][c] for u in others) / sum(mean_ob[u][c] for u in others) for c in m.COMPONENTS}
        want = {"E1": ref_assemble(m.PRICES_D3, **e1(s)),
                "E2": ref_assemble(m.PRICES_D3, **{c: k2[c] * e1(s)[c] for c in m.COMPONENTS}),
                "E3": ref_assemble(m.PRICES_D3, **{c: k3[c] * s[c] for c in m.COMPONENTS})}
        for est, w in want.items():
            for q in m.QUANTITIES:
                assert rec_[est][q] == pytest.approx(w[q], rel=1e-9), (est, q)
        assert rec_["truth"] == pytest.approx(truth[s["task"]])
        assert rec_["E0"] == {q: s[q] for q in m.QUANTITIES}


def test_d3_noise_floor_and_session_match_an_independent_loop(tmp_path):
    out_noise = {(t, r): 120 * ((r * 3 + len(t)) % 5) for t in TASKS for r in range(1, 6)}
    cr_noise = {(t, r): 4000 * ((r * 2 + int(t[1])) % 4) for t in TASKS for r in range(1, 6)}
    data, _ = m.load_d3(write_jsonl(tmp_path / "r.jsonl", d3_rows(out_noise=out_noise, cr_noise=cr_noise)))
    res = m.run_d3(tmp_path / "r.jsonl")
    fresh = data["fresh"]
    tasks = sorted({f["task"] for f in fresh})
    for q in m.QUANTITIES:
        errs = []
        for t in tasks:
            vals = [f[q] for f in fresh if f["task"] == t]
            for i, v in enumerate(vals):
                errs.append(abs(v / ref_mean(vals[:i] + vals[i + 1:]) - 1))
        errs.sort()
        med = (errs[14] + errs[15]) / 2
        p90 = errs[26] + 0.1 * (errs[27] - errs[26])            # linear, 30 values: index 26.1
        assert res["evaluation"][q]["aa_median"] == pytest.approx(med, abs=1e-5)
        assert res["evaluation"][q]["aa_p90"] == pytest.approx(p90, abs=1e-5)
        assert res["evaluation"][q]["limit_median"] == pytest.approx(max(m.LIMITS[q][0], med), abs=1e-5)
        assert res["evaluation"][q]["limit_p90"] == pytest.approx(max(m.LIMITS[q][1], p90), abs=1e-5)
    for q in ("total", "usd"):
        sets = [sum(next(f[q] for f in fresh if f["task"] == t and f["rep"] == r) for t in tasks) for r in range(1, 6)]
        aa = sorted(abs(s / ref_mean(sets[:i] + sets[i + 1:]) - 1) for i, s in enumerate(sets))
        assert res["session"][q]["aa_median"] == pytest.approx(aa[2], abs=1e-5)
        assert res["session"][q]["aa_max"] == pytest.approx(aa[-1], abs=1e-5)
        assert res["session"][q]["limit_max"] == pytest.approx(max(m.LIMITS[q][1], aa[-1]), abs=1e-5)
        truth = sum(ref_mean([f[q] for f in fresh if f["task"] == t]) for t in tasks)
        recs = m.d3_predictions(data, "calls")
        e0 = sorted(abs(sum(r["E0"][q] for r in recs if r["rep"] == s) / truth - 1) for s in range(1, 6))
        assert res["session"][q]["E0"]["median"] == pytest.approx(e0[2], abs=1e-5)
        assert res["session"][q]["E0"]["p90"] == pytest.approx(e0[-1], abs=1e-5)


def test_d4_estimators_match_an_independent_loop(tmp_path):
    data, _ = m.load_d4(write_csv(tmp_path / "r.csv", d4_rows(clear_launch=14000, jitter=True)))
    recs = m.d4_predictions(data)
    clear, cont = data["clear"], data["cont"]
    qs = sorted({r["q"] for r in clear})
    assert len(recs) == 27
    for rec_ in recs:
        chain, q, n = rec_["chain"], rec_["group"], rec_["n"]
        r = next(x for x in cont if x["chain"] == chain and x["q"] == q and x["n"] == n)
        allowed_clear = [x for x in clear if x["chain"] != chain]
        allowed_cont = [x for x in cont if x["chain"] != chain]
        starts = sorted(x["cstart"] for x in allowed_clear if x["q"] != q)
        launch = (starts[len(starts) // 2 - 1] + starts[len(starts) // 2]) / 2
        others = [u for u in qs if u != q]

        def e1(x):
            e = max(0.0, x["cstart"] - launch)
            mid = x["cstart"] + x["growth"] / 2
            return {"unc": x["unc"], "out": x["out"], "cr": x["cr"] * (mid - e) / mid}
        truth_o = {u: {c: ref_mean([x[c] for x in allowed_clear if x["q"] == u]) for c in m.COMPONENTS} for u in others}
        e1_o = {u: {c: ref_mean([e1(x)[c] for x in allowed_cont if x["q"] == u]) for c in m.COMPONENTS} for u in others}
        ob_o = {u: {c: ref_mean([x[c] for x in allowed_cont if x["q"] == u]) for c in m.COMPONENTS} for u in others}
        k2 = {c: sum(truth_o[u][c] for u in others) / sum(e1_o[u][c] for u in others) for c in m.COMPONENTS}
        k3 = {c: sum(truth_o[u][c] for u in others) / sum(ob_o[u][c] for u in others) for c in m.COMPONENTS}
        want = {"E1": ref_assemble(m.PRICES_D4, **e1(r)),
                "E2": ref_assemble(m.PRICES_D4, **{c: k2[c] * e1(r)[c] for c in m.COMPONENTS}),
                "E3": ref_assemble(m.PRICES_D4, **{c: k3[c] * r[c] for c in m.COMPONENTS})}
        for est, w in want.items():
            for qty in m.QUANTITIES:
                assert rec_[est][qty] == pytest.approx(w[qty], rel=1e-9), (est, qty)
        for qty in m.QUANTITIES:
            assert rec_["truth"][qty] == pytest.approx(ref_mean([x[qty] for x in clear if x["q"] == q]))


def test_launch_is_a_median_not_a_mean(tmp_path):
    rows = d4_rows()
    data, _ = m.load_d4(write_csv(tmp_path / "a.csv", rows))
    ref = {(r["chain"], r["group"], r["n"]): r["E1"]["cr"] for r in m.d4_predictions(data)}
    odd = copy.deepcopy(rows)
    next(r for r in odd if "N05-clear-1q4" in r["run"])["context_last_call"] = 900000
    d2, _ = m.load_d4(write_csv(tmp_path / "b.csv", odd))
    new = {(r["chain"], r["group"], r["n"]): r["E1"]["cr"] for r in m.d4_predictions(d2)}
    for key in ref:
        if key[0] != 1 and key[1] != "q4":
            assert new[key] == pytest.approx(ref[key]), key        # one wild launch does not move a median


def test_judge_g4_needs_both_quantities():
    recs = good_recs()
    for r in recs[:4]:
        r["E2"] = {"total": 125.0, "usd": 100.0}      # prints a 20% saving, but the interval still covers
    out = m.judge(fake_ev({}, p90=0.3), recs, None)
    assert out["G5"]["total"]["ok"] and out["G5"]["usd"]["ok"]
    assert not out["G4"]["total"]["ok"] and out["G4"]["usd"]["ok"] and out["verdict"] == "CANDIDATE"


def test_session_limit_uses_the_largest_noise_error(tmp_path):
    cr_noise = {(t, 3): 600_000 for t in TASKS}                    # replicate set 3 is far from the rest
    path = write_jsonl(tmp_path / "r.jsonl", d3_rows(cr_noise=cr_noise))
    res = m.run_d3(path)
    data, _ = m.load_d3(path)
    fresh = data["fresh"]
    tasks = sorted(TASKS)
    sets = [sum(next(f["total"] for f in fresh if f["task"] == t and f["rep"] == r) for t in tasks)
            for r in range(1, 6)]
    aa = [abs(s / ref_mean(sets[:i] + sets[i + 1:]) - 1) for i, s in enumerate(sets)]
    assert max(aa) > 0.3
    assert res["session"]["total"]["aa_max"] == pytest.approx(max(aa), abs=1e-5)
    assert res["session"]["total"]["limit_max"] == pytest.approx(max(aa), abs=1e-5)


def test_d4_noise_floor_groups_clear_runs_by_question(tmp_path):
    path = write_csv(tmp_path / "r.csv", d4_rows(clear_launch=14000, jitter=True))
    res = m.run_d4(path)
    data, _ = m.load_d4(path)
    for q in m.QUANTITIES:
        errs = []
        for question in D4Q:
            vals = [c[q] for c in data["clear"] if c["q"] == question]
            for i, v in enumerate(vals):
                errs.append(abs(v / ref_mean(vals[:i] + vals[i + 1:]) - 1))
        errs.sort()
        assert res["evaluation"][q]["aa_median"] == pytest.approx(errs[13], abs=1e-5)       # 27 values
        assert res["evaluation"][q]["aa_p90"] == pytest.approx(errs[23] + 0.4 * (errs[24] - errs[23]), abs=1e-5)


D4Q = tuple(Q_SPEC)


def test_report_prints_every_table(tmp_path, capsys, monkeypatch):
    from bench.optimizer_lab import baseline_estimate_r12_report as rep
    p3 = write_jsonl(tmp_path / "a.jsonl", d3_rows(out_noise={(t, r): 50 * r for t in TASKS for r in range(1, 6)}))
    p4 = write_csv(tmp_path / "b.csv", d4_rows(clear_launch=14000, jitter=True))
    out = tmp_path / "o.json"
    out.write_text(json.dumps(m.run(p3, p4), default=float))
    monkeypatch.setattr("sys.argv", ["x", str(out)])
    rep.main()
    text = capsys.readouterr().out
    for tag in ("R12-1", "R12-2", "R12-3", "R12-4", "R12-5", "Overall verdict"):
        assert tag in text
    assert "D3 m-peker" in text and "D4 kenseii" in text and "near-zero cases" in text
    assert str(tmp_path) not in text


def test_report_handles_a_dataset_that_was_not_scored(tmp_path, capsys, monkeypatch):
    from bench.optimizer_lab import baseline_estimate_r12_report as rep
    p3 = write_jsonl(tmp_path / "a.jsonl", d3_rows(tamper=lambda rows: rows.pop(0)))
    p4 = write_csv(tmp_path / "b.csv", d4_rows())
    out = tmp_path / "o.json"
    out.write_text(json.dumps(m.run(p3, p4), default=float))
    monkeypatch.setattr("sys.argv", ["x", str(out)])
    rep.main()
    text = capsys.readouterr().out
    assert "not scored" in text and "R12-5" in text
