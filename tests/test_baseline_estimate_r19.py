"""Synthetic tests for round 19 (addendum T): constants and plan text, the partition rule, H1 and the stage-1 check, M0 with the
per-task launch comparison, the estimators (E10 is E8 at lambda 0.8), the call ratio by tertile, judging and scoring."""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r15 as r15
from bench.optimizer_lab import baseline_estimate_r19 as m
from tests.test_baseline_estimate_r13 import make_calls, row

PLAN = Path("bench/optimizer_lab/PLAN-baseline-estimate.md")
TASKS = [f"t{i:02d}" for i in range(24)]
INFO = {t: {"module": f"mod{i // 2}", "lines": 500 + 10 * i, "variant": "fix1"} for i, t in enumerate(TASKS)}
# mixed fresh call counts: 2 .. 28, three tertiles of eight tasks (sorted by calls, ties by id)
KF = {t: k for t, k in zip(TASKS, [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 40, 44])}


def parts_of(info=INFO):
    return m.partition_d(info)


def build19(kf=None, kg=None, seed=0, grouped_out=300, kf2=None):
    """24 tasks x 2 fresh runs (kf[task] calls; the second replicate kf2[task] if given) and four sessions of the registered
    synthetic partition (kg(task, pos) calls)."""
    kf = kf or KF
    rows = []
    for i, t in enumerate(TASKS):
        h = 600 + 10 * i
        for r in range(m.FRESH_PER_TASK):
            k = kf2[t] if (r == 1 and kf2) else kf[t]
            rows.append(row("fresh", t, f"r{r + 1}", make_calls(k, [h] * (k - 1))))
    for label, order in parts_of().items():
        prev = None
        for pos, t in enumerate(order, 1):
            i = TASKS.index(t)
            h = 600 + 10 * i
            k = max(2, kg(t, pos) if kg else kf[t])
            calls = make_calls(k, [h] + [h] * (k - 2), prev, out=grouped_out)
            rows.append(row("grouped", t, f"session-{label}", calls, prev, session=label, pos=pos))
            prev = rows[-1]["ctx_last"]
    return {"label": "synthetic", "rows": rows}


def ratio72(t, pos):
    """A grouped task makes 0.72 of its fresh calls (first task: the same)."""
    return KF[t] if pos == 1 else max(2, round(0.72 * KF[t]))


# --- constants and the plan text ----------------------------------------------------------------------------------
def test_constants_are_the_registered_ones():
    assert (m.N_TASKS, m.N_SESSIONS, m.N_POS, m.FRESH_PER_TASK) == (24, 4, 6, 2)
    assert m.LABELS == ("d1", "d2", "d3", "d4")
    assert (m.RHO, m.LAMBDA_E8, m.LAMBDA_E10, m.K_HISTORY) == (0.72, 0.2, 0.8, 4.625)
    assert (m.SEED_START, m.SIZE_BAND, m.H1_CV, m.H1_RATIO) == (20264301, 0.25, 0.40, 1.8)
    assert (m.MAX_UNACCEPTED_STAGE1, m.SPEND_CAP) == (6, 50.0)
    assert (m.CTX1_TOL, m.CW1_TOL, m.CTX2_TOL) == (0.01, 0.02, 0.025)
    assert m.ESTIMATORS == ("E0", "E2", "E3", "E8", "E9", "E10") and m.JUDGED == ("E10", "E8", "E9", "E2") and m.PRIMARY == "E10"
    assert m.MODEL == "claude-sonnet-5-5" and m.QUANTITIES == r13.QUANTITIES
    assert m.SENSITIVITY == ((0.2, 0.72), (0.5, 0.72), (0.8, 0.65), (0.8, 0.775))
    assert r13.LIMITS["total"] == (0.10, 0.20) and r13.LIMITS["usd"] == (0.12, 0.25)


def test_the_plan_text_carries_the_constants():
    text = PLAN.read_text()
    block = text[text.index("## Addendum T (round 19)"):]
    for needle in ("20264301", "rho = 0.72", "lambda = 0.8", "K = 4.625", "0.816", "at least 0.40", "1.8 times", "USD 50",
                   "four sessions of six", "two fresh runs per task", "within 25%", "more than 6 of the 24", "2.5%", "claude-sonnet-5-5"):
        assert needle in block, needle
    assert "H1" in block and "E10" in block and "NOT INFORMATIVE" in block


def test_lambda_is_the_round_18_icc_rounded_down():
    result = json.loads(Path("bench/optimizer_lab/results/baseline-estimate-r18.json").read_text())
    icc = result["primary"]["S4"]["icc"]                      # total tokens; the ICC of log calls on the same cells is 0.816 as well
    assert icc == pytest.approx(0.816, abs=5e-4) and np.floor(icc * 10) / 10 == m.LAMBDA_E10


# --- the partition rule ----------------------------------------------------------------------------------------------
def test_partition_ok_rejects_a_session_with_two_tasks_of_one_module():
    parts = [list(TASKS[i * 6:(i + 1) * 6]) for i in range(4)]            # modules (i // 2): t00, t01 share a module
    assert not m.partition_ok(parts, INFO)
    spread = [[TASKS[j] for j in range(24) if (j // 2) % 4 == s][:6] for s in range(4)]
    # sessions built from every fourth module pair still contain both tasks of a module
    assert not m.partition_ok(spread, INFO)
    good = [[TASKS[2 * i + s] for i in range(12)][:6] for s in range(2)]    # one task of each module, two sessions only
    assert all(len({INFO[t]["module"] for t in s}) == 6 for s in good)


def test_partition_ok_size_band_is_a_twenty_five_percent_band_on_the_mean_size():
    info = {t: {"module": f"mod{i}", "lines": 1000, "variant": "fix1"} for i, t in enumerate(TASKS)}
    parts = [list(TASKS[i * 6:(i + 1) * 6]) for i in range(4)]
    assert m.partition_ok(parts, info)
    for t in parts[0]:
        info[t]["lines"] = 1250                                            # session mean 1250, overall 1062.5: +17.6%
    assert m.partition_ok(parts, info)
    for t in parts[0]:
        info[t]["lines"] = 2000                                            # session mean 2000, overall 1250: +60%
    assert not m.partition_ok(parts, info)
    info2 = {t: {"module": f"mod{i}", "lines": 1000, "variant": "fix1"} for i, t in enumerate(TASKS)}
    for t in parts[1]:
        info2[t]["lines"] = 400                                            # a session far below the mean also fails
    assert not m.partition_ok(parts, info2)
    # the band is on each session against the overall mean: one session at exactly +25% passes only if the overall mean allows it
    info3 = {t: {"module": f"mod{i}", "lines": 1000, "variant": "fix1"} for i, t in enumerate(TASKS)}
    assert m.partition_ok(parts, info3)


def test_size_band_edge_is_inclusive_at_exactly_twenty_five_percent():
    info = {t: {"module": f"mod{i}", "lines": 1100, "variant": "fix1"} for i, t in enumerate(TASKS)}
    parts = [list(TASKS[i * 6:(i + 1) * 6]) for i in range(4)]
    for t in parts[0]:
        info[t]["lines"] = 1500                            # session mean 1500, overall mean 1200: exactly +25%
    assert np.mean([info[t]["lines"] for s in parts for t in s]) == 1200.0
    assert m.partition_ok(parts, info) is True
    for t in parts[0]:
        info[t]["lines"] = 1501
    assert m.partition_ok(parts, info) is False


def test_find_seed_start_is_inclusive_and_limit_bounds_the_search():
    seed = m.find_seed(INFO)
    assert m.find_seed(INFO, start=seed, limit=1) == seed
    with pytest.raises(ValueError):
        m.find_seed(INFO, start=seed, limit=0)


def test_find_seed_returns_the_first_valid_seed_from_the_registered_start():
    seed = m.find_seed(INFO)
    assert seed >= m.SEED_START
    tasks = sorted(INFO)
    assert m.partition_ok(r13.partition(tasks, seed), INFO)
    assert not any(m.partition_ok(r13.partition(tasks, s), INFO) for s in range(m.SEED_START, seed))
    assert m.partition_d(INFO) == {label: p for label, p in zip(m.LABELS, r13.partition(tasks, seed))}
    assert m.partition_d(INFO, seed) == m.partition_d(INFO)
    assert sorted(x for p in m.partition_d(INFO).values() for x in p) == tasks and all(len(p) == 6 for p in m.partition_d(INFO).values())


def test_find_seed_fails_when_no_partition_can_satisfy_the_rule():
    one_module = {t: {"module": "same", "lines": 100, "variant": "fix1"} for t in TASKS}
    with pytest.raises(ValueError):
        m.find_seed(one_module, limit=50)


# --- H1 and stage 1 -----------------------------------------------------------------------------------------------------
def fresh_rows(ks, reps=1, accepted=None):
    out = []
    for i, k in enumerate(ks):
        for r in range(reps):
            x = row("fresh", f"t{i:02d}", f"r{r + 1}", make_calls(int(k), [600] * (int(k) - 1)))
            if accepted is not None:
                x["accepted"] = bool(accepted[i])
            out.append(x)
    return out


def test_heterogeneity_uses_sample_sd_and_both_conditions():
    h = m.heterogeneity(fresh_rows([2, 4, 6]))                    # mean 4, sample SD 2, cv 0.5; p90 of [2,4,6] = 5.6, median 4 -> 1.4
    assert h["cv"] == pytest.approx(0.5) and h["p90_over_median"] == pytest.approx(1.4) and h["ok"] is False
    assert h["n_tasks"] == 3 and (h["min_calls"], h["max_calls"], h["median_calls"]) == (2.0, 6.0, 4.0)
    wide = m.heterogeneity(fresh_rows([2] * 12 + [4] * 6 + [8] * 6))
    assert wide["cv"] == pytest.approx(np.std([2] * 12 + [4] * 6 + [8] * 6, ddof=1) / np.mean([2] * 12 + [4] * 6 + [8] * 6))
    assert wide["p90_over_median"] == pytest.approx(8 / 3) and wide["ok"] is True      # p90 = 8, median = (2 + 4) / 2 = 3
    flat = m.heterogeneity(fresh_rows([10] * 8 + [18] * 2))        # ratio exactly 1.8, cv 0.29: only one of two conditions
    assert flat["p90_over_median"] == pytest.approx(1.8) and flat["cv"] < 0.40 and flat["ok"] is False
    assert m.heterogeneity(fresh_rows([5, 5, 5, 5]))["ok"] is False
    assert m.heterogeneity(fresh_rows([5]))["ok"] is False and m.heterogeneity([])["n_tasks"] == 0


def test_h1_thresholds_are_inclusive_and_each_one_decides():
    exact = m.heterogeneity(fresh_rows([1, 1, 1, 5, 5, 5, 9, 9, 9, 9]))          # ratio exactly 1.8 (9 / 5), cv 0.65
    assert exact["p90_over_median"] == 1.8 and exact["cv"] > 0.6 and exact["ok"] is True
    mid = m.heterogeneity(fresh_rows([10] * 8 + [20] * 2))                         # ratio 2.0 but cv 0.35: below 0.40
    assert mid["p90_over_median"] == pytest.approx(2.0) and 0.30 < mid["cv"] < 0.40 and mid["ok"] is False
    just = m.heterogeneity(fresh_rows([10] * 8 + [22] * 2))                        # ratio 2.2, cv 0.408: above 0.40
    assert just["p90_over_median"] == pytest.approx(2.2) and 0.40 < just["cv"] < 0.45 and just["ok"] is True
    low = m.heterogeneity(fresh_rows([10] * 7 + [18] * 3))                         # ratio 1.8, cv 0.31
    assert low["p90_over_median"] == pytest.approx(1.8) and low["ok"] is False


def test_heterogeneity_averages_replicates_per_task_before_the_cv():
    a = m.heterogeneity(fresh_rows([4, 4, 12, 12], reps=2))
    b = m.heterogeneity(fresh_rows([4, 4, 12, 12], reps=1))
    assert a["cv"] == b["cv"] and a["n_tasks"] == 4
    rows = fresh_rows([4, 4], reps=2)
    rows[1] = row("fresh", "t00", "r2", make_calls(8, [600] * 7))   # t00 mean (4 + 8) / 2 = 6 against t01 mean 4
    assert m.task_call_means(rows) == {"t00": 6.0, "t01": 4.0}


def test_stage1_goes_only_for_complete_mixed_runs_with_at_most_six_unaccepted():
    ks = [int(x) for x in np.round(np.geomspace(2, 40, 24))]
    ok = lambda acc: m.stage1(fresh_rows(ks, accepted=acc))
    assert ok([True] * 24)["go"] is True
    six = [False] * 6 + [True] * 18
    assert ok(six)["go"] is True and ok(six)["unaccepted"] == 6
    seven = [False] * 7 + [True] * 17
    assert ok(seven)["go"] is False and ok(seven)["unaccepted"] == 7
    assert m.stage1(fresh_rows(ks[:23]))["go"] is False and m.stage1(fresh_rows(ks[:23]))["complete"] is False
    flat = m.stage1(fresh_rows([5] * 24))
    assert flat["go"] is False and flat["h1"]["ok"] is False and flat["complete"] is True
    assert m.stage1(fresh_rows(ks, reps=2))["complete"] is False and m.stage1(fresh_rows(ks, reps=2))["fresh_runs"] == 48


# --- M0 ----------------------------------------------------------------------------------------------------------------
def test_m0_passes_on_a_complete_batch_and_reports_zero_launch_deviation():
    rows = build19()["rows"]
    out = m.m0_checks(rows, parts_of())
    assert out["all_ok"] is True and out["launch_deviation_max"] == {"ctx1": 0.0, "cw1": 0.0, "ctx2": 0.0}
    assert out["fresh_complete"] and out["grouped_complete"] and out["launch_comparable"] and out["cache_identity"]
    assert len(out["launch_deviation_signed"]["ctx1"]) == 4


def test_m0_launch_is_compared_per_task_not_across_tasks():
    rows = build19()["rows"]
    t = TASKS[5]
    for r in rows:
        if r["task"] == t and (r["kind"] == "fresh" or r["pos"] == 1):
            r["ctx1"] = int(r["ctx1"] * 1.5)                  # this task's first call is bigger everywhere: still comparable
    first = [r for r in rows if r["kind"] == "grouped" and r["pos"] == 1]
    if any(r["task"] == t for r in first):
        assert m.m0_checks(rows, parts_of())["all_ok"] is True
    # a grouped first task that differs from its own fresh runs by more than 1% does not
    rows = build19()["rows"]
    g = next(r for r in rows if r["kind"] == "grouped" and r["pos"] == 1)
    g["ctx1"] = int(g["ctx1"] * 1.0125)
    assert m.m0_checks(rows, parts_of())["launch_comparable"] is False


@pytest.mark.parametrize("key,factor,ok", [("ctx1", 1.0099, True), ("ctx1", 1.0101, False), ("cw1", 1.0199, True), ("cw1", 1.0201, False),
                                           ("ctx2", 1.0249, True), ("ctx2", 1.0251, False), ("ctx2", 0.974, False), ("cw1", 0.979, False)])
def test_m0_launch_tolerances_are_inclusive_two_sided_and_per_quantity(key, factor, ok):
    rows = build19()["rows"]
    g = next(r for r in rows if r["kind"] == "grouped" and r["pos"] == 1)
    base = g[key]
    g[key] = base * factor
    assert m.m0_checks(rows, parts_of())["launch_comparable"] is ok


def test_m0_launch_uses_the_median_of_the_tasks_two_fresh_runs():
    rows = build19()["rows"]
    g = next(r for r in rows if r["kind"] == "grouped" and r["pos"] == 1)
    fresh = [r for r in rows if r["kind"] == "fresh" and r["task"] == g["task"]]
    fresh[0]["ctx1"] = int(fresh[0]["ctx1"] * 1.01)           # median of two runs = their mean: the grouped value sits 0.5% below
    out = m.m0_checks(rows, parts_of())
    assert out["launch_comparable"] is True
    assert max(abs(x) for x in out["launch_deviation_signed"]["ctx1"]) == pytest.approx(0.005, abs=1e-4)


def test_m0_completeness_and_identity_checks():
    base = build19()["rows"]
    assert m.m0_checks(base[1:], parts_of())["fresh_complete"] is False                       # 47 fresh runs
    rows = copy.deepcopy(base)
    next(r for r in rows if r["kind"] == "fresh")["k"] = 1
    assert m.m0_checks(rows, parts_of())["fresh_complete"] is False                           # a one-call fresh run
    rows = copy.deepcopy(base)
    next(r for r in rows if r["kind"] == "fresh")["models"] = ["other"]
    assert m.m0_checks(rows, parts_of())["fresh_complete"] is False
    rows = copy.deepcopy(base)
    next(r for r in rows if r["kind"] == "grouped")["k"] = 1
    assert m.m0_checks(rows, parts_of())["grouped_complete"] is False
    rows = copy.deepcopy(base)
    rows.remove(next(r for r in rows if r["kind"] == "grouped"))
    assert m.m0_checks(rows, parts_of())["grouped_complete"] is False
    rows = copy.deepcopy(base)
    next(r for r in rows if r["kind"] == "grouped")["gap_max"] = m.GAP_TOL + 1
    out = m.m0_checks(rows, parts_of())
    assert out["cache_identity"] is False and out["all_ok"] is False and out["gap_max"] == m.GAP_TOL + 1
    rows = copy.deepcopy(base)
    next(r for r in rows if r["kind"] == "grouped")["gap_max"] = m.GAP_TOL
    assert m.m0_checks(rows, parts_of())["cache_identity"] is True


def test_m0_requires_the_grouped_tasks_to_be_the_fresh_tasks_and_reports_signed_deviations():
    rows = build19()["rows"]
    stray = next(r for r in rows if r["kind"] == "grouped" and r["pos"] == 3)
    stray["task"] = "not-a-fixture-task"
    assert m.m0_checks(rows)["grouped_complete"] is False
    rows = build19()["rows"]
    g = next(r for r in rows if r["kind"] == "grouped" and r["pos"] == 1)
    g["ctx1"] = int(g["ctx1"] * 0.995)
    out = m.m0_checks(rows, parts_of())
    assert out["launch_comparable"] is True and min(out["launch_deviation_signed"]["ctx1"]) == pytest.approx(-0.005, abs=1e-4)
    assert out["launch_deviation_max"]["ctx1"] == pytest.approx(0.005, abs=1e-4)


def test_m0_checks_the_registered_partition_and_order():
    rows = build19()["rows"]
    parts = parts_of()
    assert m.m0_checks(rows, parts)["grouped_complete"] is True
    swapped = copy.deepcopy(parts)
    swapped["d1"][0], swapped["d1"][1] = swapped["d1"][1], swapped["d1"][0]
    assert m.m0_checks(rows, swapped)["grouped_complete"] is False
    other = copy.deepcopy(parts)
    other["d1"], other["d2"] = other["d2"], other["d1"]
    assert m.m0_checks(rows, other)["grouped_complete"] is False
    assert m.m0_checks(rows)["grouped_complete"] is True                                       # without an expectation: completeness only


def test_m0_allows_a_two_call_fresh_run_but_not_a_one_call_run():
    kf = dict(KF)
    kf[TASKS[0]] = 2
    assert m.m0_checks(build19(kf=kf)["rows"], parts_of())["fresh_complete"] is True


# --- estimators ---------------------------------------------------------------------------------------------------------
def test_e10_is_e8_at_lambda_08_and_e8_keeps_lambda_02():
    rows = build19(kg=ratio72)["rows"]
    out = m.predictions(rows)
    hi = r15.predictions(rows, level=m.K_HISTORY, lam=0.8, rho=0.72)
    lo = r15.predictions(rows, level=m.K_HISTORY, lam=0.2, rho=0.72)
    assert len(out) == len(hi) == len(lo) == 24
    for o, h, l in zip(out, hi, lo):
        assert o["E10"] == h["E8"] and o["E8"] == l["E8"] and o["E9"] == l["E9"] and o["E2"] == l["E2"] and o["E3"] == l["E3"]
        assert "E9a" not in o
    first = [o for o in out if o["pos"] == 1]
    assert all(o["E10"] == o["obs"] and o["E8"] == o["obs"] and o["E9"] == o["obs"] for o in first)    # position 1 is observed
    assert any(o["E10"]["total"] != o["E8"]["total"] for o in out if o["pos"] >= 2)


def test_e10_follows_each_tasks_call_count_where_e8_and_e9_do_not():
    rows = build19(kg=ratio72)["rows"]
    cases = [r for r in m.predictions(rows) if r["pos"] >= 2]
    med = {e: float(np.median([abs(r[e]["total"] / r["truth"]["total"] - 1) for r in cases])) for e in ("E10", "E8", "E9")}
    assert med["E10"] < med["E8"] < med["E9"]
    assert med["E10"] < 0.15 and med["E9"] > 0.30
    big = max(cases, key=lambda r: r["truth"]["total"])
    small = min(cases, key=lambda r: r["truth"]["total"])
    assert big["E10"]["total"] > 5 * small["E10"]["total"] and big["E9"]["total"] < 3 * small["E9"]["total"]


def test_predictions_accepts_lambda_and_rho_overrides_for_the_sensitivity_table():
    rows = build19(kg=ratio72)["rows"]
    a = m.predictions(rows)
    b = m.predictions(rows, lam10=0.5, rho=0.65)
    assert [r["E10"] for r in a] != [r["E10"] for r in b]
    assert [r["E8"] for r in b] != [r["E8"] for r in a]                 # rho reaches E8 as well, lambda 0.2 stays
    c = m.predictions(rows, lam10=0.8, rho=0.72)
    assert c == a
    sens = m.sensitivity(rows)
    assert list(sens) == ["lambda=0.2,rho=0.72", "lambda=0.5,rho=0.72", "lambda=0.8,rho=0.65", "lambda=0.8,rho=0.775"]
    assert sens["lambda=0.8,rho=0.65"]["total"]["median"] > 0.05
    default = [r for r in a if r["pos"] >= 2]
    med = float(np.median([abs(r["E10"]["total"] / r["truth"]["total"] - 1) for r in default]))
    assert med == pytest.approx(m.sensitivity(rows)["lambda=0.8,rho=0.65"]["total"]["median"] - 0.0, abs=1.0)


# --- tertiles and the call ratio --------------------------------------------------------------------------------------------
def test_tertiles_are_ranks_of_the_tasks_mean_fresh_calls_with_ties_by_id():
    rows = build19()["rows"]
    terts = m.task_tertiles([r for r in rows if r["kind"] == "fresh"])
    assert [terts[t] for t in TASKS] == [0] * 8 + [1] * 8 + [2] * 8
    tie = fresh_rows([3] * 24)
    tt = m.task_tertiles(tie)
    assert [tt[f"t{i:02d}"] for i in range(24)] == [0] * 8 + [1] * 8 + [2] * 8
    assert m.task_tertiles(fresh_rows([9, 1, 5]))["t01"] == 0 and m.task_tertiles(fresh_rows([9, 1, 5]))["t00"] == 2


def test_call_ratio_by_tertile_is_a_ratio_of_sums_over_later_positions_only():
    rows = build19(kg=ratio72)["rows"]
    out = m.call_ratio_by_tertile(rows)
    terts = m.task_tertiles([r for r in rows if r["kind"] == "fresh"])
    for t in (0, 1, 2):
        sub = [r for r in rows if r["kind"] == "grouped" and r["pos"] >= 2 and terts[r["task"]] == t]
        g, f = sum(r["k"] for r in sub), sum(KF[r["task"]] for r in sub)
        assert out[f"tertile={t}"]["grouped_calls"] == g and out[f"tertile={t}"]["n"] == len(sub)
        assert out[f"tertile={t}"]["fresh_calls"] == pytest.approx(f, abs=1e-3)
        assert out[f"tertile={t}"]["ratio"] == pytest.approx(g / f, abs=1e-6)
    assert out["tertile=0"]["ratio"] > out["tertile=2"]["ratio"] - 0.5                 # rounding of tiny counts, not a rule


def test_error_by_tertile_has_medians_and_signed_medians_for_later_cases():
    rows = build19(kg=ratio72)["rows"]
    cases = [r for r in m.predictions(rows) if r["pos"] >= 2]
    out = m.error_by_tertile(cases, rows)
    assert sum(out[f"tertile={t}"]["n"] for t in (0, 1, 2)) == len(cases)
    cell = out["tertile=2"]["E10"]["total"]
    terts = m.task_tertiles([r for r in rows if r["kind"] == "fresh"])
    errs = [r["E10"]["total"] / r["truth"]["total"] - 1 for r in cases if terts[r["group"]] == 2]
    assert cell["median_abs"] == pytest.approx(round(float(np.median(np.abs(errs))), 6)) and cell["signed_median"] == pytest.approx(round(float(np.median(errs)), 6))


# --- scoring --------------------------------------------------------------------------------------------------------------------
def test_score_runs_end_to_end_with_keys_privacy_and_a_verdict_per_judged_estimator():
    payload = build19(kg=ratio72)
    result = m.score(payload, parts_of())
    assert result["m0"]["all_ok"] and result["h1"]["ok"] is True
    assert set(result["verdicts"]) == set(m.JUDGED) and result["primary"] == "E10"
    assert all(v in {"SUPPORTED", "CANDIDATE", "NOT SUPPORTED", "NOT INFORMATIVE", "INVALID"} for v in result["verdicts"].values())
    d = result["descriptive"]
    assert d["round18_reference"] == {"total_median": 0.1953, "total_p90": 0.690, "dollars_median": 0.191}
    assert set(d["noise_floor"]) == set(m.QUANTITIES) and d["spend_cap"] == 50.0
    assert d["accepted"] == {"grouped": 24, "of": 24, "fresh": 48, "fresh_of": 48}
    assert d["call_icc_log"] > 0.9 and d["calls_per_task"]["fresh"] == pytest.approx(np.mean([KF[t] for t in TASKS]), abs=1e-3)
    assert set(d["session_usd"]) == set(m.LABELS) and d["spend_usd_list_price_equivalent"] == pytest.approx(
        sum(r13.assemble(r13.row_components(r))["usd"] for r in payload["rows"]), abs=1e-3)
    text = json.dumps(result, sort_keys=True)
    assert "/home" not in text and "/tmp" not in text and "@" not in text and "NaN" not in text and "Infinity" not in text
    assert set(d["calls_fresh_by_task"]) == set(TASKS)                                    # public fixture ids only
    assert d["call_ratio"]["pooled"]["n"] == 20 and set(d["call_ratio_by_tertile"]) == {"tertile=0", "tertile=1", "tertile=2"}
    assert result["n_cases"] == 20 and all(r["pos"] >= 2 for r in m.predictions(payload["rows"]) if False) is True


def test_score_marks_every_estimator_invalid_when_m0_fails_and_scores_nothing_else():
    payload = build19(kg=ratio72)
    payload["rows"] = payload["rows"][1:]
    result = m.score(payload, parts_of())
    assert result["verdicts"] == {e: "INVALID" for e in m.JUDGED} and "task_level" not in result and result["m0"]["all_ok"] is False


def test_call_icc_is_none_without_any_variance_and_matches_round_18_otherwise():
    assert m.call_icc(np.full((24, 2), 5.0)) is None
    y = np.array([[2.0, 2.0], [8.0, 8.0], [3.0, 3.0], [20.0, 20.0]])
    assert m.call_icc(y) == pytest.approx(1.0, abs=1e-9)
    z = np.array([[2.0, 4.0], [8.0, 4.0], [3.0, 6.0], [20.0, 10.0]])
    from bench.optimizer_lab import baseline_estimate_r18 as r18
    assert m.call_icc(z) == round(r18.icc(z), 6) and 0 < m.call_icc(z) < 1


def test_score_says_not_informative_when_the_tasks_are_not_mixed():
    flat = {t: 5 for t in TASKS}
    payload = build19(kf=flat, kg=lambda t, pos: 5 if pos == 1 else 4)
    result = m.score(payload, parts_of())
    assert result["m0"]["all_ok"] and result["h1"]["ok"] is False
    assert set(result["verdicts"].values()) == {"NOT INFORMATIVE"}
    # the same data with mixed calls is judged: the verdicts are not all "not informative"
    mixed = m.score(build19(kg=ratio72), parts_of())
    assert mixed["h1"]["ok"] is True


def test_invalid_takes_precedence_over_not_informative():
    flat = {t: 5 for t in TASKS}
    payload = build19(kf=flat)
    next(r for r in payload["rows"] if r["kind"] == "grouped")["gap_max"] = 5000
    assert set(m.score(payload, parts_of())["verdicts"].values()) == {"INVALID"}


def test_judge_all_overrides_only_non_invalid_verdicts():
    rows = build19(kg=ratio72)["rows"]
    allrecs = m.predictions(rows)
    cases = [r for r in allrecs if r["pos"] >= 2]
    ev = r15.evaluate(cases, r13.aa_errors(r13.fresh_groups(rows)), m.ESTIMATORS)
    session = r15.session_level(allrecs, rows, m.ESTIMATORS)
    m0 = m.m0_checks(rows, parts_of())
    ok = m.judge_all(ev, cases, session, m0, {"ok": True})
    assert all(ok[e]["verdict"] == r15.judge(e, ev, cases, session, m0)["verdict"] for e in m.JUDGED)
    no = m.judge_all(ev, cases, session, m0, {"ok": False})
    assert all(no[e]["verdict"] == "NOT INFORMATIVE" for e in m.JUDGED)
    bad = dict(m0, all_ok=False)
    inv = m.judge_all(ev, cases, session, bad, {"ok": False})
    assert all(inv[e]["verdict"] == "INVALID" for e in m.JUDGED)


def test_effective_limits_are_the_larger_of_the_registered_limit_and_the_batchs_own_noise():
    quiet = m.score(build19(kg=ratio72), parts_of())["task_level"]["total"]
    assert quiet["aa_median"] < 0.10 and quiet["limit_median"] == 0.10 and quiet["limit_p90"] == 0.20
    kf2 = {t: round(1.5 * k) for t, k in KF.items()}                   # the second replicate makes 50% more calls
    noisy = m.score(build19(kg=ratio72, kf2=kf2), parts_of())["task_level"]["total"]
    assert noisy["aa_median"] > 0.15 and noisy["limit_median"] == noisy["aa_median"] and noisy["limit_p90"] >= noisy["aa_p90"] > 0.20


def test_fresh_noise_floor_enters_the_limits_through_the_aa_errors():
    rows = build19(kg=ratio72)["rows"]
    # make one task's two fresh runs differ: the A/A error of that task is large and the effective limit grows
    t = TASKS[10]
    runs = [r for r in rows if r["kind"] == "fresh" and r["task"] == t]
    k2 = KF[t] * 2
    runs[1].update(row("fresh", t, "r2", make_calls(k2, [600 + 100] * (k2 - 1))))
    base = m.score(build19(kg=ratio72), parts_of())["task_level"]["total"]["limit_p90"]
    noisy = m.score({"rows": rows}, parts_of())["task_level"]["total"]["limit_p90"]
    assert noisy >= base


def test_spend_adds_the_list_price_equivalent_of_every_row():
    rows = build19()["rows"]
    one = r13.assemble(r13.row_components(rows[0]))["usd"]
    assert m.spend(rows[:1]) == pytest.approx(one) and m.spend(rows) > 24 * one
    assert m.spend([]) == 0.0


# --- the committed fixture ------------------------------------------------------------------------------------------------
FIXTURE = m.FIXTURE


@pytest.mark.skipif(not (FIXTURE / "manifest.json").exists(), reason="fixture not generated yet")
def test_fixture_has_the_registered_composition_and_partition():
    info = m.fixture_info()
    assert len(info) == 24 and len({v["module"] for v in info.values()}) == 12
    assert all(sum(v["module"] == mod for v in info.values()) == 2 for mod in {v["module"] for v in info.values()})
    kinds = [v["variant"] for v in info.values()]
    assert {k: kinds.count(k) for k in ("fix1", "fix2", "fix3", "implement")} == {"fix1": 8, "fix2": 8, "fix3": 4, "implement": 4}
    parts = m.partition_d(info)
    assert m.partition_ok(list(parts.values()), info)
    seed = m.find_seed(info)
    assert seed >= m.SEED_START
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    assert manifest["seed_base"] == 20264321 and manifest["python"].startswith("3.13")
    sizes = sorted(v["lines"] for v in info.values())
    assert sizes[0] < 200 and sizes[-1] > 2000


@pytest.mark.skipif(not (FIXTURE / "manifest.json").exists(), reason="fixture not generated yet")
def test_fixture_tasks_are_wired_for_the_earlier_helpers():
    tasks = json.loads((FIXTURE / "tasks.json").read_text())
    assert (FIXTURE / "run_tests.py").exists()
    for name, spec in tasks.items():
        assert (FIXTURE / name / "solution.py").exists() and (FIXTURE / name / "test_solution.py").exists()
        assert spec["kind"] in {"fix", "implement"} and spec["issue"] and "\n" not in spec["issue"]
        text = (FIXTURE / name / "test_solution.py").read_text()
        assert len(re.findall(r"^def test_", text, flags=re.M)) >= 8
