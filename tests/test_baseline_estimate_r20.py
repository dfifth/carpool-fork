"""Synthetic tests for round 20 (addendum U): the constants and the plan text, the partition rule (one task of each module per session,
fault-count band), the development probe's go rule, the stage-1 stop rule (H1 unchanged, reads of the original, spend), the tables by
fault count, and scoring through round 19's estimators on the committed `spread20` fixture's task ids."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r19 as r19
from bench.optimizer_lab import baseline_estimate_r20 as m
from tests.test_baseline_estimate_r13 import make_calls, row

PLAN = Path("bench/optimizer_lab/PLAN-baseline-estimate.md")
needs_fixture = pytest.mark.skipif(not (m.FIXTURE / "manifest.json").exists(), reason="fixture not generated yet")


def synth_info(faults_by_session=None):
    """24 tasks s{s}_m{j}: module j of session s; faults per task from faults_by_session[s] (a list of six)."""
    faults_by_session = faults_by_session or [[1, 1, 2, 4, 8, 2], [4, 2, 8, 4, 1, 1], [1, 1, 1, 1, 8, 2], [8, 1, 1, 4, 1, 1]]
    info, parts = {}, []
    for s, fs in enumerate(faults_by_session):
        part = []
        for j, f in enumerate(fs):
            t = f"s{s}_m{j}"
            info[t] = {"module": f"mod{j}", "lines": 100 * (j + 1), "variant": f"fix{f}", "faults": f}
            part.append(t)
        parts.append(part)
    return info, parts


# --- constants and the plan text --------------------------------------------------------------------------------------
def test_constants_are_the_registered_ones():
    assert (m.REPS, m.LABELS, m.SEED_START, m.FAULT_BAND) == (("u1", "u2"), ("d1", "d2", "d3", "d4"), 20265201, 0.25)
    assert (m.MAX_READS, m.STAGE1_SPEND_STOP, m.SPEND_CAP) == (6, 20.0, 55.0)
    assert (m.PROBE_RATIO_MIN, m.PROBE_MIN_ACCEPTED, m.PROBE_MAX_CONTINUES, m.PROBE_MAX_READS) == (3.0, 5, 1, 1)
    assert m.MODEL == r19.MODEL == "claude-sonnet-5-5"
    assert (r19.H1_CV, r19.H1_RATIO, r19.RHO, r19.LAMBDA_E8, r19.LAMBDA_E10, r19.K_HISTORY) == (0.40, 1.8, 0.72, 0.2, 0.8, 4.625)
    assert m.FIXTURE.name == "spread20"


def test_the_plan_text_carries_the_registered_numbers():
    text = PLAN.read_text()
    block = text[text.index("## Addendum U (round 20)"):]
    for needle in ("20265101", "20265001", "20265201", "3.0 times", "at least 5 of the 6", "USD 55", "USD 20", "fix1 12, fix2 4, fix4 4, fix8 4",
                   "68 faults", "more than 6 of them reach the installed original", "ipaddress and statistics", "fail-fast", "within 25%",
                   "unchanged"):
        assert needle in block, needle


# --- partition ------------------------------------------------------------------------------------------------------------
def test_partition_ok_needs_one_task_of_each_module_per_session_and_a_fault_band():
    info, parts = synth_info()
    assert m.partition_ok(parts, info)
    dup = [list(p) for p in parts]
    dup[0][2], dup[1][1] = "s1_m1", "s0_m2"                # session 0 now holds module 1 twice; session 1 holds module 2 twice
    assert not m.partition_ok(dup, info)
    one = [list(p) for p in parts]
    one[0][5] = "s0_m0"                                    # a session holding one module twice, nothing else changed
    assert not m.partition_ok(one, info)


def test_fault_band_is_inclusive_at_exactly_twenty_five_percent_and_fails_beyond_it():
    info, parts = synth_info([[5] * 6, [4] * 6, [4] * 6, [3] * 6])             # overall mean 4; session means 5, 4, 4, 3: exactly +25% and -25%
    assert m.partition_ok(parts, info)
    info2, parts2 = synth_info([[5, 5, 5, 5, 5, 6], [4] * 6, [4] * 6, [3, 3, 3, 3, 3, 2]])    # overall mean 4; sessions at 5.1667 and 2.8333
    assert not m.partition_ok(parts2, info2)
    info3, parts3 = synth_info([[6, 6, 6, 6, 6, 6], [4] * 6, [3] * 6, [3] * 6])               # overall mean 4; session 0 at +50%
    assert not m.partition_ok(parts3, info3)
    info4, parts4 = synth_info([[5] * 6, [5] * 6, [3] * 6, [3] * 6])                           # two sessions at exactly +25% and two at -25%
    assert m.partition_ok(parts4, info4)


def test_find_seed_start_is_inclusive_and_limit_bounds_the_search():
    info, _ = synth_info()
    ok = [s for s in range(m.SEED_START, m.SEED_START + 120000) if m.partition_ok(r13.partition(sorted(info), s), info)]
    assert len(ok) >= 2
    assert m.find_seed(info, start=ok[0]) == ok[0] and m.find_seed(info, start=ok[0] + 1) == ok[1]
    assert m.find_seed(info, start=ok[0] + 1, limit=ok[1] - ok[0]) == ok[1]
    with pytest.raises(ValueError):
        m.find_seed(info, start=ok[0] + 1, limit=ok[1] - ok[0] - 1)


@needs_fixture
def test_committed_partition_has_the_registered_seed_and_shape():
    info = m.fixture_info()
    assert len(info) == 24 and sum(v["faults"] for v in info.values()) == 68
    seed = m.find_seed(info)
    assert seed == 20366046 and seed >= m.SEED_START
    parts = m.partition_d(info)
    assert list(parts) == ["d1", "d2", "d3", "d4"] and m.partition_ok(list(parts.values()), info)
    assert m.partition_d(info, seed) == parts
    for tasks in parts.values():
        assert len(tasks) == 6 and sorted(info[t]["module"] for t in tasks) == sorted(set(v["module"] for v in info.values()))
        assert sum(info[t]["variant"] == "fix8" for t in tasks) == 1
    assert sorted(sum(info[t]["faults"] for t in tasks) for tasks in parts.values()) == [14, 16, 18, 20]


@needs_fixture
def test_fixture_info_reads_modules_lines_variants_and_fault_counts():
    info = m.fixture_info()
    assert info["ipaddress_d"] == {"module": "ipaddress", "lines": 2445, "variant": "fix8", "faults": 8}
    assert info["ntpath_a"]["variant"] == "fix1" and info["ntpath_a"]["faults"] == 1
    assert {v["variant"]: v["faults"] for v in info.values()} == {"fix1": 1, "fix2": 2, "fix4": 4, "fix8": 8}


# --- the probe -------------------------------------------------------------------------------------------------------------
PROBE_MAN = {f"{mod}_{s}": {"variant": v} for mod in ("ipaddress", "statistics") for s, v in zip("abc", ("fix1", "fix4", "fix8"))}


def probe_rows(k1=(4, 4), k4=(8, 8), k8=(14, 14), accepted=None, continues=None):
    ks = {"ipaddress_a": k1[0], "statistics_a": k1[1], "ipaddress_b": k4[0], "statistics_b": k4[1], "ipaddress_c": k8[0], "statistics_c": k8[1]}
    rows = []
    for i, (t, k) in enumerate(ks.items()):
        x = row("fresh", t, "p1", make_calls(k, [600] * (k - 1)))
        if accepted is not None:
            x["accepted"] = bool(accepted[i])
        if continues is not None:
            x["continues"] = continues[i]
        rows.append(x)
    return rows


def test_probe_goes_when_all_three_conditions_hold():
    res = m.probe_judge(probe_rows(), PROBE_MAN, 0)
    assert res["go"] is True and res["verdict"] == "GO to stage 1"
    assert res["mean_calls_by_variant"] == {"fix1": 4.0, "fix4": 8.0, "fix8": 14.0} and res["fix8_over_fix1"] == 3.5
    assert res["a_accepted"] and res["b_ratio"] and res["c_reads"] and res["accepted_within_one_continue"] == 6 and res["runs"] == 6
    assert res["calls_by_variant"] == {"fix1": [4.0, 4.0], "fix4": [8.0, 8.0], "fix8": [14.0, 14.0]}
    assert res["integrity"] == {"models": [r19.MODEL], "cache_misses": 0, "continue_messages": 0}
    assert res["rule"] == {"accepted_min": 5, "continues_max_each": 1, "fix8_over_fix1_calls_min": 3.0, "reads_original_max": 1}


def test_probe_ratio_threshold_is_inclusive_at_three_and_compares_means_of_the_two_runs():
    assert m.probe_judge(probe_rows(k1=(4, 4), k8=(12, 12)), PROBE_MAN, 0)["go"] is True              # exactly 3.0
    low = m.probe_judge(probe_rows(k1=(4, 4), k8=(12, 11)), PROBE_MAN, 0)                               # 2.875
    assert low["go"] is False and low["fix8_over_fix1"] == 2.875 and "calls do not grow enough" in low["verdict"]
    assert "too few" not in low["verdict"] and "reads" not in low["verdict"]
    assert m.probe_judge(probe_rows(k1=(3, 5), k8=(12, 12)), PROBE_MAN, 0)["go"] is True              # the mean of 3 and 5 is 4


def test_probe_needs_five_accepted_runs_each_within_one_continue():
    five = m.probe_judge(probe_rows(accepted=[True] * 5 + [False]), PROBE_MAN, 0)
    assert five["go"] is True and five["accepted_within_one_continue"] == 5
    four = m.probe_judge(probe_rows(accepted=[True] * 4 + [False] * 2), PROBE_MAN, 0)
    assert four["go"] is False and "too few accepted runs" in four["verdict"] and "calls do not grow" not in four["verdict"]
    two_continues = m.probe_judge(probe_rows(continues=[0, 0, 0, 0, 0, 2]), PROBE_MAN, 0)             # accepted but after two continue messages
    assert two_continues["go"] is True and two_continues["accepted_within_one_continue"] == 5
    both = m.probe_judge(probe_rows(continues=[0, 0, 0, 0, 2, 2]), PROBE_MAN, 0)
    assert both["go"] is False and both["accepted_within_one_continue"] == 4
    one = m.probe_judge(probe_rows(continues=[1] * 6), PROBE_MAN, 0)
    assert one["go"] is True and one["integrity"]["continue_messages"] == 6


def test_probe_allows_one_read_of_the_original_but_not_two():
    assert m.probe_judge(probe_rows(), PROBE_MAN, 1)["go"] is True
    two = m.probe_judge(probe_rows(), PROBE_MAN, 2)
    assert two["go"] is False and "reads of the original" in two["verdict"] and two["reads_of_installed_original"] == 2 and two["c_reads"] is False


def test_probe_with_the_wrong_number_of_runs_or_a_missing_level_does_not_go():
    assert m.probe_judge(probe_rows()[:5], PROBE_MAN, 0)["go"] is False
    only = [r for r in probe_rows() if PROBE_MAN[r["task"]]["variant"] != "fix8"]
    res = m.probe_judge(only, PROBE_MAN, 0)
    assert res["go"] is False and res["fix8_over_fix1"] is None and res["b_ratio"] is False


def test_probe_reports_all_failed_reasons_together():
    res = m.probe_judge(probe_rows(k8=(5, 5), accepted=[True] * 3 + [False] * 3), PROBE_MAN, 3)
    assert res["verdict"].startswith("STOP (too few accepted runs, calls do not grow enough with the fault count, reads of the original)")
    assert res["spend_usd"] > 0 and "list-price" in res["price_note"]


# --- stage 1 ---------------------------------------------------------------------------------------------------------------
VARIANTS = ["fix1", "fix2", "fix4", "fix8"]
FAULTS = {"fix1": 1, "fix2": 2, "fix4": 4, "fix8": 8}


def stage_rows(calls, accepted=None):
    rows, man = [], {}
    for i, k in enumerate(calls):
        t = f"t{i:02d}"
        v = VARIANTS[i % 4]
        x = row("fresh", t, "u1", make_calls(int(k), [600] * (int(k) - 1)))
        x["accepted"] = True if accepted is None else bool(accepted[i])
        rows.append(x)
        man[t] = {"variant": v, "faults": FAULTS[v], "lines": 100 + 50 * i}
    return rows, man


MIXED = [3] * 12 + [5] * 4 + [8] * 4 + [14] * 4
FLAT = [4] * 12 + [5] * 12


def test_stage1_goes_on_mixed_calls_and_stops_on_flat_calls():
    rows, man = stage_rows(MIXED)
    ok = m.stage1_report(rows, man, 0)
    assert ok["go"] is True and ok["verdict"] == "GO to stage 2" and ok["stage1"]["h1"]["ok"] is True
    flat = m.stage1_report(*stage_rows(FLAT), 0)
    assert flat["go"] is False and flat["verdict"].startswith("NOT INFORMATIVE (H1 failed)") and "nothing was scored" in flat["verdict"]
    assert "reads" not in flat["verdict"] and "spend" not in flat["verdict"] and "unaccepted" not in flat["verdict"]


def test_stage1_rule_block_names_the_registered_limits():
    rows, man = stage_rows(MIXED)
    assert m.stage1_report(rows, man, 0)["rule"] == {"h1_cv_min": 0.4, "h1_p90_over_median_min": 1.8, "max_unaccepted": 6,
                                                      "max_reads_of_original": 6, "spend_stop_usd": 20.0}


def test_stage1_stops_above_six_reads_of_the_original_but_not_at_six():
    rows, man = stage_rows(MIXED)
    assert m.stage1_report(rows, man, 6)["go"] is True
    stopped = m.stage1_report(rows, man, 7)
    assert stopped["go"] is False and "reads of the original" in stopped["verdict"] and "H1" not in stopped["verdict"]
    assert stopped["integrity"]["reads_of_installed_original"] == 7 and stopped["integrity"]["stop_if_reads_more_than"] == 6


def test_stage1_stops_above_six_unaccepted_runs_but_not_at_six():
    ok = m.stage1_report(*stage_rows(MIXED, accepted=[False] * 6 + [True] * 18), 0)
    assert ok["go"] is True and ok["stage1"]["unaccepted"] == 6
    stopped = m.stage1_report(*stage_rows(MIXED, accepted=[False] * 7 + [True] * 17), 0)
    assert stopped["go"] is False and "too many unaccepted runs" in stopped["verdict"] and "H1" not in stopped["verdict"]


def test_stage1_spend_stop_is_at_twenty_dollars_inclusive(monkeypatch):
    rows, man = stage_rows(MIXED)
    monkeypatch.setattr(r19, "spend", lambda rs: 20.0)
    assert m.stage1_report(rows, man, 0)["go"] is True
    monkeypatch.setattr(r19, "spend", lambda rs: 20.01)
    over = m.stage1_report(rows, man, 0)
    assert over["go"] is False and "spend above the stop" in over["verdict"] and "H1" not in over["verdict"]
    assert over["spend_usd_scored_runs"] == 20.01


def test_stage1_stops_on_an_incomplete_stage_and_names_every_reason_that_applies():
    rows, man = stage_rows(MIXED)
    short = m.stage1_report(rows[:23], man, 0)
    assert short["go"] is False and "incomplete stage 1" in short["verdict"]
    rows2, man2 = stage_rows(FLAT, accepted=[False] * 8 + [True] * 16)
    all_ = m.stage1_report(rows2, man2, 9)
    for reason in ("H1 failed", "too many unaccepted runs", "reads of the original"):
        assert reason in all_["verdict"]


def test_stage1_names_only_the_reasons_that_apply_at_each_limit(monkeypatch):
    rows, man = stage_rows(FLAT, accepted=[False] * 6 + [True] * 18)           # exactly six unaccepted, H1 failing
    monkeypatch.setattr(r19, "spend", lambda rs: 20.0)                          # exactly at the spend stop
    res = m.stage1_report(rows, man, 6)                                          # exactly six reads
    assert res["go"] is False
    assert res["verdict"].startswith("NOT INFORMATIVE (H1 failed):") and res["verdict"].count("(") == 1
    assert all(w not in res["verdict"] for w in ("unaccepted", "reads", "spend", "incomplete"))


def test_stage1_calls_tables_by_fault_count_and_correlations():
    rows, man = stage_rows(MIXED)
    res = m.stage1_report(rows, man, 0)
    byv = res["calls"]["by_variant"]
    assert set(byv) == set(VARIANTS)
    for v in VARIANTS:
        ks = [k for i, k in enumerate(MIXED) if VARIANTS[i % 4] == v]
        assert byv[v] == {"n": 6, "mean": round(float(np.mean(ks)), 4), "median": round(float(np.median(ks)), 4), "min": float(min(ks)), "max": float(max(ks))}
    calls = np.array(MIXED, float)
    faults = np.array([FAULTS[VARIANTS[i % 4]] for i in range(24)], float)
    assert res["calls"]["corr_with_faults"] == pytest.approx(float(np.corrcoef(calls, faults)[0, 1]), abs=1e-3)
    assert res["calls"]["cv"] == pytest.approx(float(calls.std(ddof=1) / calls.mean()), abs=1e-4)
    assert res["calls"]["mean_against_k_history"]["k"] == 4.625
    assert res["calls"]["all"]["n"] == 24 and res["calls"]["all"]["min"] == 3.0 and res["calls"]["all"]["max"] == 14.0
    totals = [r["inp"] + r["cw"] + r["cr"] + r["out"] for r in rows]
    assert res["tokens_per_run"]["n"] == 24 and res["tokens_per_run"]["mean"] == round(float(np.mean(totals)), 4)
    assert res["tokens_per_run"]["min"] == float(min(totals)) and res["tokens_per_run"]["max"] == float(max(totals))
    assert res["tokens_per_run"]["cv"] == round(float(np.std(totals, ddof=1) / np.mean(totals)), 4)
    assert res["integrity"]["models"] == [r19.MODEL] and res["integrity"]["cache_misses"] == 0


def test_stage1_result_has_no_path_or_account():
    text = json.dumps(m.stage1_report(*stage_rows(MIXED), 0), sort_keys=True)
    assert "/home" not in text and "/tmp" not in text and "@" not in text and "NaN" not in text


# --- tables by fault count -------------------------------------------------------------------------------------------------
def test_call_ratio_by_variant_is_a_ratio_of_sums_over_later_positions_ordered_by_fault_count():
    info = {"a": {"variant": "fix8", "faults": 8}, "b": {"variant": "fix1", "faults": 1}, "c": {"variant": "fix1", "faults": 1}}
    rows = [row("fresh", t, f"u{r}", make_calls(k, [600] * (k - 1))) for t, k in (("a", 14), ("b", 4), ("c", 6)) for r in (1, 2)]
    grouped = [row("grouped", "a", "s", make_calls(10, [600] * 9), None, session="d1", pos=1),
               row("grouped", "a", "s", make_calls(10, [600] * 9), None, session="d2", pos=2),
               row("grouped", "b", "s", make_calls(3, [600] * 2), None, session="d1", pos=2),
               row("grouped", "c", "s", make_calls(4, [600] * 3), None, session="d2", pos=3)]
    out = m.call_ratio_by_variant(rows + grouped, info)
    assert list(out) == ["fix1", "fix8"]
    assert out["fix1"] == {"n": 2, "grouped_calls": 7.0, "fresh_calls": 10.0, "ratio": 0.7}
    assert out["fix8"] == {"n": 1, "grouped_calls": 10.0, "fresh_calls": 14.0, "ratio": round(10 / 14, 6)}


def test_call_ratio_by_variant_orders_the_levels_by_fault_count_not_by_name():
    info = {"a": {"variant": "z1", "faults": 1}, "b": {"variant": "a8", "faults": 8}, "c": {"variant": "m4", "faults": 4}}
    rows = [row("fresh", t, f"u{r}", make_calls(5, [600] * 4)) for t in info for r in (1, 2)]
    rows += [row("grouped", t, "s", make_calls(4, [600] * 3), None, session="d1", pos=2) for t in info]
    assert list(m.call_ratio_by_variant(rows, info)) == ["z1", "m4", "a8"]


def test_error_by_variant_orders_the_levels_by_fault_count_not_by_name():
    info = {"a": {"variant": "z1", "faults": 1}, "b": {"variant": "a8", "faults": 8}, "c": {"variant": "m4", "faults": 4}}
    recs = [{"group": t, "pos": 2, "truth": {"total": 100.0, "usd": 10.0}, **{e: {"total": 110.0, "usd": 11.0} for e in ("E10", "E8", "E2")}} for t in info]
    assert list(m.error_by_variant(recs, info)) == ["z1", "m4", "a8"]


def test_error_by_variant_uses_medians_not_means():
    info = {"a": {"variant": "fix1", "faults": 1}}
    def rec(est):
        return {"group": "a", "pos": 2, "truth": {"total": 100.0, "usd": 10.0}, **{e: {"total": est, "usd": est / 10} for e in ("E10", "E8", "E2")}}
    out = m.error_by_variant([rec(110.0), rec(110.0), rec(190.0)], info)
    assert out["fix1"]["E10"]["total"] == {"median_abs": 0.1, "signed_median": 0.1}


def test_error_by_variant_has_medians_and_signed_medians_for_later_cases():
    info = {"a": {"variant": "fix1", "faults": 1}, "b": {"variant": "fix8", "faults": 8}}
    def rec(group, pos, est):
        return {"group": group, "pos": pos, "truth": {"total": 100.0, "usd": 10.0},
                **{e: {"total": est, "usd": est / 10} for e in ("E10", "E8", "E2")}}
    recs = [rec("a", 2, 110.0), rec("a", 3, 90.0), rec("a", 1, 500.0), rec("b", 4, 150.0)]
    out = m.error_by_variant(recs, info)
    assert list(out) == ["fix1", "fix8"] and out["fix1"]["n"] == 2 and out["fix8"]["n"] == 1
    cell = out["fix1"]["E10"]["total"]
    assert cell == {"median_abs": 0.1, "signed_median": 0.0} and out["fix8"]["E8"]["usd"] == {"median_abs": 0.5, "signed_median": 0.5}


# --- scoring on the fixture's own ids ----------------------------------------------------------------------------------
def build20(kf, kg=None, grouped_out=300):
    info = m.fixture_info()
    parts = m.partition_d(info)
    rows = []
    for i, t in enumerate(sorted(info)):
        h = 600 + 10 * i
        for r in m.REPS:
            rows.append(row("fresh", t, r, make_calls(kf[t], [h] * (kf[t] - 1))))
    for label, order in parts.items():
        prev = None
        for pos, t in enumerate(order, 1):
            i = sorted(info).index(t)
            h = 600 + 10 * i
            k = max(2, kg(t, pos) if kg else kf[t])
            calls = make_calls(k, [h] + [h] * (k - 2), prev, out=grouped_out)
            rows.append(row("grouped", t, f"session-{label}", calls, prev, session=label, pos=pos))
            prev = rows[-1]["ctx_last"]
    return {"label": "synthetic", "rows": rows}


def call_levels():
    info = m.fixture_info()
    return {t: {"fix1": 4, "fix2": 6, "fix4": 10, "fix8": 18}[v["variant"]] for t, v in info.items()}


@needs_fixture
def test_score_runs_end_to_end_on_the_fixture_ids_with_the_fault_count_tables():
    kf = call_levels()
    payload = build20(kf, kg=lambda t, pos: kf[t] if pos == 1 else max(2, round(0.72 * kf[t])))
    res = m.score(payload)
    assert res["fixture"] == "spread20" and res["m0"]["all_ok"] and res["h1"]["ok"] is True
    assert set(res["verdicts"]) == set(r19.JUDGED) and res["primary"] == "E10"
    d = res["descriptive"]
    assert d["spend_cap"] == 55.0
    assert list(d["call_ratio_by_variant"]) == ["fix1", "fix2", "fix4", "fix8"]
    assert list(d["error_by_variant"]) == ["fix1", "fix2", "fix4", "fix8"]
    assert d["call_ratio_by_variant"]["fix8"]["ratio"] == pytest.approx(0.72, abs=0.04)
    assert set(d["calls_fresh_by_task"]) == set(m.fixture_info()) and res["n_cases"] == 20
    text = json.dumps(res, sort_keys=True)
    assert "/home" not in text and "/tmp" not in text and "@" not in text and "NaN" not in text


@needs_fixture
def test_score_stops_at_a_failed_data_check_and_checks_the_registered_session_order():
    kf = call_levels()
    payload = build20(kf)
    short = {"label": "x", "rows": payload["rows"][1:]}
    res = m.score(short)
    assert res["verdicts"] == {e: "INVALID" for e in r19.JUDGED} and "task_level" not in res and "call_ratio_by_variant" not in res.get("descriptive", {})
    wrong = m.partition_d(m.fixture_info())
    swapped = {k: list(reversed(v)) for k, v in wrong.items()}
    assert m.score(payload, expected=swapped)["m0"]["grouped_complete"] is False


@needs_fixture
def test_score_says_not_informative_when_the_tasks_do_not_vary():
    kf = {t: 4 for t in m.fixture_info()}
    res = m.score(build20(kf))
    assert res["h1"]["ok"] is False and all(v in ("NOT INFORMATIVE", "INVALID") for v in res["verdicts"].values())


# --- the command line -----------------------------------------------------------------------------------------------
def run_cli(*args):
    done = subprocess.run([sys.executable, "-m", "bench.optimizer_lab.baseline_estimate_r20", *args], capture_output=True, text=True,
                          env={"PYTHONPATH": ".", "PATH": "/usr/bin:/usr/local/bin:/bin"}, timeout=120)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_cli_probe_writes_the_verdict_and_the_aggregates(tmp_path):
    runs, man, out = tmp_path / "runs.json", tmp_path / "man.json", tmp_path / "out.json"
    runs.write_text(json.dumps({"rows": probe_rows()}))
    man.write_text(json.dumps({"tasks": PROBE_MAN}))
    assert run_cli("probe", "--runs", str(runs), "--manifest", str(man), "--reads-original", "0", "--out", str(out)) == "GO to stage 1"
    assert json.loads(out.read_text())["go"] is True


@needs_fixture
def test_cli_stage1_and_score_on_synthetic_rows_of_the_fixture_ids(tmp_path):
    kf = call_levels()
    rows_all = build20(kf, kg=lambda t, pos: kf[t] if pos == 1 else max(2, round(0.72 * kf[t])))
    stage = tmp_path / "stage.json"
    stage.write_text(json.dumps({"rows": [r for r in rows_all["rows"] if r["kind"] == "fresh" and r["label"] == "u1"]}))
    out = tmp_path / "s1.json"
    assert run_cli("stage1", "--runs", str(stage), "--reads-original", "0", "--out", str(out)) == "GO to stage 2"
    assert json.loads(out.read_text())["spend_usd_scored_runs"] > 0
    full = tmp_path / "full.json"
    full.write_text(json.dumps(rows_all))
    res = tmp_path / "res.json"
    assert json.loads(run_cli("score", "--runs", str(full), "--out", str(res))) == json.loads(res.read_text())["verdicts"]
