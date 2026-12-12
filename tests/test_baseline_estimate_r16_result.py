"""The committed round 16 result: pinned numbers, re-computation from the stored rows, privacy, report."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r16 as m
from bench.optimizer_lab import baseline_estimate_r16_posthoc as post
from bench.optimizer_lab import baseline_estimate_r16_report as rep

ROOT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results"
RESULT = ROOT / "baseline-estimate-r16.json"
RUNS = ROOT / "baseline-estimate-r16-runs.json"
B_RUNS = ROOT / "baseline-estimate-r15-runs.json"
A_RUNS = ROOT / "baseline-estimate-r13-runs.json"
POSTHOC = ROOT / "baseline-estimate-r16-posthoc.json"


@pytest.fixture(scope="module")
def res():
    return json.loads(RESULT.read_text())


@pytest.fixture(scope="module")
def payload():
    return json.loads(RUNS.read_text())


@pytest.fixture(scope="module")
def b_rows():
    return json.loads(B_RUNS.read_text())["rows"]


def test_the_score_is_reproduced_from_the_stored_rows(res, payload, b_rows):
    again = json.loads(json.dumps(m.score(payload, b_rows), sort_keys=True))
    assert again == res


def test_the_rows_are_the_registered_design(payload):
    rows = payload["rows"]
    grouped = [r for r in rows if r["kind"] == "grouped"]
    assert len(rows) == 120 and sum(r["kind"] == "fresh" for r in rows) == 96 and len(grouped) == 24
    assert {r["session"] for r in grouped} == {"c1", "c2", "c3", "c4"}
    # no session was re-run (no suffix r) and no task needed a continue message
    assert sum(r["accepted"] for r in grouped) == 24 and sum(r["continues"] for r in grouped) == 0
    assert sum(r["misses"] for r in grouped) == 0 and max(r["gap_max"] for r in grouped) <= 4
    assert sorted(r["k"] for r in grouped if r["pos"] == 1) == [3, 4, 4, 4]
    by = {s: [r["k"] for r in sorted(grouped, key=lambda r: r["pos"]) if r["session"] == s] for s in ("c1", "c2", "c3", "c4")}
    assert by == {"c1": [3] * 6, "c2": [4, 3, 3, 3, 3, 3], "c3": [4] * 6, "c4": [4] * 6}
    assert {r["models"][0] for r in rows if r["kind"] == "grouped"} == {"claude-sonnet-5-5"}


def test_registered_verdicts_and_launch_check(res):
    assert res["verdicts"] == {"E9": "SUPPORTED", "E9a": "CANDIDATE", "E8": "CANDIDATE", "E2": "NOT SUPPORTED"}
    assert res["primary"] == "E9" and res["n_cases"] == 20
    assert res["registered"] == {"E8_rho": 0.72, "K_history": 4.625, "addendum": "Q", "first_calls_A_B": [4, 5, 4, 5, 5, 5, 5, 4]}
    m0 = res["m0"]
    assert m0["all_ok"] and m0["cache_miss_calls"] == 0 and m0["gap_max"] <= 1000
    assert m0["launch_deviation_max"]["ctx1"] < 0.01 and m0["launch_deviation_max"]["cw1"] < 0.02 and m0["launch_deviation_max"]["ctx2"] < 0.025
    j = res["judged"]["E9"]
    assert all(j[g] for g in ("G0", "G1", "G2", "G3")) and all(v["ok"] for v in j["G4"].values()) and all(v["ok"] for v in j["G5"].values())
    # the false-savings gate applied this time: ten cases with a true total-token saving below 15%, none printed as 15% or more
    assert j["G4"]["total"]["testable"] is True and j["G4"]["total"]["n_below_15"] == 10 and j["G4"]["total"]["n_false"] == 0
    assert j["G4"]["usd"]["n_below_15"] == 0
    # four cases are within 5% of zero saving on total tokens, and none of them was printed as a 15% saving
    assert j["near_zero"] == {"n": 4, "n_printing_15": 0}
    # E9a fails at the task and session level; E8 additionally prints a false saving in 9 of the 10 cases
    for e in ("E9a", "E8"):
        assert not res["judged"][e]["G1"] and not res["judged"][e]["G3"] and res["judged"][e]["G2"]
    assert res["judged"]["E8"]["G4"]["total"]["n_false"] == 9 and not res["judged"]["E8"]["G4"]["total"]["ok"]
    assert res["judged"]["E8"]["near_zero"] == {"n": 4, "n_printing_15": 4}
    assert not res["judged"]["E2"]["G2"]


def test_pinned_task_level_numbers(res):
    t = res["task_level"]
    exp = {"unc": (0.0163, 0.0324), "usd": (0.0235, 0.0485), "cr": (0.0930, 0.1896), "total": (0.0790, 0.1672)}
    for q, (med, p90) in exp.items():
        assert (t[q]["E9"]["median"], t[q]["E9"]["p90"]) == pytest.approx((med, p90), abs=6e-4), q
        assert t[q]["E9"]["verdict"] == "SUPPORTED"
        assert t[q]["E9"]["median"] <= t[q]["limit_median"] and t[q]["E9"]["p90"] <= t[q]["limit_p90"]
    assert t["out"]["E9"]["verdict"] == "NOT INFORMATIVE" and t["out"]["E0"]["median"] < t["out"]["limit_median"]
    # output tokens are not gated; the 90th percentile of every estimator sits just above the limit this time
    assert t["out"]["E9"]["p90"] == pytest.approx(0.3147, abs=6e-4) and t["out"]["E9"]["p90"] > t["out"]["limit_p90"]
    assert (t["total"]["E9a"]["median"], t["total"]["E9a"]["p90"]) == pytest.approx((0.1605, 0.3504), abs=6e-4)
    assert (t["total"]["E8"]["median"], t["total"]["E8"]["p90"]) == pytest.approx((0.1293, 0.3242), abs=6e-4)
    assert (t["total"]["E2"]["median"], t["cr"]["E2"]["median"]) == pytest.approx((0.2438, 0.2754), abs=6e-4)
    assert (t["total"]["E3"]["median"], t["total"]["E3"]["p90"]) == pytest.approx((0.1790, 0.2950), abs=6e-4)
    assert t["total"]["E3"]["verdict"] == "NOT SUPPORTED" and t["cr"]["E3"]["verdict"] == "NOT SUPPORTED"
    # E9 beats the plain whole-session ratio on all four gated quantities
    assert all(t[q]["E9"]["median"] < t[q]["E3"]["median"] for q in ("unc", "cr", "total", "usd"))
    # uncached and output do not depend on the call count: identical in E2, E8, E9 and E9a
    assert len({t["unc"][e]["median"] for e in ("E2", "E8", "E9", "E9a")}) == 1
    # the fresh arm's own noise (A/A) is 8.5% median on total tokens; E9's error is of the same size
    assert t["total"]["aa_median"] == pytest.approx(0.0853, abs=6e-4) and t["total"]["E9"]["median"] < t["total"]["aa_median"] + 0.01


def test_pinned_session_level_numbers(res):
    s = res["session_level"]
    assert (s["total"]["E9"]["median"], s["total"]["E9"]["max"]) == pytest.approx((0.0375, 0.0754), abs=6e-4)
    assert [round(x, 3) for x in s["total"]["E9"]["signed"]] == [-0.045, 0.028, 0.075, -0.030]
    assert (s["usd"]["E9"]["median"], s["usd"]["E9"]["max"]) == pytest.approx((0.0232, 0.1177), abs=6e-4)
    assert s["total"]["E9"]["gate_passes"] and s["usd"]["E9"]["verdict"] == "SUPPORTED"
    for e in ("E9a", "E8", "E2", "E3"):
        assert not s["total"][e]["gate_passes"], e
    assert (s["total"]["E9a"]["median"], s["total"]["E9a"]["max"]) == pytest.approx((0.1213, 0.3537), abs=6e-4)
    assert (s["total"]["E8"]["median"], s["total"]["E8"]["max"]) == pytest.approx((0.1380, 0.2677), abs=6e-4)
    assert res["judged"]["E9"]["G5"]["total"]["share"] == 1.0 and res["judged"]["E9"]["G5"]["usd"]["share"] == 1.0
    assert res["judged"]["E9a"]["G5"]["total"]["share"] == 0.7


def test_the_call_count_facts_behind_the_pass(res):
    d = res["descriptive"]
    assert d["calls_per_task"]["fresh"] == pytest.approx(4.448, abs=5e-4) and d["calls_per_task"]["grouped"] == pytest.approx(3.542, abs=5e-4)
    # the later tasks did vary this time: 3 calls in c1 and c2, 4 in c3 and c4
    assert d["call_ratio"]["pooled"]["ratio"] == pytest.approx(0.784, abs=5e-4)
    assert {k: round(v["ratio"], 2) for k, v in d["call_ratio"]["by_session"].items()} == {"c1": 0.67, "c2": 0.67, "c3": 0.96, "c4": 0.85}
    assert d["first_task_calls"]["K"] == 4.625 and d["first_task_calls"]["sessions"] == {"c1": 3, "c2": 4, "c3": 4, "c4": 4}
    assert abs(m.K_HISTORY / d["calls_per_task"]["fresh"] - 1) < 0.05
    assert sum(d["session_usd"].values()) == pytest.approx(3.08, abs=0.01)
    c = d["same_call_count"]
    assert c["cases_scored"] == 11 and c["by_calls"] == {"3": 10, "4": 10} and c["total"]["median"] < 0.02 and c["total"]["p90"] < 0.03
    # true savings: large on uncached tokens and dollars, small on total tokens, negative in one session
    assert d["saving_all"]["total"] == pytest.approx(0.118, abs=2e-3) and d["saving_all"]["usd"] == pytest.approx(0.577, abs=2e-3)
    assert d["by_session"]["session=c3"]["total"] < 0 < d["by_session"]["session=c4"]["total"] < 0.05


def test_reporting_only_sections(res):
    d = res["descriptive"]
    ks = d["k_sensitivity"]
    assert ks["4.625"]["task_total_median"] == pytest.approx(0.0790, abs=6e-4)
    assert [round(ks[k]["task_total_median"], 3) for k in ("4.25", "4.5", "4.625", "4.75")] == [0.070, 0.061, 0.079, 0.101]
    # at the edge of the window the median limit is crossed: 4.75 is 6.8% above the fresh mean
    assert ks["4.75"]["task_total_median"] > 0.10 >= ks["4.625"]["task_total_median"]
    pb = d["pooled_B_C"]
    assert pb["cases"] == 40
    # pooled over batches B and C the false-saving share of E9 is above the 10% rule: two cases in 12 (both from batch B)
    assert (pb["by_estimator"]["E9"]["total"]["n_false"], pb["by_estimator"]["E9"]["total"]["n_below_15"]) == (2, 12)
    assert pb["by_estimator"]["E9"]["total"]["ok"] is False and pb["by_estimator"]["E2"]["total"]["n_false"] == 0
    assert (pb["by_estimator"]["E8"]["total"]["n_false"], pb["by_estimator"]["E8"]["total"]["n_below_15"]) == (9, 12)
    assert d["batch_B_at_this_level"]["task_total_median"] == pytest.approx(0.0905, abs=6e-4)


def test_the_post_hoc_analysis_is_reproduced_and_says_what_the_findings_say(payload, b_rows):
    a_rows = json.loads(A_RUNS.read_text())["rows"]
    stored = json.loads(POSTHOC.read_text())
    assert post.analyse(payload["rows"], b_rows, a_rows) == stored
    assert "post hoc" in stored["status"] and "verdict" not in json.dumps({k: v for k, v in stored.items() if k != "status"})
    f = stored["first_task_calls_by_batch"]
    assert f == {"A": [4, 5, 4, 5], "B": [5, 5, 5, 4], "C": [3, 4, 4, 4]}
    assert stored["first_task_calls_mean"] == pytest.approx(4.3333, abs=1e-3) and stored["first_task_calls_sd"] == pytest.approx(0.6513, abs=1e-3)
    assert stored["batch_mean_vs_fresh"] == {"A": pytest.approx(0.0117, abs=1e-3), "B": pytest.approx(0.0679, abs=1e-3), "C": pytest.approx(-0.1569, abs=1e-3)}
    # the later tasks of a session made the same number of calls in every session of B and C (the call term of E9 was zero there)
    assert not any(v["varies"] for b in ("B", "C") for v in stored["later_call_spread"][b].values())
    assert [s for s, v in stored["later_call_spread"]["A"].items() if v["varies"]] == ["s2"]
    w = stored["window"]
    assert (w["lowest"], w["highest"]) == (4.15, 4.85) and w["has_holes"] and 4.6 in w["passing_levels"] and 4.65 in w["passing_levels"] and 4.0 not in w["passing_levels"] and 5.0 not in w["passing_levels"]
    s = stored["subsets"]
    assert [s[str(i)]["n_subsets"] for i in (1, 2, 12)] == [12, 66, 1] and s["1"]["share_passing_independent_draws"] == 0.0
    assert s["5"]["share_passing_independent_draws"] == pytest.approx(0.79, abs=0.01) and s["12"]["share_passing_independent_draws"] == pytest.approx(0.83, abs=0.01)
    assert max(v["share_passing_independent_draws"] for v in s.values()) < 0.9
    ss = stored["savings_by_session"]
    assert ss["B_at_4.5"]["total"]["n_below_15"] == 0 and (ss["C_at_4.625"]["total"]["n_below_15"], ss["C_at_4.625"]["total"]["n_false"]) == (2, 0)
    assert ss["C_at_4.625"]["total"]["sessions"]["c3"]["true_saving"] < 0 and ss["C_at_4.625"]["total"]["sessions"]["c3"]["printed_saving"] < 0.05
    assert all(abs(c["printed_saving"] - c["true_saving"]) < 0.11 for b in ss.values() for q in b.values() for c in q["sessions"].values())


FORBIDDEN = [r"/tmp", r"/home", r"/root", r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}", r"agent-[0-9a-f]{8}", r"[\w.+-]+@[\w-]+\.[a-z]{2,}", r"https?://",
             r"session_[A-Za-z0-9]{6,}"]


def test_privacy_of_the_result_the_rows_and_the_report(res):
    text = RESULT.read_text() + POSTHOC.read_text() + RUNS.read_text() + "\n".join(f(res) for f in (rep.r1, rep.r2, rep.r3, rep.r4, rep.r5, rep.r6))
    for pat in FORBIDDEN:
        assert not re.search(pat, text), pat


def test_the_report_renders_every_table(res):
    for f, head in ((rep.r1, "R16-1"), (rep.r2, "R16-2"), (rep.r3, "R16-3"), (rep.r4, "R16-4"), (rep.r5, "R16-5"), (rep.r6, "R16-6")):
        out = f(res)
        assert out.startswith(head) and "|---|" in out
    r4 = rep.r4(res)
    assert "| E9 | SUPPORTED |" in r4 and "not testable" not in r4
    assert [l.split("|")[2].strip() for l in r4.splitlines() if l.startswith("| E")] == ["SUPPORTED", "CANDIDATE", "CANDIDATE", "NOT SUPPORTED"]
    assert "| 2 of 12 | 17% |" in rep.r6(res)
