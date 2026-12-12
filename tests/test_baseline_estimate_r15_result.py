"""The committed round 15 result: pinned numbers, re-computation from the stored rows, the post hoc analysis, privacy, report."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r15 as m
from bench.optimizer_lab import baseline_estimate_r15_posthoc as post
from bench.optimizer_lab import baseline_estimate_r15_report as rep

ROOT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results"
RESULT = ROOT / "baseline-estimate-r15.json"
POSTHOC = ROOT / "baseline-estimate-r15-posthoc.json"
RUNS = ROOT / "baseline-estimate-r15-runs.json"
A_RUNS = ROOT / "baseline-estimate-r13-runs.json"


@pytest.fixture(scope="module")
def res():
    return json.loads(RESULT.read_text())


@pytest.fixture(scope="module")
def payload():
    return json.loads(RUNS.read_text())


@pytest.fixture(scope="module")
def a_rows():
    return json.loads(A_RUNS.read_text())["rows"]


def test_the_score_is_reproduced_from_the_stored_rows(res, payload, a_rows):
    again = json.loads(json.dumps(m.score(payload, a_rows), sort_keys=True))
    assert again == res


def test_the_rows_are_the_registered_design(payload):
    rows = payload["rows"]
    assert len(rows) == 120 and sum(r["kind"] == "fresh" for r in rows) == 96 and sum(r["kind"] == "grouped" for r in rows) == 24
    assert {r["session"] for r in rows if r["kind"] == "grouped"} == {"b1r", "b2r", "b3r", "b4r"}
    assert sum(r["accepted"] for r in rows if r["kind"] == "grouped") == 24 and sum(r["continues"] for r in rows if r["kind"] == "grouped") == 0
    # every later task made three calls; the first tasks made 5, 5, 5 and 4
    assert {r["k"] for r in rows if r["kind"] == "grouped" and r["pos"] >= 2} == {3}
    assert sorted(r["k"] for r in rows if r["kind"] == "grouped" and r["pos"] == 1) == [4, 5, 5, 5]


def test_registered_verdicts_and_launch_check(res):
    assert res["verdicts"] == {"E9": "SUPPORTED", "E9a": "NOT SUPPORTED", "E8": "NOT SUPPORTED", "E2": "NOT SUPPORTED"}
    assert res["primary"].startswith("E9") and res["n_cases"] == 20
    m0 = res["m0"]
    assert m0["all_ok"] and m0["cache_miss_calls"] == 0 and m0["gap_max"] <= 1000
    assert m0["launch_deviation_max"]["ctx1"] < 0.01 and m0["launch_deviation_max"]["cw1"] < 0.02 and m0["launch_deviation_max"]["ctx2"] < 0.025
    j = res["judged"]["E9"]
    assert all(j[g] for g in ("G0", "G1", "G2", "G3")) and all(v["ok"] for v in j["G4"].values()) and all(v["ok"] for v in j["G5"].values())
    # the false-savings gate passed by not applying: fewer than 5 cases with a true saving below 15%
    assert j["G4"]["total"]["testable"] is False and j["G4"]["total"]["n_below_15"] == 2 and j["G4"]["total"]["n_false"] == 2
    assert j["G4"]["usd"]["n_below_15"] == 0 and j["near_zero"]["n"] == 0
    for e in ("E9a", "E8", "E2"):
        assert not res["judged"][e]["G1"] and not res["judged"][e]["G3"]


def test_pinned_task_level_numbers(res):
    t = res["task_level"]
    exp = {"unc": (0.0099, 0.0378), "usd": (0.0281, 0.0544), "cr": (0.0695, 0.1649), "total": (0.0603, 0.1480)}
    for q, (med, p90) in exp.items():
        assert (t[q]["E9"]["median"], t[q]["E9"]["p90"]) == pytest.approx((med, p90), abs=6e-4), q
        assert t[q]["E9"]["verdict"] == "SUPPORTED"
        assert t[q]["E9"]["median"] <= t[q]["limit_median"] and t[q]["E9"]["p90"] <= t[q]["limit_p90"]
    assert t["out"]["E9"]["verdict"] == "NOT INFORMATIVE" and t["out"]["E0"]["median"] < t["out"]["limit_median"]
    assert (t["total"]["E9a"]["median"], t["total"]["E9a"]["p90"]) == pytest.approx((0.1221, 0.2665), abs=6e-4)
    assert (t["total"]["E8"]["median"], t["total"]["E8"]["p90"]) == pytest.approx((0.1370, 0.2353), abs=6e-4)
    assert (t["total"]["E2"]["median"], t["cr"]["E2"]["median"]) == pytest.approx((0.3330, 0.3595), abs=6e-4)
    assert (t["total"]["E3"]["median"], t["total"]["E3"]["p90"]) == pytest.approx((0.0744, 0.2114), abs=6e-4)
    assert t["unc"]["E3"]["verdict"] == "NOT SUPPORTED" and t["usd"]["E3"]["verdict"] == "NOT SUPPORTED"
    # E9 beats the plain whole-session ratio on all four gated quantities, narrowly on cache reads and total tokens
    assert all(t[q]["E9"]["median"] < t[q]["E3"]["median"] for q in ("unc", "cr", "total", "usd"))
    assert 0.005 < t["total"]["E3"]["median"] - t["total"]["E9"]["median"] < 0.02
    # uncached and output do not depend on the call count: identical in E2, E8, E9 and E9a
    assert len({t["unc"][e]["median"] for e in ("E2", "E8", "E9", "E9a")}) == 1


def test_pinned_session_level_numbers(res):
    s = res["session_level"]
    assert (s["total"]["E9"]["median"], s["total"]["E9"]["max"]) == pytest.approx((0.0355, 0.0839), abs=6e-4)
    assert [round(x, 3) for x in s["total"]["E9"]["signed"]] == [0.042, 0.084, -0.029, 0.003]
    assert (s["usd"]["E9"]["median"], s["usd"]["E9"]["max"]) == pytest.approx((0.0205, 0.1073), abs=6e-4)
    assert s["total"]["E9"]["gate_passes"] and s["usd"]["E9"]["verdict"] == "SUPPORTED"
    assert not s["total"]["E9a"]["gate_passes"] and not s["total"]["E8"]["gate_passes"] and not s["total"]["E2"]["gate_passes"]
    assert (s["total"]["E9a"]["median"], s["total"]["E9a"]["max"]) == pytest.approx((0.1188, 0.1870), abs=6e-4)
    assert (s["total"]["E8"]["median"], s["total"]["E8"]["max"]) == pytest.approx((0.1017, 0.1444), abs=6e-4)
    assert res["judged"]["E9"]["G5"]["total"]["share"] == 1.0 and res["judged"]["E9"]["G5"]["usd"]["share"] == 0.95


def test_the_call_count_facts_behind_the_pass(res):
    d = res["descriptive"]
    assert d["calls_per_task"]["fresh"] == pytest.approx(4.448, abs=5e-4)
    assert d["call_ratio"]["pooled"]["ratio"] == pytest.approx(0.670, abs=5e-4)
    assert d["first_task_calls"]["K"] == 4.5 and d["first_task_calls"]["mean"] == pytest.approx(4.75)
    # K is within 2% of the fresh mean, which is the whole result
    assert abs(m.K_HISTORY / d["calls_per_task"]["fresh"] - 1) < 0.02
    assert sum(d["session_usd"].values()) == pytest.approx(3.04, abs=0.01)
    c = d["same_call_count"]
    assert c["cases_scored"] == 3 and c["by_calls"] == {"3": 20} and c["total"]["median"] < 0.02


def test_development_on_batch_a(res):
    a = res["development_batch_a"]["E9_leave_one_session_out"]
    assert (a["task_level"]["total"]["median"], a["task_level"]["total"]["p90"]) == pytest.approx((0.0772, 0.1807), abs=5e-4)
    assert (a["session_level"]["total"]["median"], a["session_level"]["total"]["max"]) == pytest.approx((0.0173, 0.0381), abs=5e-4)


def test_the_post_hoc_analysis_is_reproduced_and_matches_its_story(payload, a_rows):
    stored = json.loads(POSTHOC.read_text())
    assert post.analyse(payload["rows"], a_rows) == stored
    assert "post hoc" in stored["status"] and "verdict" not in json.dumps({k: v for k, v in stored.items() if k != "status"})
    g = stored["grid"]
    # inside the window the medians pass; outside it they do not
    for k in ("4.25", "4.5", "4.75"):
        assert post.passes(g[k]["B"]) and post.passes(g[k]["A"]), k
    for k in ("4", "5"):
        assert not post.passes(g[k]["B"]) and not post.passes(g[k]["A"]), k
    assert stored["fresh_mean_calls"] == pytest.approx(4.448, abs=5e-4)
    assert stored["first_task_calls_all_sessions"] == [4, 5, 4, 5, 5, 5, 5, 4]
    s = stored["subsets"]
    assert s["1"]["share_passing_limits_on_both_batches"] == 0.0 and s["8"]["share_passing_limits_on_both_batches"] == 1.0
    assert [s[str(i)]["n_subsets"] for i in range(1, 9)] == [8, 28, 56, 70, 56, 28, 8, 1]
    assert s["4"]["share_passing_limits_on_both_batches"] > 0.9 and s["6"]["share_passing_limits_on_both_batches"] < 0.5


FORBIDDEN = [r"/tmp", r"/home", r"/root", r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}", r"agent-[0-9a-f]{8}", r"[\w.+-]+@[\w-]+\.[a-z]{2,}", r"https?://",
             r"session_[A-Za-z0-9]{6,}"]


def test_privacy_of_the_result_the_rows_and_the_report(res):
    text = RESULT.read_text() + POSTHOC.read_text() + RUNS.read_text() + "\n".join(f(res) for f in (rep.r1, rep.r2, rep.r3, rep.r4, rep.r5))
    for pat in FORBIDDEN:
        assert not re.search(pat, text), pat


def test_the_report_renders_every_table(res):
    for f, head in ((rep.r1, "R15-1"), (rep.r2, "R15-2"), (rep.r3, "R15-3"), (rep.r4, "R15-4"), (rep.r5, "R15-5")):
        out = f(res)
        assert out.startswith(head) and "|---|" in out
    r4 = rep.r4(res)
    assert "| E9 | SUPPORTED |" in r4 and "not testable" in r4
    assert [l.split("|")[2].strip() for l in r4.splitlines() if l.startswith("| E")] == ["SUPPORTED", "NOT SUPPORTED", "NOT SUPPORTED", "NOT SUPPORTED"]
