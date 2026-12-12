"""The committed round 14 result: pinned numbers, re-computation of the batch-A parts from the stored rows, privacy, report."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r14 as m
from bench.optimizer_lab import baseline_estimate_r14_report as rep

ROOT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results"
RESULT = ROOT / "baseline-estimate-r14.json"
RUNS = ROOT / "baseline-estimate-r13-runs.json"


@pytest.fixture(scope="module")
def res():
    return json.loads(RESULT.read_text())


@pytest.fixture(scope="module")
def runs():
    return json.loads(RUNS.read_text())["rows"]


def test_this_is_a_development_result_without_a_verdict(res):
    assert res["label"] == "baseline-estimate-r14" and "no gate" in res["status"] and "exposed" in res["status"]
    assert set(res) == {"label", "status", "call_ratio", "scores", "same_call_count"}
    assert not any("verdict" in json.dumps(v) for k, v in res.items() if k != "status")


def test_the_batch_a_parts_are_reproduced_from_the_stored_rows(res, runs):
    assert res["call_ratio"]["batch_a"] == m.batch_ratio(runs)
    assert res["scores"] == m.dev_scores(runs)
    assert res["same_call_count"] == m.same_call_count(runs)


def test_pinned_call_ratios(res):
    a, mp, b = res["call_ratio"]["arsentev"], res["call_ratio"]["mpeker"], res["call_ratio"]["batch_a"]
    assert a["pooled"] == pytest.approx(0.6911, abs=5e-4)
    assert a["pooled_ci95"] == pytest.approx([0.6208, 0.7642], abs=5e-4)
    assert a["calls_per_run"]["1"] == pytest.approx(94.0, abs=0.05) and a["calls_per_run"]["12"] == pytest.approx(63.0, abs=0.05)
    assert [round(a["per_p"][p], 3) for p in ("2", "3", "4", "6", "12")] == [0.794, 0.641, 0.674, 0.706, 0.64]
    assert mp["ratio"] == pytest.approx(0.856, abs=5e-4) and (mp["sessions"], mp["tasks_later"]) == (5, 25)
    assert b["pooled"]["ratio"] == pytest.approx(0.775, abs=5e-4) and b["pooled"]["n"] == 20
    assert sorted(round(v["ratio"], 2) for v in b["by_session"].values()) == [0.66, 0.68, 0.86, 0.91]
    assert [round(b["by_position"][p]["ratio"], 2) for p in ("2", "3", "4", "5", "6")] == [0.81, 0.81, 0.80, 0.74, 0.71]
    assert b["fresh_k_mean"] == pytest.approx(4.448, abs=5e-4)
    ke = res["call_ratio"]["kenseii"]
    assert ke["ratio"] == pytest.approx(0.909, abs=1e-3) and (ke["n_clear"], ke["n_continue"]) == (27, 27)
    assert min(ke["by_cell"].values()) == pytest.approx(0.462, abs=1e-3) and max(ke["by_cell"].values()) == pytest.approx(1.889, abs=1e-3)


def test_the_call_ratio_is_below_one_in_every_dataset_and_session_lengths_agree(res):
    a = res["call_ratio"]["arsentev"]
    assert all(v < 1 for v in a["per_p"].values()) and a["pooled_ci95"][1] < 1
    assert res["call_ratio"]["mpeker"]["ratio"] < 1 and res["call_ratio"]["batch_a"]["pooled"]["ratio"] < 1
    assert res["call_ratio"]["kenseii"]["ratio"] < 1                   # but single cells go from 0.46 to 1.89
    lo = min(v[0] for p, v in a["per_p_ci95"].items())
    hi = max(v[1] for p, v in a["per_p_ci95"].items())
    assert lo > 0.5 and hi < 1.0          # the per-length intervals overlap around 0.65 to 0.75


def test_pinned_task_and_session_scores(res):
    t, s = res["scores"]["task_level"], res["scores"]["session_level"]
    assert (t["E2"]["total"]["median"], t["E2"]["total"]["p90"]) == pytest.approx((0.2538, 0.3755), abs=5e-4)
    assert (t["E8@0.775"]["total"]["median"], t["E8@0.775"]["total"]["p90"]) == pytest.approx((0.1433, 0.2768), abs=5e-4)
    assert (t["E8@0.775"]["cr"]["median"], t["E8@0.775"]["cr"]["p90"]) == pytest.approx((0.1344, 0.3061), abs=5e-4)
    assert (t["E7c"]["total"]["median"], t["E7c"]["total"]["p90"]) == pytest.approx((0.0626, 0.1339), abs=5e-4)
    assert (s["E2"]["total"]["median"], s["E2"]["total"]["max"]) == pytest.approx((0.188, 0.302), abs=5e-4)
    assert (s["E8@0.775"]["total"]["median"], s["E8@0.775"]["total"]["max"]) == pytest.approx((0.1177, 0.1404), abs=5e-4)
    assert [round(x, 3) for x in s["E8@0.775"]["total"]["signed"]] == [0.136, 0.084, -0.140, -0.099]
    assert s["E7c"]["total"]["max"] < 0.05
    # uncached is the same in every estimator (E8 only changes the cache read)
    assert len({round(t[e]["unc"]["median"], 9) for e in t}) == 1
    # no estimator that takes the call count from the grouped run alone (E2, E8 at ratio 1) comes within the 10% median limit
    assert t["E2"]["total"]["median"] > 0.10 and t["E8@1"]["total"]["median"] > 0.10
    # a median above the 10% limit at task level for every product-feasible estimator
    assert all(t[e]["total"]["median"] > 0.10 for e in t if e != "E7c")


def test_the_replay_with_the_same_call_count_is_close(res):
    c = res["same_call_count"]
    assert c["cases_scored"] == 10 and c["cases_without_match"] == 10 and c["by_calls"] == {"3": 12, "4": 8}
    assert c["total"]["median"] == pytest.approx(0.0157, abs=5e-4) and c["total"]["p90"] < 0.03
    assert c["cr"]["median"] == pytest.approx(0.0156, abs=5e-4) and c["usd"]["p90"] < 0.05


FORBIDDEN = [r"/tmp", r"/home", r"/root", r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}", r"agent-[0-9a-f]{8}", r"[\w.+-]+@[\w-]+\.[a-z]{2,}", r"https?://"]


def test_privacy_of_the_result_and_the_report(res):
    text = RESULT.read_text() + rep.r1(res) + rep.r2(res) + rep.r3(res) + rep.r4(res)
    for pat in FORBIDDEN:
        assert not re.search(pat, text), pat


def test_the_report_renders_every_table(res):
    for f, head in ((rep.r1, "R14-1"), (rep.r2, "R14-2"), (rep.r3, "R14-3"), (rep.r4, "R14-4")):
        out = f(res)
        assert out.startswith(head) and "|---|" in out
    r1 = rep.r1(res).splitlines()
    ps = [l for l in r1 if l.startswith("| arsentev, ") and "tasks per session" in l]
    assert [int(re.search(r"(\d+) tasks", l).group(1)) for l in ps] == [2, 3, 4, 6, 12]
