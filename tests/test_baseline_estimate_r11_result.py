"""The committed round 11 result: gates recomputed from the stored numbers, privacy, report."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r11 as r11
from bench.optimizer_lab import baseline_estimate_r11_report as rep

RESULT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "baseline-estimate-r11.json"


@pytest.fixture(scope="module")
def res():
    return json.loads(RESULT.read_text())


def test_design_and_integrity(res):
    assert res["data"] == {"d1_runs": 36, "d2_runs": 35}
    assert res["l0"]["all_ok"] and len(res["l0"]["per_policy"]) == 6
    for v in res["l0"]["per_policy"].values():
        assert abs(v["computed"] - v["card"]) <= r11.L0_TOL


def test_l1_verdicts_follow_from_the_stored_numbers(res):
    d1, v = res["l1"]["d1"], res["l1"]["verdict"]
    assert v == r11.l1_verdict(d1)
    assert v["L1a"] == "SUPPORTED" and v["L1b"] == "SUPPORTED"
    assert d1["usd"]["pairs"] == 90 and d1["usd"]["ordered_pairs"] == 180
    assert res["l1"]["d2"]["usd"]["pairs"] == 70


def test_l3_verdicts_follow_from_the_stored_numbers(res):
    want = {"usd": "SUPPORTED", "unc": "SUPPORTED", "total": "NOT SUPPORTED", "cr": "NOT SUPPORTED",
            "out": "NOT INFORMATIVE"}
    for q, v in res["l3"].items():
        lm, lp = r11.L3_LIMITS[q]
        assert (v["limit_median"], v["limit_p90"]) == (lm, lp)
        inf, ok, verdict = r11.gate_l3(v["estimator"], v["placebo_kappa_1"], lm, lp)
        assert (v["placebo_informative"], v["gate_passes"], v["verdict"]) == (inf, ok, verdict)
        assert v["verdict"] == want[q]
        assert v["estimator"]["n"] == 300


def test_l4_and_the_overall_verdict_follow_from_the_stored_numbers(res):
    l4 = res["l4"]
    inf, ok, verdict = r11.gate_l4(l4["unc"]["estimator"], l4["unc"]["placebo_no_launch"])
    assert (l4["placebo_informative"], l4["gate_passes"], l4["verdict"]) == (inf, ok, verdict)
    assert l4["verdict"] == "SUPPORTED" and l4["unc"]["estimator"]["n"] == 30
    assert res["verdict"] == r11.overall(res["l3"], l4) == "CANDIDATE"
    slopes = list(l4["unc"]["slope_by_leave_out"].values())
    assert 14000 < min(slopes) and max(slopes) < 17000          # the launch size is stable across leave-outs


def test_l2_signs_agree_with_the_ratio_ranges(res):
    for g, cell in res["l2"].items():
        for q in r11.D1_QUANTITIES:
            c = cell[q]
            assert c["saving"] == pytest.approx(1 - c["ratio"], abs=1e-5)
            assert c["saving_lo"] <= c["saving"] <= c["saving_hi"]
        assert cell["sign_total_vs_usd_differ"] == (cell["total"]["saving"] * cell["usd"]["saving"] < 0)
    assert res["l2"]["12"]["sign_total_vs_usd_differ"] and res["l2"]["12"]["usd"]["saving_lo"] > 0


def test_no_private_text_in_the_result(res):
    text = RESULT.read_text()
    assert not re.search(r"/home/|/root/|/tmp/|@|session_|sk-ant|Bearer", text)
    assert "run_id" not in text


def test_the_report_prints_from_the_committed_result(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["x", str(RESULT)])
    rep.main()
    out = capsys.readouterr().out
    for tag in ("R11-1", "R11-2", "R11-3", "R11-4", "R11-5", "CANDIDATE"):
        assert tag in out
