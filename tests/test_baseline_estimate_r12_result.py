"""The committed round 12 result: gates recomputed from the stored numbers, privacy, report."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r11 as r11
from bench.optimizer_lab import baseline_estimate_r12 as m
from bench.optimizer_lab import baseline_estimate_r12_report as rep

RESULT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "baseline-estimate-r12.json"


@pytest.fixture(scope="module")
def res():
    return json.loads(RESULT.read_text())


def test_design_and_integrity(res):
    assert res["addendum"] == "M"
    assert res["d3"]["m0"]["all_ok"] and res["d3"]["m0"]["n_fresh"] == 30 and res["d3"]["m0"]["n_long"] == 30
    assert res["d4"]["m0"]["all_ok"] and (res["d4"]["m0"]["n_clear"], res["d4"]["m0"]["n_continue"]) == (27, 27)
    assert res["d3"]["m0"]["cost_identity_max_rel"] <= m.M0_COST_D3
    assert res["d4"]["m0"]["cost_identity_max_rel"] <= m.M0_COST_D4
    assert res["d3"]["n_predictions"] == 30 and res["d4"]["n_predictions"] == 27


@pytest.mark.parametrize("key", ["d3", "d4"])
def test_gate_verdicts_follow_from_the_stored_numbers(res, key):
    ev = res[key]["evaluation"]
    for q, cell in ev.items():
        lm, lp = m.LIMITS[q]
        assert cell["limit_median"] == pytest.approx(max(lm, cell["aa_median"]), abs=1e-5)
        assert cell["limit_p90"] == pytest.approx(max(lp, cell["aa_p90"]), abs=1e-5)
        for est in m.ESTIMATORS:
            inf, ok, verdict = r11.gate_l3(cell[est], cell["E0"], cell["limit_median"], cell["limit_p90"])
            assert (cell[est]["placebo_informative"], cell[est]["gate_passes"], cell[est]["verdict"]) == (inf, ok, verdict)


def test_pinned_verdicts(res):
    want = {
        "d3": {"cr": "NOT SUPPORTED", "total": "NOT SUPPORTED", "usd": "NOT SUPPORTED",
               "unc": "NOT SUPPORTED", "out": "NOT SUPPORTED"},
        "d4": {"cr": "NOT SUPPORTED", "total": "NOT SUPPORTED", "usd": "SUPPORTED",
               "unc": "NOT INFORMATIVE", "out": "NOT SUPPORTED"},
    }
    for key, per in want.items():
        for q, v in per.items():
            assert res[key]["evaluation"][q]["E2"]["verdict"] == v, (key, q)
    assert res["d3"]["session"]["total"]["verdict"] == "SUPPORTED"
    assert res["d3"]["session"]["usd"]["verdict"] == "NOT INFORMATIVE"


def test_judgement_and_overall_follow_from_the_stored_numbers(res):
    for key in ("d3", "d4"):
        ev, j = res[key]["evaluation"], res[key]["judgement"]
        assert j["G1"] == all(ev[q]["E2"]["verdict"] == "SUPPORTED" for q in m.GATED)
        assert j["G2"] == all(ev[q]["E2"]["median"] <= ev[q]["E3"]["median"] for q in m.GATED)
        for q in ("total", "usd"):
            g4 = j["G4"][q]
            assert g4["ok"] == ((not g4["testable"]) or g4["share"] <= m.FALSE_MAX)
            assert j["G5"][q]["ok"] == (j["G5"][q]["share"] >= m.COVER_MIN)
            assert j["G5"][q]["width"] == pytest.approx(2 * ev[q]["limit_p90"], abs=1e-5)
        assert res[key]["verdict"] == j["verdict"] == "NOT SUPPORTED"
    assert res["d3"]["judgement"]["G3"] is False
    assert res["d4"]["judgement"]["G3"] is None
    assert res["verdict"] == m.overall(res["d3"]["verdict"], res["d4"]["verdict"]) == "NOT SUPPORTED"


def test_session_level_numbers_are_consistent(res):
    for q, c in res["d3"]["session"].items():
        lm, lp = m.LIMITS[q]
        assert c["n"] == 5 and len(c["E2_signed"]) == 5
        assert c["limit_median"] == pytest.approx(max(lm, c["aa_median"]), abs=1e-5)
        assert c["limit_max"] == pytest.approx(max(lp, c["aa_max"]), abs=1e-5)
        assert c["E2"]["p90"] == pytest.approx(max(abs(x) for x in c["E2_signed"]), abs=1e-5)
        inf, ok, verdict = r11.gate_l3(c["E2"], c["E0"], c["limit_median"], c["limit_max"])
        assert (c["placebo_informative"], c["gate_passes"], c["verdict"]) == (inf, ok, verdict)


def test_the_total_token_saving_has_the_opposite_sign_to_the_uncached_saving(res):
    d = res["d3"]["descriptive"]["all"]
    assert d["total"] < 0 < d["unc"] and d["cr"] < 0          # more reads, fewer uncached tokens
    for cell in res["d4"]["descriptive"].values():
        assert cell["total"] < 0                                # a continued session reads more than a fresh one


def test_no_private_text_in_the_result():
    text = RESULT.read_text()
    assert not re.search(r"/home/|/root/|/tmp/|@|session_|sk-ant|Bearer", text)
    assert "run_id" not in text and "answer" not in text


def test_the_report_prints_from_the_committed_result(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["x", str(RESULT)])
    rep.main()
    out = capsys.readouterr().out
    for tag in ("R12-1", "R12-2", "R12-3", "R12-4", "R12-5", "NOT SUPPORTED"):
        assert tag in out
