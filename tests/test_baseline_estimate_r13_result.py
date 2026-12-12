"""The committed round 13 result: gates recomputed from the stored numbers, design integrity, privacy, report."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r11 as r11
from bench.optimizer_lab import baseline_estimate_r13 as m
from bench.optimizer_lab import baseline_estimate_r13_report as rep

ROOT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results"
RESULT = ROOT / "baseline-estimate-r13.json"
RUNS = ROOT / "baseline-estimate-r13-runs.json"


@pytest.fixture(scope="module")
def res():
    return json.loads(RESULT.read_text())


@pytest.fixture(scope="module")
def runs():
    return json.loads(RUNS.read_text())["rows"]


def test_design_and_integrity(res, runs):
    fresh = [r for r in runs if r["kind"] == "fresh"]
    grouped = [r for r in runs if r["kind"] == "grouped"]
    assert (len(fresh), len(grouped)) == (96, 24) and res["n_cases"] == 20
    assert sorted({r["session"] for r in grouped}) == ["s1c", "s2", "s3", "s4"]   # D1 to D3: the scored s1 attempt is the third
    assert all(r["accepted"] and r["continues"] == 0 for r in grouped)
    assert res["m0"] == m.m0_checks(runs) and res["m0"]["all_ok"]
    assert res["m0"]["launch_deviation_max"]["ctx1"] <= m.CTX1_TOL
    assert res["m0"]["launch_deviation_max"]["cw1"] <= m.CW1_TOL
    assert res["m0"]["launch_deviation_max"]["ctx2"] <= m.CTX2_TOL
    assert res["m0"]["cache_miss_calls"] == 0 and res["m0"]["gap_max"] <= m.GAP_TOL


def test_the_result_is_reproduced_by_scoring_the_stored_rows(res, runs):
    again = m.score({"label": res["label"], "rows": runs})
    assert again == res


def test_gate_verdicts_follow_from_the_stored_numbers(res):
    for q, cell in res["task_level"].items():
        lm, lp = m.LIMITS[q]
        assert cell["limit_median"] == pytest.approx(max(lm, cell["aa_median"]), abs=1e-5)
        assert cell["limit_p90"] == pytest.approx(max(lp, cell["aa_p90"]), abs=1e-5)
        for est in m.ESTIMATORS:
            inf, ok, verdict = r11.gate_l3(cell[est], cell["E0"], cell["limit_median"], cell["limit_p90"])
            assert (cell[est]["placebo_informative"], cell[est]["gate_passes"], cell[est]["verdict"]) == (inf, ok, verdict)


def test_pinned_verdicts(res):
    assert res["verdicts"] == {"E2": "NOT SUPPORTED", "E5": "NOT SUPPORTED"}
    want = {"unc": "SUPPORTED", "usd": "SUPPORTED", "cr": "NOT SUPPORTED", "total": "NOT SUPPORTED", "out": "NOT INFORMATIVE"}
    for q, v in want.items():
        assert res["task_level"][q]["E2"]["verdict"] == v, q
    assert res["session_level"]["usd"]["verdict"] == "SUPPORTED"
    assert res["session_level"]["total"]["verdict"] == "NOT INFORMATIVE"


def test_judgement_follows_from_the_stored_numbers(res):
    tl = res["task_level"]
    for est in ("E2", "E5"):
        j = res[est]
        assert j["G1"] == (all(tl[q][est]["verdict"] == "SUPPORTED" for q in ("unc", "usd"))
                           and all(tl[q][est]["gate_passes"] for q in ("cr", "total")))
        assert j["G2"] == (all(tl[q][est]["median"] <= tl[q]["E3"]["median"] for q in ("unc", "cr", "total", "usd"))
                           and all(tl[q][est]["median"] <= tl[q]["E1"]["median"] for q in ("unc", "usd")))
        assert j["G3"] == (res["session_level"]["usd"]["verdict"] == "SUPPORTED" and res["session_level"]["total"]["gate_passes"])
        for q in ("total", "usd"):
            assert j["G4"][q]["ok"] == ((not j["G4"][q]["testable"]) or j["G4"][q]["share"] <= m.FALSE_MAX)
            assert j["G5"][q]["ok"] == (j["G5"][q]["share"] >= m.COVER_MIN)
            assert j["G5"][q]["width"] == pytest.approx(2 * tl[q]["limit_p90"], abs=1e-5)
        assert j["verdict"] == res["verdicts"][est] == "NOT SUPPORTED"
    # where it failed: E3 beats E2 on cache reads and total tokens, the totals session test is uninformative,
    # and the total-token intervals cover only 40% (E2) and 55% (E5) of the cases
    assert tl["cr"]["E3"]["median"] < tl["cr"]["E2"]["median"] and tl["total"]["E3"]["median"] < tl["total"]["E2"]["median"]
    assert res["E2"]["G5"]["total"]["share"] == 0.4 and res["E5"]["G5"]["total"]["share"] == 0.55


def test_what_the_sessions_saved_is_dollars_and_uncached_not_total_tokens(res):
    d = res["descriptive"]
    assert d["saving_all"]["unc"] > 0.75 and d["saving_all"]["usd"] > 0.5
    assert 0.05 < d["saving_all"]["total"] < 0.15
    assert abs(d["saving_all"]["cr"]) < 0.05
    assert d["calls_per_task"]["grouped"] < d["calls_per_task"]["fresh"]    # the unmodelled behaviour change
    assert sum(d["session_usd"].values()) < 8                              # the registered cap


def test_no_private_text_in_the_results():
    for p in (RESULT, RUNS):
        text = p.read_text()
        assert not re.search(r"/home/|/root/|/tmp/|@|session_[A-Za-z0-9]{6,}|sk-ant|Bearer|agent-", text), p.name
        assert "transcript" not in text and "prompt" not in text


def test_the_report_prints_from_the_committed_result(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["x", str(RESULT)])
    rep.main()
    out = capsys.readouterr().out
    for tag in ("R13-1", "R13-2", "R13-3", "R13-4", "R13-5", "NOT SUPPORTED", "SUPPORTED"):
        assert tag in out
