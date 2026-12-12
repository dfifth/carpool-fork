"""Round 20: the committed probe and stage-1 results recomputed from the committed aggregate rows, the registered rules applied to them, and the
privacy of the stored files, and the single scoring run recomputed from the stored rows."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r20 as m

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench/optimizer_lab/results"
spec = importlib.util.spec_from_file_location("make_spread20_results", ROOT / "bench/optimizer_lab/fixtures/make_spread20.py")
g = importlib.util.module_from_spec(spec)
sys.modules["make_spread20_results"] = g
spec.loader.exec_module(g)
PROBE_MANIFEST = {t: {"variant": kind} for t, (_, kind) in g.task_names(g.PROBE_PLAN).items()}
needs_probe = pytest.mark.skipif(not (RES / "baseline-estimate-r20-probe.json").exists(), reason="probe not run yet")


@needs_probe
def test_probe_result_is_recomputed_from_the_stored_rows():
    rows = json.loads((RES / "baseline-estimate-r20-probe-runs.json").read_text())["rows"]
    stored = json.loads((RES / "baseline-estimate-r20-probe.json").read_text())
    assert m.probe_judge(rows, PROBE_MANIFEST, stored["reads_of_installed_original"]) == stored
    assert len(rows) == 6 and sorted(r["task"] for r in rows) == sorted(PROBE_MANIFEST)


@needs_probe
def test_probe_result_satisfies_the_registered_go_rule():
    d = json.loads((RES / "baseline-estimate-r20-probe.json").read_text())
    assert d["go"] is True and d["verdict"] == "GO to stage 1"
    assert d["accepted_within_one_continue"] >= 5 and d["fix8_over_fix1"] >= 3.0 and d["reads_of_installed_original"] <= 1
    assert d["mean_calls_by_variant"]["fix1"] < d["mean_calls_by_variant"]["fix4"] < d["mean_calls_by_variant"]["fix8"]
    assert d["integrity"]["models"] == ["claude-sonnet-5-5"] and d["integrity"]["cache_misses"] == 0
    assert d["spend_usd"] < m.SPEND_CAP


needs_stage1 = pytest.mark.skipif(not (RES / "baseline-estimate-r20-stage1.json").exists(), reason="stage 1 not run yet")


@needs_stage1
def test_stage1_result_is_recomputed_from_the_stored_rows():
    rows = json.loads((RES / "baseline-estimate-r20-stage1-runs.json").read_text())["rows"]
    stored = json.loads((RES / "baseline-estimate-r20-stage1.json").read_text())
    manifest = json.loads((m.FIXTURE / "manifest.json").read_text())["tasks"]
    assert m.stage1_report(rows, manifest, stored["integrity"]["reads_of_installed_original"]) == stored
    assert len(rows) == 24 and sorted(r["task"] for r in rows) == sorted(manifest) and {r["label"] for r in rows} == {"u1"}


@needs_stage1
def test_stage1_result_satisfies_the_registered_rule():
    d = json.loads((RES / "baseline-estimate-r20-stage1.json").read_text())
    h1 = d["stage1"]["h1"]
    assert d["go"] is True and d["verdict"] == "GO to stage 2"
    assert h1["cv"] >= 0.40 and h1["p90_over_median"] >= 1.8 and h1["ok"] is True
    assert d["stage1"]["unaccepted"] <= 6 and d["integrity"]["reads_of_installed_original"] <= 6 and d["spend_usd_scored_runs"] <= 20.0
    by = d["calls"]["by_variant"]
    assert by["fix1"]["mean"] < by["fix2"]["mean"] < by["fix4"]["mean"] < by["fix8"]["mean"]
    assert d["integrity"]["models"] == ["claude-sonnet-5-5"] and d["integrity"]["cache_misses"] == 0


# --- the single scoring run -----------------------------------------------------------------------------------------
needs_score = pytest.mark.skipif(not (RES / "baseline-estimate-r20.json").exists() or not (RES / "baseline-estimate-r20-runs.json").exists(),
                                 reason="scoring run not made yet")


def _runs() -> dict:
    return json.loads((RES / "baseline-estimate-r20-runs.json").read_text())


def _score() -> dict:
    return json.loads((RES / "baseline-estimate-r20.json").read_text())


@needs_score
def test_score_is_recomputed_from_the_stored_rows():
    again = json.loads(json.dumps(m.score(_runs()), sort_keys=True))
    assert again == _score()


@needs_score
def test_stored_rows_are_the_registered_design():
    rows = _runs()["rows"]
    fresh = [r for r in rows if r["kind"] == "fresh"]
    grouped = [r for r in rows if r["kind"] != "fresh"]
    manifest = json.loads((m.FIXTURE / "manifest.json").read_text())["tasks"]
    assert len(fresh) == 48 and len(grouped) == 24
    assert sorted({r["label"] for r in fresh}) == ["u1", "u2"] and sorted({r["session"] for r in grouped}) == ["d1", "d2", "d3", "d4"]
    assert sorted(r["task"] for r in fresh if r["label"] == "u1") == sorted(manifest) == sorted(r["task"] for r in fresh if r["label"] == "u2")
    assert sorted(r["task"] for r in grouped) == sorted(manifest)
    assert all(r["accepted"] and r["continues"] == 0 and r["misses"] == 0 and r["models"] == ["claude-sonnet-5-5"] for r in rows)
    assert sorted({r["pos"] for r in grouped}) == [1, 2, 3, 4, 5, 6]


@needs_score
def test_registered_conditions_hold_and_the_verdicts_are_not_supported():
    d = _score()
    assert d["fixture"] == "spread20" and d["primary"] == "E10" and d["n_cases"] == 20
    assert d["h1"]["ok"] is True and d["h1"]["cv"] >= 0.40 and d["h1"]["p90_over_median"] >= 1.8 and d["h1"]["n_tasks"] == 24
    assert d["m0"]["all_ok"] is True and d["m0"]["cache_miss_calls"] == 0 and d["m0"]["launch_comparable"] and d["m0"]["cache_identity"]
    assert d["verdicts"] == {"E10": "NOT SUPPORTED", "E8": "NOT SUPPORTED", "E9": "NOT SUPPORTED", "E2": "NOT SUPPORTED"}
    assert d["descriptive"]["spend_usd_list_price_equivalent"] < d["descriptive"]["spend_cap"] == 55.0


@needs_score
def test_each_verdict_follows_the_registered_rule_from_the_stored_gates():
    d = _score()
    for est, j in d["judged"].items():
        unc, usd = d["task_level"]["unc"][est]["verdict"], d["task_level"]["usd"][est]["verdict"]
        g4 = all(v["ok"] for v in j["G4"].values())
        g5 = all(v["ok"] for v in j["G5"].values())
        if j["G1"] and j["G2"] and j["G3"] and g4 and g5:
            want = "SUPPORTED"
        elif unc == "SUPPORTED" and usd == "SUPPORTED" and j["G2"]:
            want = "CANDIDATE"
        else:
            want = "NOT SUPPORTED"
        assert j["verdict"] == want == d["verdicts"][est], est


@needs_score
def test_the_call_ratio_is_not_the_registered_constant_and_rises_with_the_fault_count():
    d = _score()["descriptive"]
    assert 1.07 < d["call_ratio"]["pooled"]["ratio"] < 1.09 and d["call_ratio"]["pooled"]["n"] == 20
    by = d["call_ratio_by_variant"]
    assert by["fix1"]["ratio"] < by["fix2"]["ratio"] < by["fix4"]["ratio"] < by["fix8"]["ratio"]
    assert all(v["ratio"] > 1.0 for v in by.values())
    assert 0.72 < min(v["ratio"] for v in by.values())


@needs_score
def test_registered_numbers_of_the_findings_text():
    d = _score()
    tl, sl, j = d["task_level"], d["session_level"], d["judged"]
    assert round(tl["total"]["E10"]["median"], 3) == 0.560 and round(tl["total"]["E10"]["signed_median"], 3) == 0.560
    assert round(tl["total"]["E2"]["median"], 3) == 0.117 and tl["total"]["E2"]["verdict"] == "SUPPORTED"
    assert round(tl["usd"]["E2"]["p90"], 3) == 0.293 and tl["usd"]["E2"]["p90"] > tl["usd"]["limit_p90"] and tl["usd"]["E2"]["verdict"] == "NOT SUPPORTED"
    assert all(tl["unc"][e]["verdict"] == "SUPPORTED" for e in ("E10", "E8", "E9", "E2"))
    assert sl["total"]["E2"]["verdict"] == "SUPPORTED" and sl["usd"]["E2"]["verdict"] == "SUPPORTED"
    assert sl["total"]["E10"]["verdict"] == "NOT SUPPORTED" and min(sl["total"]["E10"]["signed"]) > 0.2
    assert j["E2"]["G1"] is False and j["E2"]["G2"] is True and j["E2"]["G3"] is True
    assert (j["E10"]["G4"]["total"]["n_false"], j["E10"]["G4"]["usd"]["n_false"]) == (6, 3)
    assert (j["E8"]["G4"]["total"]["n_false"], j["E9"]["G4"]["total"]["n_false"], j["E2"]["G4"]["total"]["n_false"]) == (10, 0, 0)
    assert all(v < 0 for v in sl["total"]["E9"]["signed"])


@needs_score
def test_changing_one_grouped_row_changes_the_score():
    payload = json.loads(json.dumps(_runs()))
    row = next(r for r in payload["rows"] if r["kind"] != "fresh" and r["pos"] == 3)
    row["k"] += 5
    row["cr"] += 400000
    again = m.score(payload)
    assert json.loads(json.dumps(again, sort_keys=True)) != _score()
    assert again["task_level"]["total"]["E2"]["median"] != _score()["task_level"]["total"]["E2"]["median"] or \
        again["task_level"]["total"]["E10"]["median"] != _score()["task_level"]["total"]["E10"]["median"]


@needs_score
def test_a_missing_fresh_run_makes_the_batch_invalid_not_scored_as_usual():
    payload = json.loads(json.dumps(_runs()))
    drop = next(i for i, r in enumerate(payload["rows"]) if r["kind"] == "fresh" and r["label"] == "u2")
    del payload["rows"][drop]
    again = m.score(payload)
    assert again["m0"]["fresh_complete"] is False and again["m0"]["all_ok"] is False
    assert set(again["verdicts"].values()) == {"INVALID"}


@needs_score
def test_findings_hold_the_report_tables_of_the_stored_result():
    from bench.optimizer_lab import baseline_estimate_r20_report as rep
    text = rep.render(_score(), _runs()["rows"])
    findings = (ROOT / "bench/optimizer_lab/FINDINGS-baseline-estimate.md").read_text()
    assert text.strip() in findings
    for key in ("R20-1", "R20-2", "R20-3", "R20-4", "R20-5", "R20-6", "R20-7", "R20-8", "R20-9"):
        assert f"### {key} " in text and f"### {key} " in findings


@needs_score
def test_report_prints_the_verdicts_and_the_ratio():
    from bench.optimizer_lab import baseline_estimate_r20_report as rep
    text = rep.render(_score(), _runs()["rows"])
    assert text.count("NOT SUPPORTED") >= 20 and "1.082" in text and "0.564" in text and "2.328" in text and "USD 29.61" in text
    assert "Registered direction of the call ratio (rises with the fault count): yes" in text
    assert "Registered level (0.6 to 0.75 on fix1, 0.8 to 0.95 on fix8): no" in text


def test_stored_round_20_files_hold_no_path_account_or_session_id():
    for path in sorted(RES.glob("baseline-estimate-r20*.json")):
        text = path.read_text()
        assert not re.search(r"/home|/tmp|/root|@|session_[0-9A-Za-z]{6}|agent-[0-9a-f]{8}|transcript", text), path.name
