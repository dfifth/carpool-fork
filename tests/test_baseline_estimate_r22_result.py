"""Round 22: the single scoring run recomputed from the committed rows, the registered rules applied to the stored gates, the numbers the findings text quotes,
the post hoc diagnostics (recomputed from the repository), and the privacy of the stored files."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from _recompute import same

from bench.optimizer_lab import baseline_estimate_r22 as m
from bench.optimizer_lab import baseline_estimate_r22_posthoc as ph

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench/optimizer_lab/results"
SCORE = RES / "baseline-estimate-r22.json"
POSTHOC = RES / "baseline-estimate-r22-posthoc.json"
needs_score = pytest.mark.skipif(not SCORE.exists(), reason="scoring run not made yet")
needs_posthoc = pytest.mark.skipif(not POSTHOC.exists(), reason="post hoc diagnostics not made yet")


def _score() -> dict:
    return json.loads(SCORE.read_text())


def _norm(x: dict) -> dict:
    return json.loads(json.dumps(x, sort_keys=True, default=float))


@needs_score
def test_score_is_recomputed_from_the_stored_rows():
    again = m.score(json.loads((RES / "prior-art-call-count.json").read_text()))
    assert _norm(again) == _score()


@needs_score
def test_stored_constants_are_the_registered_ones():
    c = _score()["constants"]
    assert (c["seed"], c["c_carry"], c["s_session"], c["z90"]) == (22022, 1.0, 0.105, 1.645)
    assert c["p1_limits"] == [0.10, 0.20] and c["p1g_limits"] == [0.15, 0.30] and c["p2_base"] == [0.15, 0.35]
    assert (c["save_print"], c["save_high"], c["false_max"], c["detect_min"], c["min_cases"]) == (0.15, 0.25, 0.10, 0.60, 10)
    assert (c["cover_min"], c["half_width_max"], c["d2_min"], c["spend_cap_usd"]) == (0.85, 0.25, 0.4, 20.0)
    assert c["d1_range"] == [0.7, 1.4] and c["p6_limits"] == {"total": [0.15, 0.25], "usd": [0.12, 0.25]}


@needs_score
def test_registered_verdict_is_not_supported_and_the_run_is_valid():
    d = _score()
    assert d["verdict"] == "NOT SUPPORTED" and d["gates"]["verdict"] == "NOT SUPPORTED" and d["gates"]["valid"] is True
    assert all(v["all_ok"] for v in d["m0"].values())


@needs_score
def test_the_verdict_follows_the_registered_rule_from_the_stored_gates():
    g = _score()["gates"]
    names = ("P1", "P1g", "P2", "P3", "P4", "P5", "P6", "D1", "D2")
    supported = all(g[n]["passes"] for n in names)
    e = g["candidate_reading_E"]
    candidate = e["P1_passes"] and e["P3_passes"] and e["P5_passes"] and e["P6_passes"] and e["D1_passes"]
    want = "SUPPORTED" if supported else "CANDIDATE" if candidate else "NOT SUPPORTED"
    assert g["verdict"] == want and e["candidate"] == bool(candidate)
    assert {n: g[n]["passes"] for n in names} == {"P1": True, "P1g": True, "P2": True, "P3": False, "P4": True, "P5": False, "P6": True, "D1": False, "D2": False}


@needs_score
def test_each_gate_follows_its_registered_threshold():
    g = _score()["gates"]
    s = g["P1"]["stats"]
    assert g["P1"]["passes"] == (s["median"] <= m.P1_LIMITS[0] and s["p90"] <= m.P1_LIMITS[1])
    assert g["P1g"]["passes"] == all(g["P1g"][k]["median"] <= m.P1G_LIMITS[0] and g["P1g"][k]["p90"] <= m.P1G_LIMITS[1] for k in ("E", "F"))
    lim = (max(m.P2_BASE[0], g["P2"]["aa"][0]), max(m.P2_BASE[1], g["P2"]["aa"][1]))
    assert g["P2"]["limits"] == list(lim) and g["P2"]["passes"] == (g["P2"]["stats"]["median"] <= lim[0] and g["P2"]["stats"]["p90"] <= lim[1])
    p3 = g["P3"]
    assert p3["false_passes"] == (p3["n_low"] >= m.MIN_CASES and p3["false_share"] <= m.FALSE_MAX)
    assert p3["detect_passes"] == (p3["n_high"] >= m.MIN_CASES and p3["detect_share"] >= m.DETECT_MIN)
    assert p3["passes"] == (p3["false_passes"] and p3["detect_passes"])
    assert g["P4"]["passes"] == (g["P4"]["coverage"] >= m.COVER_MIN and g["P4"]["half_width"] <= m.HALF_WIDTH_MAX)
    p5 = g["P5"]
    assert p5["beats"] == {e: s["median"] < p5["comparators"][e]["median"] for e in ("K0", "E0h", "K2", "K4")} and p5["passes"] == all(p5["beats"].values())
    assert g["P6"]["passes"] == all(g["P6"]["priced"][q]["median"] <= m.P6_LIMITS[q][0] and g["P6"]["priced"][q]["p90"] <= m.P6_LIMITS[q][1] for q in ("total", "usd"))
    d1 = g["D1"]
    assert d1["ratio"] == pytest.approx(d1["sum_f_minus_g"] / d1["sum_e"]) and d1["passes"] == (m.D1_RANGE[0] <= d1["ratio"] <= m.D1_RANGE[1])
    assert g["D2"]["passes"] == (g["D2"]["corr"] >= m.D2_MIN)


@needs_score
def test_the_numbers_the_findings_text_quotes():
    g = _score()["gates"]
    assert round(g["P1"]["stats"]["median"], 4) == 0.0988 and round(g["P1"]["stats"]["p90"], 3) == 0.154 and g["P1"]["stats"]["n"] == 12
    assert round(g["P1g"]["E"]["median"], 3) == 0.116 and round(g["P1g"]["F"]["median"], 3) == 0.085
    assert round(g["P2"]["stats"]["median"], 3) == 0.111 and round(g["P2"]["stats"]["p90"], 3) == 0.204 and g["P2"]["stats"]["n"] == 60
    assert g["P3"]["n_low"] == 25 and g["P3"]["n_high"] == 25 and g["P3"]["false_share"] == 0.12 and g["P3"]["detect_share"] == 0.96
    assert g["P4"]["coverage"] == 1.0 and round(g["P4"]["half_width"], 3) == 0.189
    p5 = g["P5"]["comparators"]
    assert [round(p5[e]["median"], 3) for e in ("E0h", "K0", "K2", "K4", "E10")] == [0.064, 0.168, 0.168, 0.162, 0.158]
    assert round(g["P6"]["priced"]["total"]["median"], 3) == 0.117 and round(g["P6"]["priced"]["usd"]["median"], 3) == 0.044
    assert (g["D1"]["sum_f_minus_g"], g["D1"]["sum_e"]) == (52.0, 31.0) and round(g["D1"]["ratio"], 2) == 1.68 and round(g["D2"]["corr"], 3) == 0.373
    assert g["candidate_reading_E"]["candidate"] is False and round(g["candidate_reading_E"]["P1"]["median"], 3) == 0.116


@needs_score
def test_the_stored_design_is_the_registered_one():
    d = _score()
    assert d["gates"]["P1"]["stats"]["n"] == d["gates"]["P4"]["n_sessions"] == 12 and d["gates"]["P2"]["stats"]["n"] == 60
    assert sorted(d["partitions"]) == ["E1", "E2", "F"] and {b: len(v) for b, v in d["partitions"].items()} == {"E1": 4, "E2": 4, "F": 4}
    assert all(len(tasks) == 6 for b in d["partitions"].values() for tasks in b.values())
    assert d["partitions"] == m.expected_partitions()
    assert all(not v["unaccepted"] and not v["continues"] and not v["cache_miss_calls"] and v["complete"] and v["launch_comparable"] for v in d["m0"].values())


@needs_score
def test_descriptive_block_is_consistent_with_the_gates():
    d = _score()["descriptive"]
    assert len(d["sessions"]) == 12 and sorted({s["batch"] for s in d["sessions"].values()}) == ["E1", "E2", "F"]
    for s in d["sessions"].values():
        assert s["f_hat"] == pytest.approx(s["calls_grouped"] + s["carried"]) and s["k5_error"] == pytest.approx(s["f_hat"] / s["truth"] - 1)
    assert sum(1 for s in d["sessions"].values() if s["k5_error"] < 0) == 9  # K5 under-estimates 9 of the 12 new sessions
    assert d["carried_by_position"]["E1"]["1"] == d["carried_by_position"]["E2"]["1"] == d["carried_by_position"]["F"]["1"] == 0.0


@needs_score
def test_stored_runs_are_the_registered_model_and_the_registered_size():
    runs = json.loads((RES / m.RUNS_FILE).read_text())
    assert runs["model"] == m.MODEL == "claude-sonnet-5-5"
    assert {b: len(v["rows"]) for b, v in runs["batches"].items()} == {"E1": 24, "F": 24, "E2": 24}
    assert {b: v["fixture"] for b, v in runs["batches"].items()} == {"E1": "confirm3", "E2": "confirm3", "F": "spread20"}
    flow = json.loads((RES / m.FLOW_FILE).read_text())["rows"]
    assert len(flow) == 96 and all(r["pos"] in range(1, 7) for r in flow)


# --- the post hoc diagnostics -----------------------------------------------------------------------------------------
@needs_posthoc
def test_posthoc_is_recomputed_from_the_repository():
    stored = json.loads(POSTHOC.read_text())["recomputable_from_the_repository"]
    assert same(_norm(ph.reproducible()), stored)


@needs_posthoc
def test_posthoc_states_what_it_is():
    label = json.loads(POSTHOC.read_text())["label"]
    assert "descriptive only" in label and "nothing gated" in label and "chosen after" in label


@needs_posthoc
def test_posthoc_quoted_numbers():
    r = json.loads(POSTHOC.read_text())["recomputable_from_the_repository"]
    seen, new = r["avoided_calls_by_carried_edit_seen_A_to_D"], r["avoided_calls_by_carried_edit_new_E1_E2_F"]
    assert (seen["one_or_more_carried_edits"]["turns"], new["one_or_more_carried_edits"]["turns"]) == (54, 31)
    assert round(seen["one_or_more_carried_edits"]["mean_avoided_calls"], 3) == 1.296 and round(new["one_or_more_carried_edits"]["mean_avoided_calls"], 3) == 1.298
    assert round(seen["no_carried_edit"]["mean_avoided_calls"], 3) == -0.558 and round(new["no_carried_edit"]["mean_avoided_calls"], 3) == 0.405
    assert (seen["no_carried_edit"]["turns"], new["no_carried_edit"]["turns"]) == (26, 29)
    assert round(r["indicator_constant_fitted_on_seen_A_to_D"], 3) == 1.296
    ind = r["indicator_applied_to_new_sessions"]
    assert [round(ind[b]["abs_median"], 3) for b in ("E1", "E2", "F")] == [0.060, 0.089, 0.093]
    assert round(r["line_fitted_on_seen_A_to_D"]["a"], 3) == -0.558 and round(r["line_fitted_on_seen_A_to_D"]["b"], 3) == 1.854
    # the registered K5 is the line a = 0, b = 1 and reproduces the stored session errors of the scoring run
    k5 = r["K5_a0_b1_on_new_sessions"]
    stored = _score()["descriptive"]["sessions"]
    for b in ("E1", "E2", "F"):
        errs = sorted(abs(s["k5_error"]) for s in stored.values() if s["batch"] == b)
        assert k5[b]["abs_median"] == pytest.approx((errs[1] + errs[2]) / 2, abs=1e-5)


# --- privacy ----------------------------------------------------------------------------------------------------------
PRIVATE = re.compile(r"/home|/tmp|/root|session_[0-9A-Za-z]{6}|agent-[0-9a-f]{8}|transcript")


@pytest.mark.parametrize("path", [SCORE, POSTHOC, RES / "baseline-estimate-r22-runs.json", RES / "baseline-estimate-r22-flow.json"])
def test_stored_files_hold_no_paths_or_session_identifiers(path):
    if not path.exists():
        pytest.skip("file not made yet")
    assert PRIVATE.search(path.read_text()) is None
