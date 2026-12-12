"""Round 23: the single scoring run recomputed from the committed rows, the registered rules applied to the stored gates, the numbers the findings
text quotes, the first-run record of batch G1, and the privacy of the stored files."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r23 as m
from bench.optimizer_lab import baseline_estimate_r23_posthoc as ph

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench/optimizer_lab/results"
SCORE = RES / "baseline-estimate-r23.json"
FIRST = RES / "baseline-estimate-r23-g1-first-run.json"
POSTHOC = RES / "baseline-estimate-r23-posthoc.json"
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
    assert (c["seed"], c["c6"], c["s_session"], c["z90"]) == (23023, 1.30, 0.10, 1.645)
    assert c["p1_limits"] == [0.10, 0.20] and c["p1g_limits"] == [0.15, 0.30] and c["p2_base"] == [0.15, 0.35]
    assert (c["save_print"], c["save_high"], c["false_max"], c["detect_min"], c["min_cases"]) == (0.15, 0.25, 0.10, 0.60, 10)
    assert (c["cover_min"], c["half_width_max"], c["d2_min"], c["spend_cap_usd"]) == (0.85, 0.25, 0.4, 20.0)
    assert c["d1_range"] == [1.0, 1.6] and c["d3_range"] == [-0.6, 0.6] and c["gated_comparators"] == ["K0", "K2", "K4", "E10"]
    assert c["p6_limits"] == {"total": [0.15, 0.25], "usd": [0.12, 0.25]}


@needs_score
def test_registered_verdict_is_candidate_and_the_run_is_valid():
    d = _score()
    assert d["verdict"] == "CANDIDATE" and d["gates"]["verdict"] == "CANDIDATE" and d["gates"]["valid"] is True
    assert all(v["all_ok"] for v in d["m0"].values())


@needs_score
def test_the_verdict_follows_the_registered_rule_from_the_stored_gates():
    g = _score()["gates"]
    names = ("P1", "P1g", "P2", "P3", "P4", "P5", "P6", "D1", "D2", "D3")
    supported = all(g[n]["passes"] for n in names)
    c = g["candidate_reading_G"]
    candidate = c["P1_passes"] and c["P3_passes"] and c["P5_passes"] and c["P6_passes"] and c["D1_passes"]
    want = "SUPPORTED" if supported else "CANDIDATE" if candidate else "NOT SUPPORTED"
    assert g["verdict"] == want and c["candidate"] == bool(candidate)
    assert {n: g[n]["passes"] for n in names} == {"P1": True, "P1g": True, "P2": True, "P3": True, "P4": True, "P5": True, "P6": True,
                                                  "D1": True, "D2": False, "D3": True}


@needs_score
def test_each_gate_follows_its_registered_threshold():
    g = _score()["gates"]
    s = g["P1"]["stats"]
    assert g["P1"]["passes"] == (s["median"] <= m.P1_LIMITS[0] and s["p90"] <= m.P1_LIMITS[1])
    assert g["P1g"]["passes"] == all(g["P1g"][k]["median"] <= m.P1G_LIMITS[0] and g["P1g"][k]["p90"] <= m.P1G_LIMITS[1] for k in ("G", "H"))
    lim = (max(m.P2_BASE[0], g["P2"]["aa"][0]), max(m.P2_BASE[1], g["P2"]["aa"][1]))
    assert g["P2"]["limits"] == list(lim) and g["P2"]["passes"] == (g["P2"]["stats"]["median"] <= lim[0] and g["P2"]["stats"]["p90"] <= lim[1])
    p3 = g["P3"]
    assert p3["false_passes"] == (p3["n_low"] >= m.MIN_CASES and p3["false_share"] <= m.FALSE_MAX)
    assert p3["detect_passes"] == (p3["n_high"] >= m.MIN_CASES and p3["detect_share"] >= m.DETECT_MIN)
    assert p3["passes"] == (p3["false_passes"] and p3["detect_passes"])
    assert g["P4"]["passes"] == (g["P4"]["coverage"] >= m.COVER_MIN and g["P4"]["half_width"] <= m.HALF_WIDTH_MAX)
    p5 = g["P5"]
    assert p5["gated"] == list(m.GATED) and "E0h" not in p5["beats"]
    assert p5["beats"] == {e: s["median"] < p5["comparators"][e]["median"] for e in m.GATED} and p5["passes"] == all(p5["beats"].values())
    assert p5["E0h_reported"]["k6_below"] == (s["median"] < p5["comparators"]["E0h"]["median"])
    assert g["P6"]["passes"] == all(g["P6"]["priced"][q]["median"] <= m.P6_LIMITS[q][0] and g["P6"]["priced"][q]["p90"] <= m.P6_LIMITS[q][1] for q in ("total", "usd"))
    assert g["D1"]["passes"] == (m.D1_RANGE[0] <= g["D1"]["mean"] <= m.D1_RANGE[1])
    assert g["D2"]["passes"] == (g["D2"]["corr"] >= m.D2_MIN)
    assert g["D3"]["passes"] == (m.D3_RANGE[0] <= g["D3"]["mean"] <= m.D3_RANGE[1])


@needs_score
def test_the_numbers_the_findings_text_quotes():
    g = _score()["gates"]
    assert round(g["P1"]["stats"]["median"], 3) == 0.071 and round(g["P1"]["stats"]["p90"], 3) == 0.134 and g["P1"]["stats"]["n"] == 12
    assert round(g["P1g"]["G"]["median"], 3) == 0.062 and round(g["P1g"]["G"]["p90"], 3) == 0.097 and g["P1g"]["G"]["n"] == 8
    assert round(g["P1g"]["H"]["median"], 3) == 0.096 and round(g["P1g"]["H"]["p90"], 3) == 0.135 and g["P1g"]["H"]["n"] == 4
    assert round(g["P2"]["stats"]["median"], 3) == 0.087 and round(g["P2"]["stats"]["p90"], 3) == 0.239 and g["P2"]["stats"]["n"] == 60
    assert [round(x, 3) for x in g["P2"]["aa"]] == [0.119, 0.329] and g["P2"]["limits"] == [0.15, 0.35]
    assert (g["P3"]["n_low"], g["P3"]["n_high"]) == (28, 23) and g["P3"]["false_share"] == pytest.approx(1 / 28) and g["P3"]["detect_share"] == pytest.approx(20 / 23)
    assert g["P4"]["coverage"] == 1.0 and round(g["P4"]["half_width"], 3) == 0.179
    p5 = g["P5"]["comparators"]
    assert [round(p5[e]["median"], 3) for e in ("K0", "K2", "K4", "E10", "E0h")] == [0.140, 0.148, 0.154, 0.210, 0.060]
    assert g["P5"]["E0h_reported"]["k6_below"] is False
    pr = g["P6"]["priced"]
    assert (round(pr["total"]["median"], 3), round(pr["total"]["p90"], 3)) == (0.080, 0.140) and (round(pr["usd"]["median"], 3), round(pr["usd"]["p90"], 3)) == (0.052, 0.131)
    assert (round(g["D1"]["mean"], 2), g["D1"]["n"]) == (1.41, 22) and round(g["D2"]["corr"], 3) == 0.359 and (round(g["D3"]["mean"], 2), g["D3"]["n"]) == (0.39, 38)
    c = g["candidate_reading_G"]
    assert c["candidate"] is True and round(c["P1"]["median"], 3) == 0.062 and round(c["D1_mean"], 3) == 1.475


@needs_score
def test_the_stored_design_is_the_registered_one():
    d = _score()
    assert d["gates"]["P1"]["stats"]["n"] == d["gates"]["P4"]["n_sessions"] == 12 and d["gates"]["P2"]["stats"]["n"] == 60
    assert sorted(d["partitions"]) == ["G1", "G2", "H"] and {b: len(v) for b, v in d["partitions"].items()} == {"G1": 4, "G2": 4, "H": 4}
    assert all(len(tasks) == 6 for b in d["partitions"].values() for tasks in b.values())
    assert d["partitions"] == _norm(m.expected_partitions())
    assert all(not v["unaccepted"] and not v["continues"] and not v["cache_miss_calls"] and v["complete"] and v["launch_comparable"] for v in d["m0"].values())
    assert all(v["launch_deviation_max"]["ctx1"] <= 0.01 and v["launch_deviation_max"]["cw1"] <= 0.02 and v["launch_deviation_max"]["ctx2"] <= 0.025 for v in d["m0"].values())


@needs_score
def test_descriptive_block_is_consistent_with_the_gates():
    d = _score()["descriptive"]
    assert len(d["sessions"]) == 12 and sorted({s["batch"] for s in d["sessions"].values()}) == ["G1", "G2", "H"]
    for s in d["sessions"].values():
        assert s["f_hat"] == pytest.approx(s["calls_grouped"] + m.C6 * s["carried_turns"]) and s["k6_error"] == pytest.approx(s["f_hat"] / s["truth"] - 1)
    assert sum(1 for s in d["sessions"].values() if s["k6_error"] < 0) == 10  # K6 under-estimates 10 of the 12 new sessions
    assert sum(s["carried_turns"] for s in d["sessions"].values()) == _score()["gates"]["D1"]["n"] == 22
    assert d["carried_by_position"]["G1"]["1"] == d["carried_by_position"]["G2"]["1"] == d["carried_by_position"]["H"]["1"] == 0.0
    h = d["avoided_by_kind"]["H"]
    assert (h["no_file_operation_or_read_only"]["n"], round(h["no_file_operation_or_read_only"]["mean"], 3)) == (15, 0.867) and h["carried"]["n"] == 2


@needs_score
def test_stored_runs_are_the_registered_model_and_the_registered_size():
    runs = json.loads((RES / m.RUNS_FILE).read_text())
    assert runs["model"] == m.MODEL == "claude-sonnet-5-5"
    assert {b: len(v["rows"]) for b, v in runs["batches"].items()} == {"G1": 24, "G2": 24, "H": 24}
    assert {b: v["fixture"] for b, v in runs["batches"].items()} == {"G1": "confirm3", "G2": "confirm3", "H": "spread20"}
    for b, v in runs["batches"].items():
        assert all(r["kind"] == "grouped" and r["batch"] == b and r["pos"] in range(1, 7) and r["accepted"] and r["continues"] == 0 for r in v["rows"])
    assert {r["session"] for r in runs["batches"]["G1"]["rows"]} == {"g1ar", "g1br", "g1cr", "g1dr"}  # the re-run labels (suffix r) are the scored ones


# --- the post hoc diagnostics -----------------------------------------------------------------------------------------
@needs_posthoc
def test_posthoc_is_recomputed_from_the_repository():
    stored = json.loads(POSTHOC.read_text())["recomputable_from_the_repository"]
    assert _norm(ph.reproducible()) == stored


@needs_posthoc
def test_posthoc_states_what_it_is():
    label = json.loads(POSTHOC.read_text())["label"]
    assert "descriptive only" in label and "nothing gated" in label and "chosen after" in label


@needs_posthoc
def test_posthoc_quoted_numbers():
    r = json.loads(POSTHOC.read_text())["recomputable_from_the_repository"]
    d2 = r["d2_by_group_new_sessions"]
    assert (d2["G"]["turns"], d2["G"]["carried"], d2["H"]["turns"], d2["H"]["carried"], d2["all"]["turns"], d2["all"]["carried"]) == (40, 20, 20, 2, 60, 22)
    assert [round(d2[k]["corr_carried_avoided"], 3) for k in ("G1", "G2", "G", "H", "all")] == [0.767, 0.789, 0.808, 0.004, 0.359]
    assert round(d2["all"]["corr_carried_avoided"], 6) == round(_score()["gates"]["D2"]["corr"], 6)  # the pooled figure is the registered D2
    assert (round(d2["H"]["mean_avoided_carried"], 2), round(d2["H"]["mean_avoided_other"], 2)) == (0.75, 0.72)
    f = r["session_noise_floor_one_run_per_task"]
    assert (round(f["confirm3_batch_A"]["median"], 3), round(f["confirm3_batch_A"]["p90"], 3)) == (0.045, 0.118)
    assert (round(f["spread20_batch_D"]["median"], 3), round(f["spread20_batch_D"]["p90"], 3)) == (0.095, 0.224)
    assert f["confirm3_batch_A"]["runs_per_task"] == [4] and f["spread20_batch_D"]["runs_per_task"] == [2]


# --- the first run of G1 ----------------------------------------------------------------------------------------------
def test_first_run_of_g1_is_kept_aside_with_its_failed_launch_check_and_is_not_scored():
    first = json.loads(FIRST.read_text())
    blob = json.dumps(first)
    assert first["batch"] == "G1" and first["fixture"] == "confirm3" and first["model"] == m.MODEL
    assert "cw1" in blob and len(first["rows"]) == 24
    chk = first["launch_check"]
    assert chk["launch_comparable"] is False and chk["complete"] is True and chk["cache_identity"] is True
    assert chk["launch_deviation_max"]["cw1"] > 1.0  # the call-1 cache write was about three times the fresh median
    runs = json.loads((RES / m.RUNS_FILE).read_text())
    scored = {r["session"] for r in runs["batches"]["G1"]["rows"]}
    assert not scored & {r["session"] for r in first["rows"]}
    assert "k6" not in blob.lower() and "f_hat" not in blob  # no estimator was computed on it


# --- privacy ----------------------------------------------------------------------------------------------------------
PRIVATE = re.compile(r"/home|/tmp|/root|session_[0-9A-Za-z]{6}|agent-[0-9a-f]{8}|transcript")


@pytest.mark.parametrize("path", [SCORE, FIRST, POSTHOC, RES / "baseline-estimate-r23-runs.json"])
def test_stored_files_hold_no_paths_or_session_identifiers(path):
    if not path.exists():
        pytest.skip("file not made yet")
    assert PRIVATE.search(path.read_text()) is None
