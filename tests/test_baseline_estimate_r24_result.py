"""Round 24: the single scoring run recomputed from the committed rows, the registered rules applied to the stored gates, the numbers the findings
text quotes, the stored runs and the repair of Deviation 1, and the privacy of the stored files."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r24 as m

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench/optimizer_lab/results"
SCORE = RES / "baseline-estimate-r24.json"
RUNS = RES / m.RUNS_FILE
REPAIR = RES / m.REPAIR_FILE
needs_score = pytest.mark.skipif(not SCORE.exists(), reason="scoring run not made yet")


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
    assert c["seeds"] == [24001, 24002, 24003] and (c["c6"], c["s_long"], c["z90"]) == (1.30, 0.08, 1.645)
    assert c["p1_limits"] == [0.10, 0.20] and c["pw_limits"] == [0.12, 0.25] and c["p2_base"] == [0.15, 0.35]
    assert c["early"] == [2, 6] and c["late"] == [7, 12] and c["continuity_min"] == 0.98
    assert (c["save_print"], c["save_high"], c["false_max"], c["detect_min"], c["min_cases"]) == (0.15, 0.25, 0.10, 0.60, 10)
    assert (c["cover_min"], c["half_width_max"], c["d2_min"], c["spend_cap_usd"]) == (0.80, 0.25, 0.4, 12.0)
    assert c["d1_range"] == [1.0, 1.6] and c["d1_late_min_n"] == 10 and c["d3_range"] == [-0.6, 0.6]
    assert c["gated_comparators"] == ["K0", "K2", "K4", "E10"]
    assert c["p6_limits"] == {"total": [0.15, 0.25], "usd": [0.12, 0.25]}


@needs_score
def test_registered_verdict_is_not_supported_and_the_run_is_valid():
    d = _score()
    assert d["verdict"] == "NOT SUPPORTED" and d["gates"]["verdict"] == "NOT SUPPORTED" and d["gates"]["valid"] is True
    assert d["m0"]["all_ok"] is True and d["m0"]["repair"]["ok"] is True


@needs_score
def test_the_verdict_follows_the_registered_rule_from_the_stored_gates():
    g = _score()["gates"]
    flags = {"p1": g["P1"]["passes"], "pw": g["P1w"]["passes"], "p2": g["P2"]["passes"], "p3": g["P3"]["passes"], "p4": g["P4"]["passes"],
             "p5": g["P5"]["passes"], "p6": g["P6"]["passes"], "d1": g["D1"]["passes"], "d1_late": g["D1"]["late_passes"], "d2": g["D2"]["passes"],
             "d3": g["D3"]["passes"]}
    assert m.verdict_of(g["valid"], flags) == g["verdict"] == "NOT SUPPORTED"
    assert flags == {"p1": False, "pw": True, "p2": True, "p3": False, "p4": True, "p5": True, "p6": True, "d1": True, "d1_late": True, "d2": True, "d3": True}
    assert not all(flags[c] for c in m.CANDIDATE_CLAUSES) and [c for c in m.CANDIDATE_CLAUSES if not flags[c]] == ["p1", "p3"]


@needs_score
def test_each_gate_follows_its_registered_threshold():
    g = _score()["gates"]
    s = g["P1"]["stats"]
    assert g["P1"]["passes"] == (s["median"] <= m.P1_LIMITS[0] and s["max"] <= m.P1_LIMITS[1])
    assert g["P1w"]["passes"] == all(g["P1w"][w]["median"] <= m.PW_LIMITS[0] and g["P1w"][w]["max"] <= m.PW_LIMITS[1] for w in ("early", "late"))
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
    assert g["P6"]["passes"] == all(g["P6"]["priced"][q]["median"] <= m.P6_LIMITS[q][0] and g["P6"]["priced"][q]["max"] <= m.P6_LIMITS[q][1] for q in ("total", "usd"))
    assert g["D1"]["passes"] == (m.D1_RANGE[0] <= g["D1"]["mean"] <= m.D1_RANGE[1])
    assert g["D1"]["late_passes"] == (g["D1"]["late_n"] >= m.D1_LATE_MIN_N and m.D1_RANGE[0] <= g["D1"]["late_mean"] <= m.D1_RANGE[1])
    assert g["D2"]["passes"] == (g["D2"]["corr"] >= m.D2_MIN)
    assert g["D3"]["passes"] == (m.D3_RANGE[0] <= g["D3"]["mean"] <= m.D3_RANGE[1])


@needs_score
def test_the_numbers_the_findings_text_quotes():
    g = _score()["gates"]
    assert (round(g["P1"]["stats"]["median"], 3), round(g["P1"]["stats"]["max"], 3), g["P1"]["stats"]["n"]) == (0.067, 0.215, 6)
    assert (round(g["P1w"]["early"]["median"], 3), round(g["P1w"]["early"]["max"], 3)) == (0.051, 0.178)
    assert (round(g["P1w"]["late"]["median"], 3), round(g["P1w"]["late"]["max"], 3)) == (0.085, 0.247)
    assert (round(g["P2"]["stats"]["median"], 3), round(g["P2"]["stats"]["p90"], 3), g["P2"]["stats"]["n"]) == (0.111, 0.247, 66)
    assert [round(x, 3) for x in g["P2"]["aa"]] == [0.077, 0.25] and g["P2"]["limits"] == [0.15, 0.35]
    assert (g["P3"]["n_low"], g["P3"]["n_high"]) == (24, 27) and g["P3"]["false_share"] == pytest.approx(9 / 24) and g["P3"]["detect_share"] == 1.0
    assert g["P4"]["coverage"] == pytest.approx(5 / 6) and round(g["P4"]["half_width"], 3) == 0.141
    p5 = g["P5"]["comparators"]
    assert [round(p5[e]["median"], 3) for e in ("K0", "K2", "K4", "E10", "E0h")] == [0.172, 0.158, 0.158, 0.162, 0.037]
    assert g["P5"]["E0h_reported"]["k6_below"] is False
    pr = g["P6"]["priced"]
    assert (round(pr["total"]["median"], 3), round(pr["total"]["max"], 3)) == (0.068, 0.227) and (round(pr["usd"]["median"], 3), round(pr["usd"]["max"], 3)) == (0.037, 0.059)
    assert (round(g["D1"]["mean"], 3), g["D1"]["n"], round(g["D1"]["late_mean"], 2), g["D1"]["late_n"]) == (1.165, 41, 1.21, 25)
    assert round(g["D2"]["corr"], 3) == 0.512 and (round(g["D3"]["mean"], 2), g["D3"]["n"]) == (0.41, 25)


@needs_score
def test_the_stored_design_is_the_registered_one():
    d = _score()
    assert d["gates"]["P1"]["stats"]["n"] == d["gates"]["P4"]["n_sessions"] == 6 and d["gates"]["P2"]["stats"]["n"] == 66
    assert d["partitions"] == _norm(m.partitions()) and sorted(d["partitions"]) == list(m.LABELS)
    assert all(len(tasks) == m.N_POS == 12 for tasks in d["partitions"].values())
    assert all(sorted(d["partitions"][f"l{i}a"] + d["partitions"][f"l{i}b"]) == sorted(m.r22.confirm3_tasks()) for i in (1, 2, 3))
    v = d["m0"]
    assert v["complete"] and v["launch_comparable"] and v["cache_identity"] and v["no_compaction"] and not v["unaccepted"] and not v["continues"] and not v["cache_miss_calls"]
    ld = v["launch_deviation_max"]
    assert ld["ctx1"] <= 0.01 and ld["cw1"] <= 0.02 and ld["ctx2"] <= 0.025 and v["continuity_min"] >= m.CONTINUITY_MIN


@needs_score
def test_the_repair_of_deviation_1_is_recorded_and_valid():
    rep = _score()["m0"]["repair"]
    assert rep["n"] == m.N_REPAIR == 4 and rep["ok"] is True and rep["unaccepted"] == 0 and rep["continues"] == 0
    assert rep["ctx1_deviation_max"] <= 0.01 and rep["cw1_deviation_max"] <= 0.02 and rep["warm_cw1_median"] == 24288.0
    runs = json.loads(REPAIR.read_text())
    assert runs["model"] == m.MODEL and list(runs["batches"]) == [m.REPAIR_BATCH]
    assert runs["batches"][m.REPAIR_BATCH]["fixture"] == "confirm3"
    rows = runs["batches"][m.REPAIR_BATCH]["rows"]
    assert len(rows) == 4 and {r["task"] for r in rows} == {m.REPAIR_TASK} and sorted(r["label"] for r in rows) == list(m.REPAIR_ARMS)
    assert all(r["kind"] == "fresh" and r["accepted"] and r["continues"] == 0 and r["k"] >= 2 for r in rows)
    seen = m.r21.load_batches(RES)
    assert m.repair_check(m.load(RES), seen[m.BASE]) == rep
    used = [r for r in m.base_fresh(RES) if r["task"] == m.REPAIR_TASK]
    assert len(used) == 4 and sorted(r["label"] for r in used) == list(m.REPAIR_ARMS)  # the truth uses the four warm runs, not batch A's cold ones


@needs_score
def test_descriptive_block_is_consistent_with_the_gates():
    d = _score()["descriptive"]
    g = _score()["gates"]
    assert sorted(d["sessions"]) == list(m.LABELS)
    for s in d["sessions"].values():
        assert s["f_hat"] == pytest.approx(s["calls_grouped"] + m.C6 * s["carried_turns"]) and s["k6_error"] == pytest.approx(s["f_hat"] / s["truth"] - 1)
        assert s["k0_error"] == pytest.approx(s["calls_grouped"] / s["truth"] - 1)
    assert sum(s["carried_turns"] for s in d["sessions"].values()) == g["D1"]["n"] == 41
    assert [d["sessions"][k]["carried_turns"] for k in m.LABELS] == [11, 11, 1, 11, 7, 0]
    assert sum(1 for s in d["sessions"].values() if s["k6_error"] < 0) == 5  # one session over-estimates
    assert round(d["sessions"]["l1a"]["k6_error"], 4) == 0.2146 and round(d["sessions"]["l1a"]["truth"], 1) == 48.0 and round(d["sessions"]["l1a"]["f_hat"], 1) == 58.3
    assert max(abs(s["k6_error"]) for k in m.LABELS if k != "l1a" for s in [d["sessions"][k]]) < 0.11
    assert d["carried_by_position"]["1"] == 0.0
    sm = d["signed_median"]
    assert (round(sm["K6"], 3), round(sm["K0"], 3), round(sm["K6_early"], 3), round(sm["K6_late"], 3)) == (-0.052, -0.172, -0.045, -0.053)
    kinds = d["avoided_by_kind"]
    assert (kinds["early"]["carried"]["n"], kinds["late"]["carried"]["n"]) == (16, 25) and kinds["early"]["no_file_operation_or_read_only"]["n"] == 0


@needs_score
def test_stored_runs_are_the_registered_model_and_the_registered_size():
    runs = json.loads(RUNS.read_text())
    assert runs["model"] == m.MODEL == "claude-sonnet-5-5" and list(runs["batches"]) == [m.BATCH]
    rows = runs["batches"][m.BATCH]["rows"]
    assert len(rows) == 72 and runs["batches"][m.BATCH]["fixture"] == "confirm3"
    assert all(r["kind"] == "grouped" and r["batch"] == m.BATCH and r["pos"] in range(1, 13) and r["accepted"] and r["continues"] == 0 for r in rows)
    assert {r["session"] for r in rows} == set(m.LABELS)
    for lab, tasks in m.partitions().items():
        assert [r["task"] for r in sorted((r for r in rows if r["session"] == lab), key=lambda r: r["pos"])] == tasks


# --- privacy ----------------------------------------------------------------------------------------------------------
PRIVATE = re.compile(r"/home|/tmp|/root|session_[0-9A-Za-z]{6}|agent-[0-9a-f]{8}|transcript")


@pytest.mark.parametrize("path", [SCORE, RUNS, REPAIR])
def test_stored_files_hold_no_paths_or_session_identifiers(path):
    if not path.exists():
        pytest.skip("file not made yet")
    assert PRIVATE.search(path.read_text()) is None
