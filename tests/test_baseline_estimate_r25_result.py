"""Round 25: the single scoring run recomputed from the committed rows, the registered validity rule applied to the stored result (NOT INFORMATIVE),
the numbers the findings text quotes, the stored runs, and the privacy of the stored files."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r19 as r19
from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import baseline_estimate_r25 as m

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench/optimizer_lab/results"
SCORE = RES / "baseline-estimate-r25.json"
RUNS = RES / m.RUNS_FILE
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
    assert (c["c6"], c["s_session"], c["z90"], c["seed"]) == (1.30, 0.10, 1.645, 25025)
    assert c["p1_limits"] == [0.10, 0.25] and c["p2_base"] == [0.15, 0.35] and c["half_width_max"] == 0.25
    assert (c["save_print"], c["save_high"], c["false_max"], c["detect_min"], c["min_cases"]) == (0.15, 0.25, 0.10, 0.60, 10)
    assert c["cover_min"] == pytest.approx(5 / 6) and c["gated_comparators"] == ["K0", "K2", "K4", "E10"]
    assert c["p6_limits"] == {"total": [0.15, 0.25], "usd": [0.12, 0.25]} and c["spend_cap_usd"] == 34.0
    assert (c["max_unaccepted"], c["stage1_min_accepted"], c["stage1_max_usd"], c["continuity_min"]) == (2, 16, 13.0, 0.98)


@needs_score
def test_registered_verdict_is_not_informative_because_the_call_2_launch_check_failed():
    d = _score()
    v = d["m0"]
    assert d["verdict"] == "NOT INFORMATIVE" and d["gates"]["verdict"] == "NOT INFORMATIVE" and d["gates"]["valid"] is False
    assert v["all_ok"] is False and v["launch_comparable"] is False
    # every other clause of the validity rule holds; only the call-2 context deviates, in sessions p3b and p1b
    assert v["complete"] and v["fresh_complete"] and v["cache_identity"] and v["no_compaction"]
    assert v["unaccepted_judged"] == v["unaccepted_fresh"] == v["continues"] == v["cache_miss_calls"] == 0
    ld = v["launch_deviation_max"]
    assert ld["ctx1"] <= r19.CTX1_TOL and ld["cw1"] <= r19.CW1_TOL and ld["ctx2"] > r19.CTX2_TOL == 0.025
    assert round(ld["ctx2"], 3) == 0.152 and v["continuity_min"] >= m.CONTINUITY_MIN


@needs_score
def test_the_verdict_follows_the_registered_rule_whatever_the_gate_numbers_are():
    g = _score()["gates"]
    flags = {"p1": g["P1"]["passes"], "p2": g["P2"]["passes"], "p3": g["P3"]["passes"], "p4": g["P4"]["passes"], "p5": g["P5"]["passes"], "p6": g["P6"]["passes"]}
    assert m.verdict_of(g["valid"], flags) == g["verdict"] == "NOT INFORMATIVE"
    assert m.verdict_of(g["valid"], {c: True for c in flags}) == "NOT INFORMATIVE"          # a pass on every gate would not rescue an invalid batch
    assert flags == {"p1": False, "p2": False, "p3": False, "p4": False, "p5": False, "p6": False}  # shown, not a verdict


@needs_score
def test_each_stored_gate_follows_its_registered_threshold():
    g = _score()["gates"]
    s = g["P1"]["stats"]
    assert g["P1"]["passes"] == (s["median"] <= m.P1_LIMITS[0] and s["max"] <= m.P1_LIMITS[1])
    lim = (max(m.P2_BASE[0], g["P2"]["aa"][0]), max(m.P2_BASE[1], g["P2"]["aa"][1]))
    assert g["P2"]["limits"] == list(lim) and g["P2"]["passes"] == (g["P2"]["stats"]["median"] <= lim[0] and g["P2"]["stats"]["p90"] <= lim[1])
    p3 = g["P3"]
    assert p3["false_passes"] == (p3["n_low"] >= m.r23.MIN_CASES and p3["false_share"] <= m.r23.FALSE_MAX)
    assert p3["detect_passes"] == (p3["n_high"] >= m.r23.MIN_CASES and p3["detect_share"] >= m.r23.DETECT_MIN)
    assert g["P4"]["passes"] == (g["P4"]["coverage"] >= m.COVER_MIN - 1e-9 and g["P4"]["half_width"] <= m.HALF_WIDTH_MAX)
    p5 = g["P5"]
    assert p5["gated"] == list(m.GATED) and "E0h" not in p5["beats"]
    assert p5["beats"] == {e: s["median"] < p5["comparators"][e]["median"] for e in m.GATED} and p5["passes"] == all(p5["beats"].values())
    assert g["P6"]["passes"] == all(g["P6"]["priced"][q]["median"] <= m.P6_LIMITS[q][0] and g["P6"]["priced"][q]["max"] <= m.P6_LIMITS[q][1] for q in ("total", "usd"))


@needs_score
def test_the_numbers_the_findings_text_quotes():
    g = _score()["gates"]
    assert (round(g["P1"]["stats"]["median"], 3), round(g["P1"]["stats"]["max"], 3), g["P1"]["stats"]["n"]) == (0.133, 0.318, 6)
    assert (round(g["P2"]["stats"]["median"], 3), round(g["P2"]["stats"]["p90"], 3), g["P2"]["stats"]["n"]) == (0.156, 0.392, 30)
    assert [round(x, 3) for x in g["P2"]["aa"]] == [0.056, 0.268]
    assert (g["P3"]["n_low"], g["P3"]["n_high"]) == (15, 12) and round(g["P3"]["false_share"], 3) == 0.267 and g["P3"]["detect_share"] == 0.25
    assert g["P4"]["coverage"] == pytest.approx(4 / 6) and round(g["P4"]["half_width"], 3) == 0.179
    p5 = g["P5"]["comparators"]
    assert [round(p5[e]["median"], 3) for e in ("K0", "K2", "E10", "E0h")] == [0.132, 0.144, 0.206, 0.088]
    assert g["P5"]["beats"] == {"K0": False, "K2": True, "K4": True, "E10": True}
    pr = g["P6"]["priced"]
    assert (round(pr["total"]["median"], 3), round(pr["total"]["max"], 3)) == (0.127, 0.310) and (round(pr["usd"]["median"], 3), round(pr["usd"]["max"], 3)) == (0.063, 0.119)
    r = g["reported"]
    assert (round(r["D1"]["mean"], 3), r["D1"]["n"], r["D1"]["in_range"]) == (0.688, 8, False)
    assert round(r["D2"]["corr"], 3) == -0.095 and (round(r["D3"]["mean"], 3), r["D3"]["n"], r["D3"]["in_range"]) == (0.932, 22, False)


@needs_score
def test_the_stored_design_is_the_registered_one():
    d = _score()
    assert d["gates"]["P1"]["stats"]["n"] == d["gates"]["P4"]["n_sessions"] == 6 and d["gates"]["P2"]["stats"]["n"] == 30
    assert d["partitions"] == _norm(m.partitions()) and sorted(d["partitions"]) == list(m.LABELS)
    assert all(len(tasks) == m.N_POS == 6 for tasks in d["partitions"].values())
    ds = d["descriptive"]
    assert sorted(ds["sessions"]) == list(m.LABELS) and ds["carried_by_position"]["1"] == ds["carried_by_position"]["2"] == 0.0
    for s in ds["sessions"].values():
        assert s["f_hat"] == pytest.approx(s["calls_grouped"] + m.C6 * s["carried_turns"]) and s["k6_error"] == pytest.approx(s["f_hat"] / s["truth"] - 1)
        assert s["k0_error"] == pytest.approx(s["calls_grouped"] / s["truth"] - 1)
    assert sum(s["carried_turns"] for s in ds["sessions"].values()) == _score()["gates"]["reported"]["D1"]["n"] == 8
    assert ds["fresh"]["runs"] == 36 and round(ds["fresh"]["calls_mean"], 2) == 5.0


@needs_score
def test_stored_runs_are_the_registered_model_size_and_cost():
    runs = json.loads(RUNS.read_text())
    assert runs["model"] == m.MODEL == "claude-sonnet-5-5" and sorted(runs["batches"]) == ["F1", "F2", "S"]
    rows = {b: v["rows"] for b, v in runs["batches"].items()}
    assert (len(rows["F1"]), len(rows["F2"]), len(rows["S"])) == (18, 18, 36)
    assert all(r["accepted"] and r["continues"] == 0 for b in rows.values() for r in b)
    assert all(r["kind"] == "fresh" for b in ("F1", "F2") for r in rows[b]) and all(r["kind"] == "grouped" and r["pos"] in range(1, 7) for r in rows["S"])
    for lab, tasks in m.partitions().items():
        assert [r["task"] for r in sorted((r for r in rows["S"] if r["session"] == lab), key=lambda r: r["pos"])] == tasks
    usd = {b: sum(m.r13.usd_of(r["inp"] + r["cw"], r["cr"], r["out"]) for r in v) for b, v in rows.items()}
    assert [round(usd[b], 2) for b in ("F1", "F2", "S")] == [5.97, 5.74, 6.40] and round(sum(usd.values()), 2) == 18.11 <= m.SPEND_CAP


# --- privacy ----------------------------------------------------------------------------------------------------------
PRIVATE = re.compile(r"/home|/tmp|/root|session_[0-9A-Za-z]{16,}|agent-[0-9a-f]{8}|transcript|scratchpad")


@pytest.mark.parametrize("path", [SCORE, RUNS, RES / "baseline-estimate-r25-posthoc.json"])
def test_stored_files_hold_no_paths_or_session_identifiers(path):
    if not path.exists():
        pytest.skip("file not made yet")
    assert PRIVATE.search(path.read_text()) is None
