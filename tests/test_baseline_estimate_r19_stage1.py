"""Round 19, stage 1: the registered stop rule on synthetic rows, and the committed result recomputed from the committed rows."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r19 as r19
from bench.optimizer_lab import baseline_estimate_r19_stage1 as s1

ROOT = Path(__file__).resolve().parents[1]
RES_PATH = ROOT / "bench/optimizer_lab/results/baseline-estimate-r19-stage1.json"
RUNS_PATH = ROOT / "bench/optimizer_lab/results/baseline-estimate-r19-stage1-runs.json"
VARIANTS = ["fix1", "fix2", "fix3", "implement"]


def synth(calls, accepted=None):
    """24 fresh rows named t00..t23 and their manifest (variant by position, lines and failing tests growing)."""
    rows, manifest = [], {}
    for i, k in enumerate(calls):
        t = f"t{i:02d}"
        rows.append({"kind": "fresh", "task": t, "label": "r1", "session": None, "pos": None, "accepted": True if accepted is None else accepted[i],
                     "continues": 0, "k": k, "inp": 1000 * k, "cw": 2000 * k, "cr": 10000 * k, "out": 100 * k, "models": [r19.MODEL],
                     "misses": 0, "gap_max": 1.0})
        manifest[t] = {"variant": VARIANTS[i % 4], "lines": 100 + 50 * i, "failing_at_start": 1 + i % 3}
    return rows, manifest


MIXED = [2] * 12 + [4] * 6 + [8] * 6          # cv and p90/median above the registered limits
FLAT = [4] * 12 + [5] * 12                      # nearly constant calls


def test_mixed_calls_pass_and_flat_calls_stop_the_batch():
    rows, man = synth(MIXED)
    ok = s1.summarise(rows, man, 0)
    assert ok["go"] is True and ok["verdict"] == "GO to stage 2" and ok["stage1"]["h1"]["ok"] is True
    rows, man = synth(FLAT)
    flat = s1.summarise(rows, man, 0)
    assert flat["go"] is False and flat["verdict"].startswith("NOT INFORMATIVE (H1 failed)")


def test_more_than_six_reads_of_the_original_stop_the_batch_exactly_above_six():
    rows, man = synth(MIXED)
    assert s1.summarise(rows, man, 6)["go"] is True
    stopped = s1.summarise(rows, man, 7)
    assert stopped["go"] is False and "reads of the original" in stopped["verdict"] and "H1" not in stopped["verdict"]
    assert stopped["integrity"]["reads_of_installed_original"] == 7


def test_unaccepted_runs_stop_the_batch_above_six_and_are_named():
    rows, man = synth(MIXED, accepted=[False] * 7 + [True] * 17)
    out = s1.summarise(rows, man, 0)
    assert out["go"] is False and "too many unaccepted runs" in out["verdict"]
    rows, man = synth(MIXED, accepted=[False] * 6 + [True] * 18)
    assert s1.summarise(rows, man, 0)["go"] is True


def test_an_incomplete_stage_is_named():
    rows, man = synth(MIXED)
    out = s1.summarise(rows[:23], man, 0)
    assert out["go"] is False and "incomplete stage 1" in out["verdict"]


def test_call_summaries_by_variant_and_the_history_level():
    rows, man = synth(MIXED)
    out = s1.summarise(rows, man, 0)
    assert out["calls"]["all"]["n"] == 24 and out["calls"]["all"]["median"] == 3.0 and out["calls"]["all"]["min"] == 2.0 and out["calls"]["all"]["max"] == 8.0
    assert set(out["calls"]["by_variant"]) == set(VARIANTS) and all(v["n"] == 6 for v in out["calls"]["by_variant"].values())
    mean = sum(MIXED) / 24
    assert out["calls"]["mean_against_k_history"]["k_over_mean"] == pytest.approx(r19.K_HISTORY / mean, abs=1e-4)
    assert out["calls"]["corr_with_module_lines"] > 0.5            # the synthetic calls grow with the task index and so with the lines
    assert out["tokens_per_run"]["n"] == 24 and out["tokens_per_run"]["median"] == pytest.approx(13100 * 3.0)


def test_stored_result_is_the_summary_of_the_stored_rows():
    rows = json.loads(RUNS_PATH.read_text())["rows"]
    manifest = json.loads((r19.FIXTURE / "manifest.json").read_text())["tasks"]
    stored = json.loads(RES_PATH.read_text())
    assert s1.summarise(rows, manifest, stored["integrity"]["reads_of_installed_original"]) == stored
    assert len(rows) == 24 and {r["kind"] for r in rows} == {"fresh"} and sorted(r["task"] for r in rows) == sorted(manifest)


def test_stored_result_numbers_and_the_verdict():
    r = json.loads(RES_PATH.read_text())
    h1 = r["stage1"]["h1"]
    assert h1["cv"] == pytest.approx(0.2595, abs=5e-4) and h1["cv"] < r19.H1_CV
    assert h1["p90_over_median"] == pytest.approx(1.5) and h1["p90_over_median"] < r19.H1_RATIO and h1["ok"] is False
    assert (h1["min_calls"], h1["median_calls"], h1["max_calls"]) == (3.0, 4.0, 7.0)
    assert r["stage1"]["unaccepted"] == 0 and r["stage1"]["fresh_runs"] == 24 and r["go"] is False
    assert r["verdict"].startswith("NOT INFORMATIVE (H1 failed)")
    assert r["integrity"] == {"models": ["claude-sonnet-5-5"], "cache_misses": 0, "continue_messages": 0, "largest_cache_gap_tokens": 2.0,
                              "reads_of_installed_original": 0, "stop_if_reads_more_than": 6}
    assert r["spend_usd_scored_runs"] == pytest.approx(7.56, abs=0.005)
    assert r["calls"]["mean_against_k_history"]["k_over_mean"] == pytest.approx(1.0183, abs=5e-4)


def test_no_path_address_or_session_id_in_the_stored_files():
    for p in (RES_PATH, RUNS_PATH):
        text = p.read_text()
        assert not re.search(r"/home|/tmp|/root|@|agent-|session_", text), p.name


def test_the_verdict_names_only_the_reasons_that_apply():
    rows, man = synth(FLAT, accepted=[False] * 6 + [True] * 18)          # exactly 6 unaccepted: allowed, so only H1 is named
    out = s1.summarise(rows, man, 0)
    assert "H1 failed" in out["verdict"] and "unaccepted" not in out["verdict"] and "reads" not in out["verdict"]
    rows, man = synth(FLAT, accepted=[False] * 7 + [True] * 17)
    both = s1.summarise(rows, man, 7)["verdict"]
    assert all(x in both for x in ("H1 failed", "too many unaccepted runs", "reads of the original"))


def test_integrity_counts_sum_over_the_runs():
    rows, man = synth(MIXED)
    rows[0]["misses"], rows[5]["misses"] = 3, 4
    rows[2]["continues"], rows[9]["continues"] = 1, 2
    rows[7]["gap_max"] = 9.0
    rows[1]["models"] = [r19.MODEL, "other-model"]
    out = s1.summarise(rows, man, 0)["integrity"]
    assert (out["cache_misses"], out["continue_messages"], out["largest_cache_gap_tokens"]) == (7, 3, 9.0)
    assert out["models"] == sorted([r19.MODEL, "other-model"])
