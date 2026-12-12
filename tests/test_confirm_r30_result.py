"""The stored result of the round 30 confirmation (candidate B on four new packages): recomputed from the stored rows, and the numbers the findings quote."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bench.optimizer_lab import confirm_r30 as m

RES = Path(m.RES)
FINAL = json.loads((RES / "confirm-r30.json").read_text())
PASS1 = json.loads((RES / "confirm-r30-pass1.json").read_text())
RUNS = json.loads((RES / m.RUNS_FILE).read_text())


def test_the_stored_result_is_what_the_scoring_code_gives_on_the_stored_rows():
    again = json.loads(json.dumps(m.score(), default=float))
    assert again == FINAL
    assert FINAL["verdict"] == {"valid": True, "closed": [], "failed": ["calls", "total", "usd"]} and FINAL["replaced_sessions"] == ["p1a", "p2c"]


def test_the_stored_rows_have_the_registered_design_and_no_private_text():
    b = RUNS["batches"]
    assert {k: len(v["rows"]) for k, v in b.items()} == {"F1": 24, "F2": 24, "S": 72, "R": 12}
    assert sorted({r["label"] for r in b["R"]["rows"]}) == ["session-p1as", "session-p2cs"] and all(r["accepted"] for v in b.values() for r in v["rows"])
    sp = RUNS["spend_usd"]                      # corrected 2026-12-12: the CLI reports a resumed conversation's running total
    parts = ("solo_stages_0_and_1", "sessions_stage_2", "aborted_first_rerun_attempt", "second_rerun_attempt")
    assert sum(sp[k] for k in parts) == pytest.approx(sp["ledger_total"], abs=3e-4) and sp["ledger_total"] == 4.6020      # parts rounded to 4 decimals
    assert sp["loop_total"] == pytest.approx(sp["ledger_total"] + sp["earlier_test_invocations"], abs=1e-4) == 4.6167 and sp["loop_total"] < 20.0
    assert sp["as_logged_before_correction"]["loop_total"] == pytest.approx(11.8521)
    text = json.dumps(RUNS) + json.dumps(FINAL) + json.dumps(PASS1)
    for bad in ("/tmp", "/home", "/root", "sk-ant", "apirun", "transcript", "session_01"):
        assert bad not in text


def test_the_first_scoring_run_was_invalid_only_because_of_the_launch_check_of_two_sessions():
    m1 = PASS1["m0"]
    assert PASS1["verdict"]["valid"] is False and m1["launch_comparable"] is False and m1["launch_deviation_max"]["ctx2"] == pytest.approx(0.505771)
    assert m1["complete"] and m1["fresh_complete"] and m1["cache_identity"] and m1["no_compaction"] and m1["unaccepted_judged"] == 0 and m1["unaccepted_fresh"] == 0
    assert FINAL["m0"]["all_ok"] and FINAL["m0"]["launch_deviation_max"]["ctx2"] < 0.001 and FINAL["m0"]["cache_miss_calls"] == 0
    rows = [r for v in RUNS["batches"].values() for r in v["rows"]]
    bad = sorted({r["session"] for r in RUNS["batches"]["S"]["rows"] if r["pos"] == 1 and abs(r["ctx2"] / np.median([x["ctx2"] for x in RUNS["batches"]["F1"]["rows"] + RUNS["batches"]["F2"]["rows"] if x["task"] == r["task"]]) - 1) > 0.025})
    assert bad == ["p1a", "p2c"] and len(rows) == 132


def test_the_numbers_the_findings_quote():
    cur = FINAL["currencies"]
    assert [(c, cur[c]["inside"], cur[c]["n_sessions"], cur[c]["n_packages"]) for c in ("calls", "total", "usd")] == [("calls", 10, 12, 4), ("total", 8, 12, 4), ("usd", 7, 12, 4)]
    assert cur["calls"]["median_half_width"] == pytest.approx(19.31, abs=0.01) and cur["total"]["median_half_width"] == pytest.approx(32.30, abs=0.01)
    assert cur["usd"]["median_half_width"] == pytest.approx(9.45, abs=0.01)
    assert [cur[c]["median_abs_point_error"] for c in ("calls", "total", "usd")] == pytest.approx([11.36, 18.91, 7.22], abs=0.01)
    out = {c: [r["session"] for r in cur[c]["rows"] if not r["inside"]] for c in cur}
    assert out == {"calls": ["p3b", "p3c"], "total": ["p1a", "p2a", "p3b", "p3c"], "usd": ["p1a", "p2a", "p2c", "p3b", "p3c"]}
    assert cur["calls"]["coverage_by_package"] == {"einops": 1.0, "jeepney": 1.0, "networkx": pytest.approx(1 / 3), "referencing": 1.0}
    g = FINAL["gate"]
    assert all(g[c]["enough_sessions"] and not g[c]["coverage_ok"] and not g[c]["go"] for c in g)
    assert [g[c]["width_ok"] for c in ("calls", "total", "usd")] == [True, False, True]
    p1 = PASS1["currencies"]
    assert [p1[c]["inside"] for c in ("calls", "total", "usd")] == [10, 7, 7] and PASS1["gate"]["usd"]["go"] is False


def test_the_error_of_the_replayed_cost_on_the_new_packages_against_the_frozen_bound():
    ss = m.sessions_of(m.load())
    got = {c: float(np.quantile([abs(s["fhat"][c] / s["f"][c] - 1) for s in ss], 0.9)) for c in m.CURRENCIES}
    assert got["calls"] == pytest.approx(0.254, abs=0.001) and got["total"] == pytest.approx(0.377, abs=0.001) and got["usd"] == pytest.approx(0.293, abs=0.001)
    assert all(got[c] > m.E_REGISTERED[c] for c in m.CURRENCIES)
    by_pkg = {p: float(np.mean([s["fhat"]["usd"] / s["f"]["usd"] - 1 for s in ss if s["package"] == p])) for p in ("einops", "jeepney", "networkx", "referencing")}
    assert by_pkg["jeepney"] == pytest.approx(0.249, abs=0.001) and by_pkg["networkx"] == pytest.approx(-0.175, abs=0.001)
    rows = m.load()
    fresh = [r for r in rows if r["kind"] == "fresh"]
    judged = [r for r in rows if r["kind"] == "grouped" and r["pos"] >= 2]
    ratio = {p: np.mean([r["k"] for r in judged if m.package_of(r["task"]) == p]) / np.mean([r["k"] for r in fresh if m.package_of(r["task"]) == p]) for p in by_pkg}
    assert [round(float(ratio[p]), 2) for p in ("einops", "jeepney", "networkx", "referencing")] == [1.01, 1.09, 0.81, 0.86]
