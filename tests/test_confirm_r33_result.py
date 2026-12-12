"""Round 33's stored result: valid, NO GO for calls (width) and dollars (coverage), with the registered constants and the spend."""
from __future__ import annotations

import json

import pytest

from bench.optimizer_lab import confirm_r33 as cr


def stored():
    return json.loads((cr.RES / "confirm-r33.json").read_text())


def test_the_verdict_and_why():
    r = stored()
    assert r["verdict"] == {"calls": "NO GO", "usd": "NO GO", "valid": True}
    assert r["gate"]["calls"] == {"valid": True, "enough_sessions": True, "coverage_ok": True, "width_ok": False, "go": False}
    assert r["gate"]["usd"] == {"valid": True, "enough_sessions": True, "coverage_ok": False, "width_ok": True, "go": False}
    assert (r["calls"]["inside"], round(r["calls"]["median_half_width"], 1)) == (7, 21.0)
    assert (r["usd"]["inside"], round(r["usd"]["median_half_width"], 1), round(r["usd"]["median_abs_point_error"], 1)) == (4, 14.2, 14.0)
    over = [x["point_pct"] - x["truth_pct"] for x in r["usd"]["rows"]]
    assert sum(v > 0 for v in over) == 6 and sorted(over)[3] + sorted(over)[4] == pytest.approx(2 * 14.0, abs=0.2)


def test_validity_and_the_constants():
    r = stored()
    assert r["m0"]["all_ok"] is True and r["m0"]["unaccepted_fresh"] == 0 and r["m0"]["unaccepted_judged"] == 0
    c = r["constants"]
    assert (c["s0"], c["v_r"], c["f_bias_usd"], c["f_vs_usd"], c["f_ncal"], c["limits"]) == (0.320874, 0.02322, 0.165, 0.0087, 12, {"calls": 20.0, "usd": 15.0})
    assert r["calls"]["n_sessions"] == r["usd"]["n_sessions"] == 8 and r["calls"]["n_packages"] == 4


def test_measured_savings_and_spend():
    r = stored()
    ms = r["descriptive"]["measured_saving_pct"]
    assert round(min(ms["usd"].values()), 1) == -2.7 and round(max(ms["usd"].values()), 1) == 26.8
    assert round(max(ms["total"].values()), 1) == -52.6 and round(min(ms["total"].values()), 1) == -110.0
    assert round(min(ms["calls"].values()), 1) == -41.2 and round(max(ms["calls"].values()), 1) == 8.0
    sp = json.loads((cr.RES / "confirm-r33-runs.json").read_text())["spend_usd"]
    assert (sp["round_total"], sp["loop_total_before"], sp["loop_total_after"]) == (3.0127, 15.6564, 18.6691)


def test_no_private_text_in_the_stored_files():
    for name in ("confirm-r33.json", "confirm-r33-runs.json"):
        text = (cr.RES / name).read_text()
        for banned in ("/tmp/", "/home/", "scratchpad", "transcript", "session_0", "sk-ant"):
            assert banned not in text
