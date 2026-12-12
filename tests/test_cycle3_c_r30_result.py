"""The stored free-test result of candidate C (round 30, cycle 3): shape, verdict and privacy."""
import json
from pathlib import Path

import pytest

RES = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "cycle3-c-r30.json"


@pytest.fixture(scope="module")
def res():
    return json.loads(RES.read_text())


def test_the_free_test_covers_36_sessions_in_four_families(res):
    assert res["sessions"] == 36
    assert res["per_family"] == {"confirm3": 14, "spread20": 4, "packages": 6, "pkgs30": 12}
    for v in res["currencies"].values():
        assert len(v["rows"]) == 36


def test_the_verdict_is_calls_go_and_the_other_two_closed(res):
    assert res["verdict"] == {"go": ["calls"], "failed": ["coverage total", "coverage usd", "width total"]}
    c = res["currencies"]
    assert (c["calls"]["inside"], c["total"]["inside"], c["usd"]["inside"]) == (31, 30, 28)
    assert c["calls"]["median_half_width"] == pytest.approx(19.69, abs=0.01)
    assert c["total"]["median_half_width"] == pytest.approx(28.87, abs=0.01)
    assert c["usd"]["median_half_width"] == pytest.approx(8.08, abs=0.01)


def test_rows_are_consistent(res):
    for v in res["currencies"].values():
        assert sum(r["inside"] for r in v["rows"]) == v["inside"]
        for r in v["rows"]:
            assert r["low_pct"] <= r["point_pct"] <= r["high_pct"]
            assert r["inside"] == (r["low_pct"] <= r["truth_pct"] <= r["high_pct"])


def test_no_private_strings():
    text = RES.read_text()
    for bad in ("/tmp", "/home", "/root", "sk-ant", "apirun", "transcript", "session_01"):
        assert bad not in text
