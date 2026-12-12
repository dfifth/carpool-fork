"""The stored free-test result of candidate D (round 30, cycle 4): verdict, consistency and privacy."""
import json
from pathlib import Path

import pytest

RES = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "cycle4-d-r30.json"


@pytest.fixture(scope="module")
def res():
    return json.loads(RES.read_text())


def test_verdict_both_currencies_closed(res):
    assert res["verdict"] == {"go": [], "failed": ["coverage total", "coverage usd", "width total"]}
    c = res["currencies"]
    assert (c["total"]["inside"], c["usd"]["inside"]) == (30, 30)
    assert c["total"]["median_half_width"] == pytest.approx(28.79, abs=0.01)
    assert c["usd"]["median_half_width"] == pytest.approx(10.93, abs=0.01)
    assert res["sessions"] == 36


def test_rows_are_consistent(res):
    for v in res["currencies"].values():
        assert len(v["rows"]) == 36 and sum(r["inside"] for r in v["rows"]) == v["inside"]
        for r in v["rows"]:
            assert r["low_pct"] <= r["point_pct"] <= r["high_pct"]
            assert r["inside"] == (r["low_pct"] <= r["truth_pct"] <= r["high_pct"])


def test_no_private_strings():
    text = RES.read_text()
    for bad in ("/tmp", "/home", "/root", "sk-ant", "apirun", "transcript", "session_01"):
        assert bad not in text
