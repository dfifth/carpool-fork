"""Cycle 6 as stored: F passes the free test for dollars (7 of 8, half-width 14.3) and fails for total tokens."""
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "cycle6-f-r31.json"


def test_verdict_and_numbers():
    d = json.loads(RES.read_text())
    assert d["verdict"] == {"go": ["usd"], "failed": ["coverage total", "width total"]}
    u, t = d["currencies"]["usd"], d["currencies"]["total"]
    assert (u["inside"], round(u["median_half_width"], 1), round(u["median_abs_point_error"], 1)) == (7, 14.3, 9.3)
    assert (t["inside"], round(t["median_half_width"], 1)) == (5, 36.0)
    assert d["sessions"] == 8 and d["calibration"]["n_cal"] == 12
    assert round(d["calibration"]["b"]["usd"], 3) == 0.165 and round(d["calibration"]["b"]["total"], 3) == 0.056
    assert sum(r["point_pct"] > r["truth_pct"] for r in u["rows"]) == 5


def test_no_private_strings():
    text = RES.read_text()
    assert not any(b in text for b in ("/tmp/", "/home/", "/root", "sk-ant", "transcript"))
