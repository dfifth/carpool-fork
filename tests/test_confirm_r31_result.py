"""Round 31 as stored: invalid under M0 (launch clause), so no GO; the descriptive numbers the findings quote."""
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results"


def load(name):
    return json.loads((RES / name).read_text())


def test_round_31_is_invalid_on_the_launch_clause_only():
    m = load("confirm-r31.json")["m0"]
    assert m["all_ok"] is False and m["launch_comparable"] is False
    assert all(m[k] for k in ("complete", "fresh_complete", "cache_identity", "no_compaction"))
    assert m["unaccepted_fresh"] == 0 and m["unaccepted_judged"] == 0
    assert round(m["launch_deviation_max"]["ctx2"], 3) == 0.159 and m["launch_deviation_max"]["ctx1"] < 0.001


def test_no_go_and_the_descriptive_calls_numbers():
    d = load("confirm-r31.json")
    assert d["verdict"] == {"calls": "NO GO", "valid": False}
    c = d["calls"]
    assert (c["inside"], c["n_sessions"], c["n_packages"]) == (5, 8, 4) and round(c["median_half_width"], 1) == 21.3
    assert d["visibility"] == {"judged_turns": 40, "with_carried": 0}
    ms = d["descriptive"]["measured_saving_pct"]
    assert all(v > 0 for v in ms["usd"].values()) and all(v < 0 for v in ms["total"].values())


def test_cycle_5_is_invalid_and_its_descriptive_numbers():
    e = load("cycle5-e-r31.json")
    assert e["verdict"] == {"valid": False, "go": [], "failed": ["total", "usd"]}
    assert e["currencies"]["usd"]["inside"] == 8 and round(e["currencies"]["usd"]["median_half_width"], 1) == 47.1
    assert e["currencies"]["total"]["inside"] == 6 and round(e["currencies"]["total"]["median_half_width"], 1) == 42.1


def test_spend_and_privacy():
    r = load("confirm-r31-runs.json")
    assert r["spend_usd"]["round_total"] == 4.9001 and r["spend_usd"]["loop_total_after"] == 9.5168
    for name in ("confirm-r31-runs.json", "confirm-r31.json", "cycle5-e-r31.json"):
        text = (RES / name).read_text()
        assert not any(b in text for b in ("/tmp/", "/home/", "/root", "sk-ant", "transcript"))
