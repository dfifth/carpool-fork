"""Tests of round 30 cycle 2 (candidate B), with hand-computed values."""
import json
from pathlib import Path

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r25 as r25
from bench.optimizer_lab import cycle2_b_r30 as b

STORED = Path(r25.RES) / "cycle2-b-r30.json"


def sess(family, name, g, f, fhat):
    return {"family": family, "session": name, "g": {c: g for c in b.CURRENCIES}, "f": {c: f for c in b.CURRENCIES}, "fhat": {c: fhat for c in b.CURRENCIES}}


def test_saving_is_one_minus_the_ratio_in_percent():
    assert b.saving(4.0, 10.0) == pytest.approx(60.0) and b.saving(15.0, 10.0) == pytest.approx(-50.0)


def test_the_error_bound_is_the_90th_percentile_of_the_other_families_absolute_errors():
    ss = [sess("confirm3", "a", 1, 10, 11), sess("confirm3", "b", 1, 10, 9), sess("spread20", "c", 1, 10, 13), sess("packages", "d", 1, 10, 10),
          sess("packages", "e", 1, 10, 14)]
    others = [0.1, 0.1, 0.3, 0.0, 0.4]
    assert b.error_bound(ss, "confirm3", "usd") == pytest.approx(np.percentile([0.3, 0.0, 0.4], 90))
    assert b.error_bound(ss, "packages", "usd") == pytest.approx(np.percentile([0.1, 0.1, 0.3], 90))
    assert b.error_bound(ss, "spread20", "calls") == pytest.approx(np.percentile([0.1, 0.1, 0.0, 0.4], 90))
    assert len(others) == 5


def test_the_range_by_hand_and_an_unbounded_error():
    lo, hi = b.session_range(4.0, 10.0, 0.2)         # f in [10/1.2, 10/0.8]; saving 1 - 4 * 1.2 / 10 = 52, 1 - 4 * 0.8 / 10 = 68
    assert (lo, hi) == (pytest.approx(52.0), pytest.approx(68.0))
    lo2, hi2 = b.session_range(4.0, 10.0, 1.0)
    assert lo2 == -np.inf and hi2 == pytest.approx(100.0)
    assert b.session_range(4.0, 10.0, 0.0) == (pytest.approx(60.0), pytest.approx(60.0))


def test_score_scores_each_session_with_the_other_families_bound():
    ss = [sess("confirm3", "a", 4, 10, 10), sess("spread20", "b", 4, 10, 12), sess("packages", "c", 4, 10, 9)]
    res = b.score(ss)
    assert res["sessions"] == 3 and res["per_family"] == {"confirm3": 1, "spread20": 1, "packages": 1}
    v = res["currencies"]["usd"]
    e_a = np.percentile([0.2, 0.1], 90)                        # sessions b and c: |12/10 - 1|, |9/10 - 1|
    lo, hi = b.session_range(4.0, 10.0, float(e_a))
    row_a = next(r for r in v["rows"] if r["session"] == "a")
    assert row_a["e"] == pytest.approx(e_a) and row_a["low_pct"] == pytest.approx(lo) and row_a["high_pct"] == pytest.approx(hi)
    assert row_a["truth_pct"] == pytest.approx(60.0) and row_a["point_pct"] == pytest.approx(60.0)
    row_b = next(r for r in v["rows"] if r["session"] == "b")
    assert row_b["point_pct"] == pytest.approx(100 * (1 - 4 / 12)) and row_b["truth_pct"] == pytest.approx(60.0)
    assert v["median_half_width"] == pytest.approx(np.median([max(r["point_pct"] - r["low_pct"], r["high_pct"] - r["point_pct"]) for r in v["rows"]]))
    assert v["coverage"] == pytest.approx(np.mean([r["low_pct"] <= r["truth_pct"] <= r["high_pct"] for r in v["rows"]]))
    assert set(v["coverage_by_family"]) == set(b.FAMILIES)


def test_a_session_outside_its_range_lowers_the_coverage():
    ss = [sess("confirm3", "a", 4, 10, 10), sess("confirm3", "a2", 4, 10, 10), sess("spread20", "b", 4, 10, 10.1), sess("packages", "c", 4, 10, 10.05)]
    ss.append(sess("packages", "far", 4, 10, 20.0))      # f 2x too high: its own range from small errors misses the truth
    res = b.score(ss)["currencies"]["usd"]
    far = next(r for r in res["rows"] if r["session"] == "far")
    assert not (far["low_pct"] <= far["truth_pct"] <= far["high_pct"]) and res["coverage"] < 1.0


def test_a_bound_of_one_or_more_makes_the_range_unbounded_below_and_the_half_width_infinite():
    ss = [sess("confirm3", "a", 4, 10, 30), sess("spread20", "b", 4, 10, 30), sess("packages", "c", 4, 10, 30)]
    v = b.score(ss)["currencies"]["usd"]
    assert all(r["e"] == pytest.approx(2.0) and r["low_pct"] == -np.inf for r in v["rows"]) and v["median_half_width"] == np.inf and v["coverage"] == 1.0


def test_a_perfect_estimate_is_inside_its_zero_width_range():
    ss = [sess("confirm3", "a", 4, 10, 10), sess("spread20", "b", 5, 10, 10), sess("packages", "c", 6, 10, 10)]
    v = b.score(ss)["currencies"]["usd"]
    assert v["coverage"] == 1.0 and v["median_half_width"] == 0.0 and all(r["low_pct"] == r["high_pct"] == r["truth_pct"] for r in v["rows"])


def test_the_collected_totals_are_the_sums_over_the_judged_turns_of_the_stored_rows():
    rows = r25.load()
    rec = {r["session"]: r for r in r25.session_records(rows)}
    sess_rows = b.r13.session_rows(rows)
    for s in (x for x in b.collect() if x["family"] == "packages"):
        judged = [r for r in sess_rows[s["session"]] if r["pos"] >= 2]
        assert s["g"]["total"] == pytest.approx(sum(r["inp"] + r["cw"] + r["cr"] + r["out"] for r in judged))
        assert s["f"]["calls"] == pytest.approx(float(np.sum(rec[s["session"]]["truth_t"]))) and s["f"]["calls"] != s["fhat"]["calls"]


def res_with(cov=0.9, hw=10.0):
    return {"currencies": {c: {"coverage": cov, "median_half_width": hw} for c in b.CURRENCIES}}


def test_verdict_boundaries_are_inclusive_and_name_the_failures():
    r = res_with(cov=0.85, hw=15.0)
    r["currencies"]["total"]["median_half_width"] = 25.0
    r["currencies"]["calls"]["median_half_width"] = 20.0
    assert b.verdict(r) == {"go": ["calls", "total", "usd"], "failed": []}
    r2 = res_with()
    r2["currencies"]["usd"]["coverage"] = 0.849
    r2["currencies"]["total"]["median_half_width"] = 25.1
    r2["currencies"]["calls"]["median_half_width"] = float("nan")
    assert b.verdict(r2) == {"go": [], "failed": ["coverage usd", "width calls", "width total"]}


def test_the_registered_constants():
    assert (b.E_PERCENTILE, b.COVERAGE_FLOOR) == (90, 0.85) and b.LIMITS == {"usd": 15.0, "total": 25.0, "calls": 20.0}
    assert b.FAMILIES == ("confirm3", "spread20", "packages") and b.CURRENCIES == ("calls", "total", "usd")


def test_the_collected_sessions_are_the_24_stored_ones_and_reproduce_the_stored_errors():
    ss = b.collect()
    assert {f: sum(s["family"] == f for s in ss) for f in b.FAMILIES} == {"confirm3": 14, "spread20": 4, "packages": 6}
    rec = {r["session"]: r for r in r25.session_records(r25.load())}
    for s in (x for x in ss if x["family"] == "packages"):
        assert s["fhat"]["usd"] / s["f"]["usd"] - 1.0 == pytest.approx(rec[s["session"]]["priced"]["usd"])
        assert s["fhat"]["calls"] == pytest.approx(float(np.sum(rec[s["session"]]["f_hat"]))) and s["g"]["calls"] == pytest.approx(float(np.sum(rec[s["session"]]["k"])))
        assert 0.0 < s["g"]["usd"] < s["f"]["usd"]       # Carpool was cheaper in dollars in every real-package session


@pytest.mark.skipif(not STORED.exists(), reason="the run is not stored yet")
def test_the_stored_result_has_the_verdict_the_gates_give_and_no_path():
    d = json.loads(STORED.read_text())
    assert d["sessions"] == 24 and json.loads(json.dumps(b.verdict(d))) == d["verdict"]
    text = STORED.read_text()
    assert not any(n in text for n in ("session_id", "/home", "/tmp", "agent-", "transcript"))
