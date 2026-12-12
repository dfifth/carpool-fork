"""Tests of the round 30 floor test, with hand-computed values."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
from _recompute import same

from bench.optimizer_lab import baseline_estimate_r29_real as r29
from bench.optimizer_lab import floor_r30 as fl

STORED = Path(fl.r29.RES) / "floor-r30.json"


def test_session_floor_by_hand():
    # one task, runs 8 and 12: variance 8, g = 5, f = 10; sd of one run sqrt(8)
    sd = math.sqrt(8.0)
    exp = 100 * max((1 - 5 / 10) - (1 - 5 / (10 - 1.645 * sd)), (1 - 5 / (10 + 1.645 * sd)) - (1 - 5 / 10))
    assert fl.session_floor(5.0, 10.0, [[8.0, 12.0]], 1) == pytest.approx(exp)
    assert fl.session_floor(5.0, 10.0, [[8.0, 12.0]], 1) > 0


def test_more_truth_runs_and_more_tasks_change_the_floor_the_right_way():
    one = fl.session_floor(5.0, 10.0, [[8.0, 12.0]], 1)
    two = fl.session_floor(5.0, 10.0, [[8.0, 12.0]], 2)
    assert two < one
    # two tasks of the same spread add their variances, so the relative noise is smaller than for one task of twice the cost
    assert fl.session_floor(10.0, 20.0, [[8.0, 12.0], [8.0, 12.0]], 1) < fl.session_floor(10.0, 20.0, [[16.0, 24.0]], 1)


def test_the_floor_is_zero_for_identical_solo_runs():
    assert fl.session_floor(5.0, 10.0, [[10.0, 10.0]], 1) == pytest.approx(0.0, abs=1e-9)


def test_pool_floor_uses_each_sessions_own_tasks():
    c = lambda x: {"calls": x, "total": x, "usd": x}
    pool = {"fresh": {"a": [c(8.0), c(12.0)], "b": [c(20.0), c(20.0)]},
            "sessions": [{"tasks": ["a"], "grouped": c(5.0)}, {"tasks": ["b"], "grouped": c(10.0)}]}
    out = fl.pool_floor(pool, "total", 1)
    assert out["sessions"] == 2 and out["max"] == pytest.approx(fl.session_floor(5.0, 10.0, [[8.0, 12.0]], 1)) and out["median"] == pytest.approx(out["max"] / 2)


def test_the_frozen_limits_and_runs():
    assert fl.LIMITS == {"usd": 15.0, "total": 25.0, "calls": 20.0} and fl.RUNS == (1, 2) and fl.Z90 == 1.645


def test_a_pool_whose_solo_runs_are_noisy_is_listed_as_impossible_and_a_quiet_one_is_not():
    c = lambda x: {"calls": x, "total": x, "usd": x}
    noisy = {"fresh": {"a": [c(1.0), c(40.0)]}, "sessions": [{"tasks": ["a"], "grouped": c(10.0)}] * 3}
    quiet = {"fresh": {"a": [c(20.0), c(20.5)]}, "sessions": [{"tasks": ["a"], "grouped": c(10.0)}] * 3}
    bad = fl.floors({k: noisy for k in r29.KINDS})
    assert len(bad["impossible_by_floor"]) == 3 * 3 * 2 and "confirm3 usd truth=1 run(s)" in bad["impossible_by_floor"]
    assert fl.floors({k: quiet for k in r29.KINDS})["impossible_by_floor"] == []


def test_the_rule_lists_a_floor_just_above_its_limit_and_not_one_below_it():
    c = lambda x: {"calls": x, "total": x, "usd": x}
    mid = {"fresh": {"a": [c(17.8), c(22.2)]}, "sessions": [{"tasks": ["a"], "grouped": c(10.0)}] * 3}   # floor about 17 points with one truth run
    out = fl.floors({k: mid for k in r29.KINDS})
    assert 15.0 < out["floor"]["confirm3"]["usd"]["1"]["median"] < 20.0 and out["floor"]["confirm3"]["usd"]["2"]["median"] < 15.0
    assert sorted(out["impossible_by_floor"]) == sorted(f"{k} usd truth=1 run(s)" for k in r29.KINDS)


@pytest.mark.skipif(not STORED.exists(), reason="floor file not stored yet")
def test_the_stored_floors_are_the_recomputed_ones_and_name_no_path():
    d = json.loads(STORED.read_text())
    assert same(json.loads(json.dumps(fl.floors(r29.load_pools()))), d)
    assert set(d["floor"]) == set(r29.KINDS) and d["impossible_by_floor"] == []
    text = STORED.read_text()
    assert not any(n in text for n in ("session_id", "/home", "/tmp", "agent-", "transcript"))
