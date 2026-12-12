"""Synthetic tests for round 16 (addendum Q): the frozen constants, the batch-C partition and its seed rule, the history-only
level K = 4.625, E8 at 0.72, the pooled false-saving count, the sensitivity table and the INVALID path."""
from __future__ import annotations

import copy
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r14 as r14
from bench.optimizer_lab import baseline_estimate_r15 as r15
from bench.optimizer_lab import baseline_estimate_r16 as m
from tests.test_baseline_estimate_r13 import TASK_IDS, make_calls, row

B_RUNS = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "baseline-estimate-r15-runs.json"


def build16(kg=None, seed=None):
    """24 tasks x 4 fresh runs (five calls) and four batch-C sessions; the grouped call count of task i at position pos is kg(i, pos)."""
    rows = []
    for i, t in enumerate(TASK_IDS):
        h = 600 + 10 * i
        for r in range(r13.FRESH_PER_TASK):
            rows.append(row("fresh", t, f"default{r}", make_calls(5, [h] * 4)))
    for label, tasks in m.partition_c(TASK_IDS, seed).items():
        prev = None
        for pos, t in enumerate(tasks, 1):
            i = TASK_IDS.index(t)
            h = 600 + 10 * i
            k = kg(i, pos) if kg else 5
            calls = make_calls(k, [h] * (k - 1), prev, out=300)
            rows.append(row("grouped", t, f"session-{label}", calls, prev, session=label, pos=pos))
            prev = rows[-1]["ctx_last"]
    return {"label": "synthetic", "rows": rows}


@pytest.fixture(scope="module")
def b_rows():
    return json.loads(B_RUNS.read_text())["rows"]


# --- frozen constants -------------------------------------------------------------------------------------
def test_constants_are_the_registered_ones():
    assert m.FIRST_CALLS_A_B == r15.A_HISTORY_FIRST_CALLS + (5, 5, 5, 4)
    assert m.K_HISTORY == 4.625 and np.mean(m.FIRST_CALLS_A_B) == m.K_HISTORY
    assert m.RHO_E8 == 0.72 and abs(m.RHO_E8 - (0.775 + 0.670) / 2) < 0.005
    assert m.LABELS == ("c1", "c2", "c3", "c4") and m.SEED_START == 20261301 and m.MAX_OVERLAP == 3
    assert m.JUDGED == ("E9", "E9a", "E8", "E2") and m.PRIMARY == "E9"
    assert r15.LAMBDA_K == 0.2 and (r15.CTX1_TOL, r15.CW1_TOL, r15.CTX2_TOL) == (0.01, 0.02, 0.025)
    assert m.SENSITIVITY_K == (4.25, 4.5, 4.625, 4.75)


def test_the_level_is_not_the_fresh_mean(b_rows):
    fresh = np.mean([r["k"] for r in b_rows if r["kind"] == "fresh"])
    assert m.K_HISTORY / fresh - 1 == pytest.approx(0.0397, abs=1e-3)          # 4% above it: not a favourable choice


# --- the partition ----------------------------------------------------------------------------------------
def test_partition_c_is_the_first_valid_seed_and_differs_everywhere_from_a_and_b():
    tasks = TASK_IDS
    seed = m.find_seed(tasks)
    earlier = m.earlier_partitions(tasks)
    assert len(earlier) == 8 and all(len(s) == 6 for s in earlier)
    assert seed >= m.SEED_START and m.partition_ok(r13.partition(sorted(tasks), seed), earlier)
    assert not any(m.partition_ok(r13.partition(sorted(tasks), s), earlier) for s in range(m.SEED_START, seed))   # the first one
    assert m.find_seed(tasks, start=seed) == seed                          # the start itself is a candidate
    blocks = r13.partition(sorted(tasks), seed)
    assert m.partition_c(tasks) == {"c1": blocks[0], "c2": blocks[1], "c3": blocks[2], "c4": blocks[3]}
    other = r13.partition(sorted(tasks), m.SEED_START)                     # an explicit seed is used as given
    assert list(m.partition_c(tasks, m.SEED_START).values()) == other
    parts = m.partition_c(tasks)
    assert list(parts) == ["c1", "c2", "c3", "c4"] and sorted(x for p in parts.values() for x in p) == sorted(tasks)
    assert parts == m.partition_c(list(reversed(tasks))) == m.partition_c(tasks, seed)          # input order is irrelevant
    pos_a, pos_b, pos_c = (m._positions(earlier[:4]), m._positions(earlier[4:]), m._positions(list(parts.values())))
    assert all(pos_c[t] != pos_a[t] and pos_c[t] != pos_b[t] for t in tasks)
    assert max(len(set(x) & set(y)) for x in parts.values() for y in earlier) <= 3


def _move_to_position(parts, task, position):
    """Swap `task` with the task at `position` inside its session, so that the session's task set is unchanged."""
    parts = copy.deepcopy(parts)
    s = next(x for x in parts if task in x)
    a, b = s.index(task), position
    s[a], s[b] = s[b], s[a]
    return parts


def test_partition_ok_rejects_each_violation():
    earlier = m.earlier_partitions(TASK_IDS)
    assert not m.partition_ok(earlier[:4], earlier)                       # batch A itself: same positions, full overlap
    assert not m.partition_ok(earlier[4:8], earlier)                      # batch B itself
    good = list(m.partition_c(TASK_IDS).values())
    assert m.partition_ok(good, earlier)
    pos_a, pos_b = m._positions(earlier[:4]), m._positions(earlier[4:])
    task = good[0][0]
    # the same sessions with one task moved to its batch-A position, or to its batch-B position: rejected on the positions alone
    for pos in (pos_a, pos_b):
        moved = _move_to_position(good, task, pos[task])
        assert [set(s) for s in moved] == [set(s) for s in good] and moved != good
        assert m._positions(moved)[task] == pos[task] and not m.partition_ok(moved, earlier)
    # the overlap rule alone: a session with exactly three tasks in common with its closest earlier session passes, four fail
    def session_with(shared: int) -> list[str]:
        base = earlier[0][:shared]
        rest = [x for x in TASK_IDS if x not in base]
        for extra in itertools.combinations(rest, 6 - shared):
            s = base + list(extra)
            if max(len(set(s) & set(e)) for e in earlier) == shared:
                return s
        raise AssertionError(shared)
    three, four = session_with(3), session_with(4)
    assert m.overlap_ok([three] + good[1:], earlier) and not m.overlap_ok([four] + good[1:], earlier)
    assert not m.partition_ok([four] + good[1:], earlier)
    # the position rule alone, in both directions
    assert m.positions_ok(good, earlier) and m.overlap_ok(good, earlier)
    for pos in (pos_a, pos_b):
        moved = _move_to_position(good, task, pos[task])
        assert m.overlap_ok(moved, earlier) and not m.positions_ok(moved, earlier)


def test_seed_search_raises_when_no_seed_fits():
    earlier = m.earlier_partitions(TASK_IDS)
    assert not m.partition_ok(r13.partition(sorted(TASK_IDS), m.SEED_START), earlier)       # the first seed does not satisfy the rule
    with pytest.raises(ValueError):
        m.find_seed(TASK_IDS, start=m.SEED_START, limit=1)


# --- scoring with the frozen level ------------------------------------------------------------------------
def test_e9_uses_the_history_level_and_e8_the_pooled_ratio():
    payload = build16(kg=lambda i, pos: 5 if pos == 1 else 3)
    recs = r15.predictions(payload["rows"], level=m.K_HISTORY, rho=m.RHO_E8)
    cases = [r for r in recs if r["pos"] >= 2]
    again = r15.predictions(payload["rows"], level=4.0, rho=m.RHO_E8)
    # a lower level prices a fresh run with fewer calls: lower cache reads and totals, the same uncached and output
    lo = [r for r in again if r["pos"] >= 2]
    assert all(a["E9"]["cr"] < b["E9"]["cr"] and a["E9"]["unc"] == b["E9"]["unc"] and a["E9"]["out"] == b["E9"]["out"] for a, b in zip(lo, cases))
    res = m.score(payload)
    assert res["registered"] == {"K_history": 4.625, "E8_rho": 0.72, "first_calls_A_B": [4, 5, 4, 5, 5, 5, 5, 4], "addendum": "Q"}
    assert res["descriptive"]["first_task_calls"]["K"] == 4.625
    # the score is the round-15 score at this level and ratio (no other change)
    ref = r15.score(payload, None, level=4.625, rho=0.72)
    assert res["task_level"] == ref["task_level"] and res["session_level"] == ref["session_level"] and res["verdicts"] == ref["verdicts"]
    # and it differs from the round-15 defaults (4.5, 0.775)
    assert res["task_level"]["total"]["E9"] != r15.score(payload)["task_level"]["total"]["E9"]


def test_k_sensitivity_is_consistent_with_the_primary_level():
    payload = build16(kg=lambda i, pos: 5 if pos == 1 else 3)
    res = m.score(payload)
    sens = res["descriptive"]["k_sensitivity"]
    assert list(sens) == ["4.25", "4.5", "4.625", "4.75"]
    at = sens["4.625"]
    assert at["task_total_median"] == pytest.approx(res["task_level"]["total"]["E9"]["median"], abs=1e-6)
    assert at["task_total_p90"] == pytest.approx(res["task_level"]["total"]["E9"]["p90"], abs=1e-6)
    assert len({sens[k]["task_total_median"] for k in sens}) == 4 and len({sens[k]["session_total_max"] for k in sens}) == 4   # each level is scored at its own K
    assert at["session_total_median"] == res["session_level"]["total"]["E9"]["median"]
    assert at["session_total_max"] == res["session_level"]["total"]["E9"]["max"]
    # more calls assumed means more cache reads and a larger total: the signed error moves the same way with K
    signed = [r13_signed(payload["rows"], k) for k in m.SENSITIVITY_K]
    assert signed == sorted(signed)


def r13_signed(rows, level):
    recs = [r for r in r15.predictions(rows, level=level, rho=m.RHO_E8) if r["pos"] >= 2]
    return float(np.median([r["E9"]["total"] / r["truth"]["total"] - 1 for r in recs]))


def test_pooled_false_savings_counts_both_batches(b_rows):
    payload = build16(kg=lambda i, pos: 5 if pos == 1 else 3)
    res = m.score(payload, b_rows)
    pooled = res["descriptive"]["pooled_B_C"]
    assert pooled["cases"] == 40 and set(pooled["by_estimator"]) == set(m.JUDGED)
    one_b = r15.predictions(b_rows, level=m.K_HISTORY, rho=m.RHO_E8)
    nb = r13.false_saving([r for r in one_b if r["pos"] >= 2], "total", "E9")
    assert pooled["by_estimator"]["E9"]["total"]["n_below_15"] >= nb["n_below_15"]
    assert res["descriptive"]["batch_B_at_this_level"]["task_total_median"] == pytest.approx(0.090, abs=1e-3)
    both = [r for rows in (b_rows, payload["rows"]) for r in r15.predictions(rows, level=m.K_HISTORY, rho=m.RHO_E8) if r["pos"] >= 2]
    for e in m.JUDGED:
        for q in ("total", "usd"):
            assert pooled["by_estimator"][e][q] == r13.false_saving(both, q, e), (e, q)
    assert m.score(payload)["descriptive"]["pooled_B_C"] is None


def test_batch_b_at_the_frozen_level_matches_the_post_hoc_table(b_rows):
    # round 15's post hoc grid: E9 at K = 4.625 on batch B, task total median 9.0%, session total median 4.8% and max 11.0%
    recs = [r for r in r15.predictions(b_rows, level=m.K_HISTORY, rho=m.RHO_E8) if r["pos"] >= 2]
    assert np.median([abs(r["E9"]["total"] / r["truth"]["total"] - 1) for r in recs]) == pytest.approx(0.090, abs=1e-3)
    s = m.k_sensitivity(b_rows)["4.625"]
    assert (s["session_total_median"], s["session_total_max"]) == pytest.approx((0.048, 0.110), abs=1e-3)


def test_a_failed_launch_check_stops_the_scoring():
    payload = build16(kg=lambda i, pos: 5 if pos == 1 else 3)
    bad = copy.deepcopy(payload)
    for r in bad["rows"]:
        if r["kind"] == "grouped" and r["pos"] == 1 and r["session"] == "c2":
            r["cw1"] = int(r["cw1"] * 1.05)                           # a cache write 5% off the fresh median
    res = m.score(bad)
    assert res["verdicts"] == {e: "INVALID" for e in m.JUDGED} and not res["m0"]["all_ok"] and "task_level" not in res
    missing = copy.deepcopy(payload)
    missing["rows"] = [r for r in missing["rows"] if not (r["kind"] == "fresh" and r["task"] == TASK_IDS[0])]
    assert m.score(missing)["verdicts"] == {e: "INVALID" for e in m.JUDGED}


def test_privacy_of_the_result():
    payload = build16(kg=lambda i, pos: 5 if pos == 1 else 3)
    text = json.dumps(m.score(payload))
    for pat in (r"/tmp", r"/home", r"/root", r"[0-9a-f]{8}-[0-9a-f]{4}", r"agent-[0-9a-f]{8}", r"@[\w-]+\.[a-z]{2,}", r"https?://"):
        assert not re.search(pat, text), pat
