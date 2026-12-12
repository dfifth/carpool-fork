"""Round 25 post hoc: dividing a session's cost by its task count before comparing arms, on real users' sessions (descriptive, unregistered)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.optimizer_lab import baseline_estimate_r25_pertask as p

OUT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "baseline-estimate-r25-pertask.json"


def _sessions(users=3, per_user=60, seed=1, slope=1.0, noise=0.3):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(users):
        for k in range(per_user):
            m = int(rng.integers(1, 21))
            rows.append({"user": f"u{u}", "session_id": f"s{k}", "m": m, "total": 100.0 * (u + 1) * m ** slope * math.exp(rng.normal(0, noise))})
    d = pd.DataFrame(rows)
    d["per_task"] = d["total"] / d["m"]
    return d


def test_constants():
    assert (p.SEED, p.DRAWS, p.GRID, p.GRID_LONG) == (25029, 300, (24, 48, 96, 192, 384, 768, 1536, 3072, 6144, 12288), (24, 48, 96, 192, 384, 768, 1536, 3072, 6144, 12288))
    assert (p.MIN_SESSIONS, p.MIN_SESSIONS_LONG, p.MIN_SESSIONS_SD, p.LENGTHS, p.LONG_LENGTHS, p.TRUE_SAVING) == (40, 20, 10, (1, 3, 6, 12), (6, 12), 0.5)


def test_saving_range_golden_and_asymmetry():
    lo, hi = p.saving_range(0.3, 0.5)
    assert lo == pytest.approx(-0.5 * (math.exp(0.3) - 1) * 100) and hi == pytest.approx(0.5 * (1 - math.exp(-0.3)) * 100)
    assert (round(lo, 2), round(hi, 2)) == (-17.49, 12.96)
    assert p.saving_range(0.0, 0.5) == (0.0, 0.0)
    assert -lo > hi                                       # a cost ratio is multiplicative: the range reaches further below than above
    lo2, hi2 = p.saving_range(0.3, 0.2)
    assert lo2 == pytest.approx(-0.8 * (math.exp(0.3) - 1) * 100)      # a smaller saving leaves a wider range in points


def test_session_frame_sums_counts_and_drops_empty_sessions():
    t = pd.DataFrame({"user": ["a", "a", "a", "a", "b"], "session_id": ["s1", "s1", "s2", "s2", "s3"], "task": [1, 2, 1, 2, 1], "total": [10.0, 30.0, 0.0, 0.0, 5.0]})
    s = p.session_frame(t).sort_values("session_id").reset_index(drop=True)
    assert list(s["session_id"]) == ["s1", "s3"]                  # s2 has a zero total and is dropped
    assert list(s["total"]) == [40.0, 5.0] and list(s["m"]) == [2, 1] and list(s["per_task"]) == [20.0, 5.0]


def test_within_user_sd_golden():
    df = pd.DataFrame({"user": ["a", "a", "b", "b"], "x": [1.0, math.exp(2.0), math.exp(1.0), math.exp(1.0)]})
    assert p.within_user_sd(df, "x") == pytest.approx(1.0)       # squared deviations 1 + 1 + 0 + 0, divided by (4 rows - 2 users)


def test_pooled_slope_and_adjustment():
    d = _sessions(slope=1.5, noise=0.0)
    assert p.pooled_slope(d) == pytest.approx(1.5, abs=1e-9)
    assert p.within_user_sd(d.assign(adj=p.adjusted_cost(d)), "adj") == pytest.approx(0.0, abs=1e-9)    # noise-free: adjusting removes everything
    n = _sessions(slope=1.0, noise=0.3)
    adj = p.within_user_sd(n.assign(adj=p.adjusted_cost(n)), "adj")
    assert adj == pytest.approx(0.3, abs=0.05) and adj < p.within_user_sd(n, "total") / 2        # what is left is the injected noise (0.3)


def test_per_task_cost_is_much_narrower_than_total_when_cost_scales_with_tasks():
    d = _sessions(slope=1.0, noise=0.3)
    assert p.within_user_sd(d, "per_task") < 0.5 * p.within_user_sd(d, "total")
    r = p.analyse(d, draws=150)
    assert r["within_user_sd_log"]["per_task"] < r["within_user_sd_log"]["session_total"]
    for n in ("24", "96"):
        assert r["half_width"]["per_task"][n]["mean_based"] < r["half_width"]["session_total"][n]["mean_based"]
    assert r["half_width"]["per_task"]["24"]["mean_based"] > r["half_width"]["per_task"]["96"]["mean_based"]     # more sessions, narrower


def test_analyse_is_deterministic_and_skips_short_users():
    d = _sessions(users=3, per_user=60)
    short = d[d["user"] == "u0"].head(10).assign(user="short")
    both = pd.concat([d, short], ignore_index=True)
    a, b = p.analyse(both, draws=100), p.analyse(both, draws=100)
    assert a == b and a != p.analyse(both, seed=7, draws=100)
    assert a["users_at_least_40_sessions"] == 3 and a["half_width"]["per_task"]["users"] == 3      # the 10-session user is not counted
    assert a["within_user_sd_log_per_task_by_min_tasks"]["1"]["users"] == 4                        # that table needs only 10 sessions, which 'short' has
    assert p.analyse(d, draws=100)["within_user_sd_log_per_task_by_min_tasks"]["12"]["sessions"] == int((d["m"] >= 12).sum())


def test_long_session_filter_uses_the_task_count():
    d = _sessions(users=2, per_user=80, seed=3)
    r = p.analyse(d, draws=100)
    assert r["half_width_long_sessions"]["6"]["users"] == 2 and r["half_width_long_sessions"]["12"]["users"] == 2
    sub6 = d[d["m"] >= 6]
    assert min(len(g) for _, g in sub6.groupby("user")) >= p.MIN_SESSIONS_LONG


def test_stored_numbers():
    d = json.loads(OUT.read_text())
    sd = d["within_user_sd_log"]
    assert sd["session_total"] == pytest.approx(1.935, abs=0.005) and sd["per_task"] == pytest.approx(1.355, abs=0.005)
    assert sd["adjusted_for_tasks"] == pytest.approx(1.319, abs=0.005) and d["slope_log_cost_on_log_tasks"] == pytest.approx(1.279, abs=0.005)
    assert d["users_at_least_40_sessions"] == 20 and d["tasks_per_session"] == {"median": 1.0, "p90": 10.0}
    by = d["within_user_sd_log_per_task_by_min_tasks"]
    assert [round(by[k]["sd"], 2) for k in ("1", "3", "6", "12")] == [1.35, 1.16, 1.03, 0.87]       # longer sessions: a narrower per-task spread
    assert [by[k]["users"] for k in ("1", "3", "6", "12")] == [30, 23, 19, 16]
    for key in ("session_total", "per_task"):
        h = d["half_width"][key]
        assert h["users"] == 20
        for n in ("24", "48", "96", "192", "384", "768", "1536", "3072", "6144", "12288"):
            assert list(map(float, h[n]["saving_range_points_mean_based"])) == pytest.approx(list(p.saving_range(h[n]["mean_based"])))
        sizes = ("24", "48", "96", "192", "384", "768", "1536", "3072", "6144", "12288")
        assert all(h[a]["mean_based"] > h[b]["mean_based"] for a, b in zip(sizes, sizes[1:]))
        assert h["12288"]["mean_based"] * 12288 ** 0.5 == pytest.approx(h["1536"]["mean_based"] * 1536 ** 0.5, rel=0.25)     # no floor: half-width times sqrt(N) is flat
    assert d["half_width"]["per_task"]["384"]["mean_based"] == pytest.approx(0.24, abs=0.02)
    assert d["half_width"]["session_total"]["384"]["mean_based"] == pytest.approx(0.71, abs=0.03)
    for n in ("24", "48", "96", "192", "384"):                                                       # per task beats per session on the mean-based range
        assert d["half_width"]["per_task"][n]["mean_based"] < d["half_width"]["session_total"][n]["mean_based"]
    assert d["half_width_long_sessions"]["6"]["users"] == 14 and d["half_width_long_sessions"]["12"]["users"] == 5
    assert d["half_width_long_sessions"]["6"]["96"]["mean_based"] == pytest.approx(0.29, abs=0.02)


def test_result_file_holds_aggregates_only():
    txt = OUT.read_text()
    for banned in ("session_id", "/home", "/tmp", "@"):
        assert banned not in txt


def _fake(monkeypatch, scale=1.0):
    """Replace the random half-width by a readable function of the data: (mean of y, median of y), times a scale that keeps exp() finite."""
    monkeypatch.setattr(p.est, "half_widths", lambda y, n, rng, draws=0, **k: (scale * float(np.mean(y)), scale * float(np.median(y))))


def test_user_half_widths_user_cutoff_median_over_users_and_order(monkeypatch):
    _fake(monkeypatch)
    df = pd.DataFrame({"user": ["a"] * 20 + ["b"] * 20 + ["c"] * 20 + ["d"] * 19,
                       "x": [1.0] * 20 + [2.0] * 10 + [4.0] * 10 + [10.0] * 20 + [99.0] * 19})
    out = p.user_half_widths(df, "x", 20, (24,), np.random.default_rng(0), 5)
    assert out["users"] == 3                                      # exactly 20 sessions counts; 19 does not
    assert out["24"]["mean_based"] == pytest.approx(3.0) and out["24"]["median_based"] == pytest.approx(3.0)    # medians over users (1, 3, 10) -> 3
    assert p.user_half_widths(df, "x", 20, (24,), np.random.default_rng(0), 5)["24"]["mean_based"] != pytest.approx((1 + 3 + 10) / 3)    # not the mean over users
    skew = df.copy()
    skew.loc[skew["user"] == "b", "x"] = [1.0] * 15 + [100.0] * 5            # user b: mean 25.75, median 1
    o2 = p.user_half_widths(skew, "x", 20, (24,), np.random.default_rng(0), 5)["24"]
    assert o2["mean_based"] == pytest.approx(10.0)                          # median over users of (1, 25.75, 10): the first slot holds the mean-based value
    assert o2["median_based"] == pytest.approx(1.0)                         # median over users of (1, 1, 10): the second slot holds the median-based value

def test_analyse_cutoffs_and_cost_columns_use_the_right_data(monkeypatch):
    _fake(monkeypatch, 1e-4)
    d = _sessions(users=2, per_user=60, seed=9)
    mid = d[d["user"] == "u0"].head(25).assign(user="mid")           # 25 sessions: enough for the long-session table, not for the 40 cutoff
    both = pd.concat([d, mid], ignore_index=True)
    r = p.analyse(both, draws=5)
    assert r["users_at_least_40_sessions"] == 2 and r["half_width"]["session_total"]["users"] == 2
    big = both[both["user"].isin(["u0", "u1"])]
    exp_total = float(np.median([g["total"].mean() for _, g in big.groupby("user")]))
    exp_task = float(np.median([g["per_task"].mean() for _, g in big.groupby("user")]))
    assert r["half_width"]["session_total"]["24"]["mean_based"] == pytest.approx(1e-4 * exp_total)
    assert r["half_width"]["per_task"]["24"]["mean_based"] == pytest.approx(1e-4 * exp_task)
    long6 = both[both["m"] >= 6]
    per_user = [g["per_task"].mean() for _, g in long6.groupby("user") if len(g) >= p.MIN_SESSIONS_LONG]
    assert r["half_width_long_sessions"]["6"]["users"] == len(per_user)
    assert r["half_width_long_sessions"]["6"]["24"]["mean_based"] == pytest.approx(1e-4 * float(np.median(per_user)))   # per-task cost, sessions of 6 tasks or more
