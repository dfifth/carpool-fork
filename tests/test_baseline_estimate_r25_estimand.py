"""Round 25 post hoc: the mean-based against the median-based estimand on real users' sessions (descriptive, unregistered)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.optimizer_lab import baseline_estimate_r25_estimand as e

OUT = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "baseline-estimate-r25-estimand.json"


def test_constants():
    assert (e.SEED, e.DRAWS, e.GRID, e.MIN_SESSIONS, e.P_ASSIGN, e.LOG_HALF_WIDTHS) == (25028, 300, (24, 48, 96, 192, 384), 40, 0.5, (0.10, 0.20))


def test_half_widths_are_deterministic_and_the_median_wins_on_heavy_tails():
    y = np.exp(np.random.default_rng(1).normal(0.0, 1.9, 400))
    a = e.half_widths(y, 96, np.random.default_rng(5))
    assert a == e.half_widths(y, 96, np.random.default_rng(5)) and a != e.half_widths(y, 96, np.random.default_rng(6))
    assert a[1] < a[0]                                    # heavy tail: the typical session is pinned down faster than the mean
    z = np.exp(np.random.default_rng(2).normal(0.0, 0.05, 400))
    b = e.half_widths(z, 96, np.random.default_rng(5))
    assert b[0] < b[1]                                    # near-normal data: the mean is the more efficient
    assert e.half_widths(y, 96, np.random.default_rng(5))[0] > e.half_widths(y, 384, np.random.default_rng(5))[0]    # more sessions, narrower


def test_half_width_shrinks_like_one_over_root_n_for_the_mean_of_a_light_tailed_variable():
    z = np.exp(np.random.default_rng(3).normal(0.0, 0.3, 2000))
    h1 = e.half_widths(z, 100, np.random.default_rng(1), draws=600)[0]
    h4 = e.half_widths(z, 400, np.random.default_rng(1), draws=600)[0]
    assert h1 / h4 == pytest.approx(2.0, rel=0.2)


def test_analyse_skips_short_users_and_the_session_formula():
    rng = np.random.default_rng(4)
    sd = 1.2
    df = pd.DataFrame({"user": ["a"] * 60 + ["b"] * 60 + ["c"] * 10, "total": np.exp(rng.normal(0.0, sd, 130))})
    d = e.analyse(df, draws=20, grid=(24, 48))
    assert d["users"] == 2 and d["sessions_per_user_median"] == 60 and set(d["by_sessions"]) == {"24", "48"}
    sds = [np.log(df[df["user"] == u]["total"]).std(ddof=1) for u in "ab"]
    need = [4 * s ** 2 * (e.m.Z90 / 0.20) ** 2 for s in sds]
    assert d["sessions_for_log_half_width"]["0.20"]["median_over_users"] == math.ceil(np.median(need))
    assert d["sessions_for_log_half_width"]["0.10"]["median_over_users"] == math.ceil(np.median(need) * 4)


@pytest.mark.skipif(not OUT.exists(), reason="estimand block not made yet")
def test_stored_numbers():
    d = json.loads(OUT.read_text())
    assert d["users"] == 20 and d["sessions_per_user_median"] == 202.5 and round(d["cv_median"], 2) == 4.16 and round(d["sd_log_cost_median"], 2) == 1.90
    assert d["sessions_for_log_half_width"]["0.20"] == {"median_over_users": 979.0, "p90_over_users": 1519.0}
    assert d["sessions_for_log_half_width"]["0.10"] == {"median_over_users": 3914.0, "p90_over_users": 6075.0}
    b = d["by_sessions"]
    assert {n: (round(v["half_width_mean_based_median_over_users"], 2), round(v["half_width_median_based_median_over_users"], 2)) for n, v in b.items()} == {
        "24": (2.67, 1.31), "48": (1.98, 0.89), "96": (1.51, 0.63), "192": (1.04, 0.43), "384": (0.74, 0.31)}
    assert b["384"]["share_of_users_under_0.20_median_based"] == 0.1 and all(v["share_of_users_under_0.20_mean_based"] == 0.0 for v in b.values())
    assert all(v["half_width_median_based_median_over_users"] < v["half_width_mean_based_median_over_users"] for v in b.values())


def test_golden_values_and_degenerate_arms():
    y = np.arange(1, 21, dtype=float) ** 2
    assert e.half_widths(y, 30, np.random.default_rng(5), draws=50) == pytest.approx((0.5169156745415427, 1.0183358975637538))
    assert e.half_widths(y, 30, np.random.default_rng(5), draws=50, p=0.3) == pytest.approx((0.6602370788324775, 1.2990507977416539))
    with np.errstate(all="ignore"):
        a, b = e.half_widths(y, 3, np.random.default_rng(5), draws=50)             # three sessions never give two in each arm
    assert math.isnan(a) and math.isnan(b)
    assert e.half_widths(y, 4, np.random.default_rng(5), draws=50) == pytest.approx((3.057844832178381, 3.057844832178381))


def test_analyse_aggregates_over_users():
    rng = np.random.default_rng(8)
    sds = (0.5, 1.0, 3.0)
    frames = [pd.DataFrame({"user": u, "total": np.exp(rng.normal(0.0, s, 40))}) for u, s in zip("abc", sds)]    # exactly 40 sessions: kept
    df = pd.concat(frames + [pd.DataFrame({"user": "d", "total": np.exp(rng.normal(0.0, 1.0, 39))})])
    d = e.analyse(df, draws=30, grid=(24,))
    assert d["users"] == 3
    per = [np.log(f["total"]).std(ddof=1) for f in frames]
    cvs = [f["total"].std(ddof=1) / f["total"].mean() for f in frames]
    assert d["cv_median"] == pytest.approx(float(np.median(cvs))) and d["sd_log_cost_median"] == pytest.approx(float(np.median(per)))
    need = np.array([4 * s ** 2 * (e.m.Z90 / 0.10) ** 2 for s in per])
    assert d["sessions_for_log_half_width"]["0.10"]["median_over_users"] == math.ceil(np.median(need))
    assert d["sessions_for_log_half_width"]["0.10"]["p90_over_users"] == math.ceil(np.percentile(need, 90))
    assert np.median(need) != need.mean()
    tiny = pd.concat([pd.DataFrame({"user": u, "total": np.exp(rng.normal(0.0, 0.01, 60))}) for u in "ab"])
    t = e.analyse(tiny, draws=30, grid=(24,))["by_sessions"]["24"]
    assert t["share_of_users_under_0.20_mean_based"] == 1.0 and t["share_of_users_under_0.20_median_based"] == 1.0
    wide = e.analyse(pd.concat([pd.DataFrame({"user": u, "total": np.exp(rng.normal(0.0, 3.0, 60))}) for u in "ab"]), draws=30, grid=(24,))["by_sessions"]["24"]
    assert wide["share_of_users_under_0.20_mean_based"] == 0.0
