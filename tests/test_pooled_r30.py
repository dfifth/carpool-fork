"""Tests of the descriptive pooled table of round 30 (`pooled_r30`): synthetic sessions with hand-computed percentiles, and the stored table."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench.optimizer_lab import confirm_r30 as c
from bench.optimizer_lab import pooled_r30 as p


def sess(family, g, f, fhat):
    return {"family": family, "session": "x", "g": {k: g for k in c.CURRENCIES}, "f": {k: f for k in c.CURRENCIES}, "fhat": {k: fhat for k in c.CURRENCIES}}


def test_the_table_has_the_hand_computed_errors_and_the_bound_the_width_limit_allows():
    ss = [sess("a", 50.0, 100.0, 100.0), sess("a", 50.0, 100.0, 110.0), sess("b", 50.0, 100.0, 125.0), sess("b", 50.0, 100.0, 75.0)]
    t = p.table(ss)
    assert t["n_sessions"] == 4 and t["families"] == ["a", "b"]
    usd = t["currencies"]["usd"]
    # g / fhat = 0.5, 0.4545, 0.4, 0.6667: median 0.4773; the usd width limit is 15 points
    assert usd["median_g_over_fhat"] == pytest.approx((0.5 + 50 / 110) / 2)
    assert usd["e_allowed_by_the_width_limit"] == pytest.approx(15.0 / (100 * usd["median_g_over_fhat"]))
    assert usd["families"]["a"]["percentiles"]["50"] == pytest.approx(0.05) and usd["families"]["b"]["percentiles"]["90"] == pytest.approx(0.25)
    assert usd["pooled_percentiles"]["50"] == pytest.approx(0.175) and usd["pooled_percentiles"]["90"] == pytest.approx(0.25)     # errors 0, 0.1, 0.25, 0.25
    assert usd["pooled_share_within_width_limit"] == 1.0                                                                          # the allowed bound is 0.31
    r = usd["median_g_over_fhat"]
    assert [t["currencies"][k]["e_allowed_by_the_width_limit"] for k in ("calls", "total", "usd")] == pytest.approx([20 / (100 * r), 25 / (100 * r), 15 / (100 * r)])


def test_the_share_within_the_limit_counts_sessions_at_or_below_the_bound():
    ss = [sess("a", 100.0, 100.0, 100.0 / (1 + 0.5 * 0.0))] + [sess("a", 100.0, 100.0, 100.0 * (1 + x)) for x in (0.1, 0.5)]
    t = p.table(ss)["currencies"]["calls"]                      # g / fhat close to 1: the calls limit 20 points allows e of about 0.2
    assert t["e_allowed_by_the_width_limit"] == pytest.approx(20.0 / (100 * t["median_g_over_fhat"]))
    assert t["pooled_share_within_width_limit"] == pytest.approx(2 / 3)


def test_the_stored_table_is_what_the_code_gives_and_says_what_the_findings_say():
    stored = json.loads((Path(c.RES) / "pooled-r30.json").read_text())
    assert json.loads(json.dumps(p.table(p.all_sessions()), default=float)) == stored
    assert stored["n_sessions"] == 36 and stored["families"] == ["confirm3", "packages", "pkgs30", "spread20"]
    d = stored["currencies"]["usd"]
    assert d["pooled_percentiles"]["90"] == pytest.approx(0.171, abs=0.001) and d["families"]["pkgs30"]["percentiles"]["85"] == pytest.approx(0.236, abs=0.001)
    assert stored["currencies"]["total"]["families"]["pkgs30"]["percentiles"]["85"] == pytest.approx(0.341, abs=0.001)
    assert stored["currencies"]["calls"]["pooled_percentiles"]["85"] == pytest.approx(0.181, abs=0.001)
