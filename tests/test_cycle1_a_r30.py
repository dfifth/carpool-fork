"""Tests of round 30 cycle 1 (candidate A), with hand-computed values."""
import json
from pathlib import Path

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r29_real as r29
from bench.optimizer_lab import cycle1_a_r30 as a

STORED = Path(r29.RES) / "cycle1-a-r30.json"


def c(x):
    return {"calls": x, "total": x, "usd": x}


def pool(scale):
    return {"fresh": {f"t{i}": [c(100.0)] * 2 for i in range(6)},
            "sessions": [{"tasks": [f"t{i}"], "grouped": c(10.0 * scale * (i + 1))} for i in range(6)]}


def test_the_borrowed_shape_is_the_other_kinds_percentiles_relative_to_their_mean():
    pools = {"confirm3": pool(1.0), "spread20": pool(0.5), "packages": pool(0.2)}
    others = np.concatenate([r29.session_savings(pools["spread20"], "usd"), r29.session_savings(pools["packages"], "usd")])
    lo, hi = a.borrowed_shape(pools, "confirm3", "usd")
    assert lo == pytest.approx(np.percentile(others, 5) - others.mean()) and hi == pytest.approx(np.percentile(others, 95) - others.mean())
    assert lo < 0 < hi
    # the held-out kind is left out: changing it does not change the shape
    pools2 = {"confirm3": pool(3.0), "spread20": pool(0.5), "packages": pool(0.2)}
    assert a.borrowed_shape(pools2, "confirm3", "usd") == (lo, hi)


def test_the_session_range_moves_the_average_range_by_the_shape():
    assert a.session_range(40.0, 60.0, (-15.0, 12.0)) == (25.0, 72.0)


def test_run_has_every_cell_and_is_reproducible():
    pools = {k: pool(s) for k, s in zip(r29.KINDS, (1.0, 0.5, 0.2))}
    r1 = a.run(pools, seed=3, draws=4, totals=(12,), perms=19)
    r2 = a.run(pools, seed=3, draws=4, totals=(12,), perms=19)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    assert set(r1["cells"]) == {f"{k} 12" for k in r29.KINDS}
    for by in r1["cells"].values():
        for v in by.values():
            assert v["draws_used"] + v["refused"] == 4 and 0.0 <= v["coverage"] <= 1.0
    assert json.dumps(a.run(pools, seed=4, draws=4, totals=(12,), perms=19), sort_keys=True) != json.dumps(r1, sort_keys=True)


def test_run_scores_the_final_range_against_each_sessions_true_saving(monkeypatch):
    p = pool(1.0)                                # true savings 90, 80, 70, 60, 50, 40 per cent in every currency
    pools = {k: p for k in r29.KINDS}
    monkeypatch.setattr(a.sh, "estimate_saving", lambda recs, cur, level, perms, seed: {"low_pct": 45.0, "high_pct": 55.0})
    monkeypatch.setattr(a, "borrowed_shape", lambda pools_, held, cur: (-10.0, 10.0))
    out = a.run(pools, seed=1, draws=3, totals=(12,), perms=9)["cells"]["confirm3 12"]["usd"]
    assert out["coverage"] == 0.5 and out["median_half_width"] == 15.0 and out["draws_used"] == 3 and out["refused"] == 0   # range (35, 65) holds 60, 50, 40


def test_a_refused_draw_is_counted_and_empty_cells_have_zero_coverage(monkeypatch):
    def refuse(*args, **kw):
        raise ValueError("no")

    monkeypatch.setattr(a.sh, "estimate_saving", refuse)
    pools = {k: pool(1.0) for k in r29.KINDS}
    cell = a.run(pools, seed=1, draws=3, totals=(12,), perms=9)["cells"]["spread20 12"]["total"]
    assert (cell["draws_used"], cell["refused"], cell["coverage"]) == (0, 3, 0.0) and np.isnan(cell["median_half_width"])


def test_the_holdout_total_is_the_number_of_sessions_drawn(monkeypatch):
    seen = []
    real_draw = r29.draw_records

    def spy(rng, plist, per_user, salt):
        seen.append((len(plist), per_user))
        return real_draw(rng, plist, per_user, salt)

    monkeypatch.setattr(a.r29, "draw_records", spy)
    a.run({k: pool(1.0) for k in r29.KINDS}, seed=1, draws=1, totals=(12, 30), perms=9)
    assert set(seen) == {(1, 12), (1, 30)}


def cells(cov=0.9, hw=10.0, total=192):
    return {"cells": {f"{k} {total}": {cur: {"coverage": cov, "median_half_width": hw} for cur in r29.CURRENCIES} for k in r29.KINDS}}


def test_verdict_go_when_every_gated_cell_passes_and_boundaries_are_inclusive():
    assert a.verdict(cells())["verdict"] == "GO"
    r = cells(cov=0.85, hw=15.0)
    r["cells"]["confirm3 192"]["total"]["median_half_width"] = 25.0
    r["cells"]["confirm3 192"]["calls"]["median_half_width"] = 20.0
    assert a.verdict(r)["verdict"] == "GO"


def test_verdict_names_the_failed_cells_and_ignores_the_ungated_total():
    r = cells()
    r["cells"]["spread20 192"]["usd"]["coverage"] = 0.84
    r["cells"]["confirm3 192"]["usd"]["median_half_width"] = 15.1
    r["cells"]["packages 192"]["calls"]["median_half_width"] = 20.1
    r["cells"]["packages 48"] = {cur: {"coverage": 0.0, "median_half_width": 99.0} for cur in r29.CURRENCIES}
    v = a.verdict(r)
    assert v["verdict"] == "REJECTED" and sorted(v["failed_cells"]) == sorted(["coverage spread20 192 usd", "width confirm3 192 usd", "width packages 192 calls"])
    nan = cells()
    nan["cells"]["confirm3 192"]["usd"]["median_half_width"] = float("nan")
    assert a.verdict(nan)["failed_cells"] == ["width confirm3 192 usd"]


def test_the_registered_constants():
    assert (a.SEED, a.DRAWS, a.PERMS, a.LEVEL, a.GATED_TOTAL, a.TOTALS, a.COVERAGE_FLOOR) == (30001, 300, 99, 0.90, 192, (48, 192), 0.85)
    assert a.LIMITS == {"usd": 15.0, "total": 25.0, "calls": 20.0}


@pytest.mark.skipif(not STORED.exists(), reason="the run is not stored yet")
def test_the_stored_result_has_the_verdict_the_gates_give_and_no_path():
    d = json.loads(STORED.read_text())
    assert d["draws"] == 300 and set(d["cells"]) == {f"{k} {t}" for k in r29.KINDS for t in (48, 192)}
    again = a.verdict(d)                      # the stored file is key-sorted, so the order of the failed cells can differ
    assert again["verdict"] == d["verdict"]["verdict"] and sorted(again["failed_cells"]) == sorted(d["verdict"]["failed_cells"])
    text = STORED.read_text()
    assert not any(n in text for n in ("session_id", "/home", "/tmp", "agent-", "transcript"))
