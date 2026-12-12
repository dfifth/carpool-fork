"""Tests of the round 26 worked example (counts only; no live run is needed)."""
import json
import random
from pathlib import Path

import pytest
from _recompute import same

from bench.optimizer_lab import baseline_estimate_r25 as m25
from bench.optimizer_lab import live_r25 as l25
from bench.optimizer_lab import worked_example_r26 as w

STORED = Path(w.RES) / w.OUT_NAME
ORDER = ["jsonschema_cli_b", "jsonschema_validators_a", "jsonschema_cli_c", "jsonschema_cli_a", "jsonschema_validators_b", "jsonschema_validators_c"]


def row(kind, task, label, pos, k, inp, cw, cr, out, accepted=True, continues=0):
    return {"kind": kind, "task": task, "label": label, "pos": pos, "accepted": accepted, "continues": continues, "k": k, "inp": inp, "cw": cw, "cr": cr,
            "out": out}


def fresh(task, f1, f2):
    return [row("fresh", task, "f1", None, *f1), row("fresh", task, "f2", None, *f2)]


def turn(task, pos, *c):
    return row("grouped", task, "session-d1", pos, *c)


# k, inp, cw, cr, out
A1, A2 = (4, 10, 90, 1000, 50), (6, 10, 90, 3000, 150)
B1, B2 = (2, 0, 100, 400, 100), (2, 0, 100, 600, 100)


def rows():
    return (fresh("a", A1, A2) + fresh("b", B1, B2)
            + [turn("a", 1, 4, 10, 90, 1000, 50), turn("b", 2, 3, 0, 20, 300, 100)])


def test_cost_is_the_six_currencies_with_the_round_13_dollar_formula():
    c = w.cost(row("fresh", "a", "f1", None, *A1))
    assert c == {"calls": 4.0, "total": 100 + 1000 + 50, "cache_read": 1000.0, "uncached": 100.0, "output": 50.0,
                 "usd": pytest.approx(4e-6 * (1.25 * 100 + 0.05 * 1000 + 5 * 50))}


def test_truth_keeps_the_runs_in_order_and_their_mean():
    tr = w.truth(rows())
    assert set(tr) == {"a", "b"}
    assert tr["a"]["total"]["runs"] == [100 + 1000 + 50, 100 + 3000 + 150]
    assert tr["a"]["total"]["mean"] == pytest.approx((1150 + 3250) / 2)
    assert tr["b"]["cache_read"]["mean"] == 500


def test_session_turns_are_sorted_by_position_and_exclude_fresh_runs():
    r = rows()
    r.reverse()
    assert [t["pos"] for t in w.session_turns(r)] == [1, 2]


def test_saving_is_one_minus_session_over_the_mean_of_the_solo_runs():
    r = rows()
    judged = [t for t in w.session_turns(r) if t["pos"] >= 2]
    s = w.saving(judged, w.truth(r))
    assert s["total"]["session"] == 420 and s["total"]["solo_mean"] == 700.0
    assert s["total"]["saving"] == pytest.approx(1 - 420 / 700)
    assert s["calls"]["saving"] == pytest.approx(1 - 3 / 2)  # more calls than alone: a negative saving
    assert s["uncached"]["saving"] == pytest.approx(1 - 20 / 100)


def test_whole_session_includes_the_first_turn():
    r = rows()
    s = w.saving(w.session_turns(r), w.truth(r))
    assert s["calls"]["session"] == 7 and s["calls"]["solo_mean"] == pytest.approx(5 + 2)


def test_by_task_lists_each_turn_with_both_solo_runs():
    r = rows()
    bt = w.by_task(w.session_turns(r), w.truth(r))
    assert [(x["pos"], x["task"]) for x in bt] == [(1, "a"), (2, "b")]
    assert bt[0]["solo_f1"] == 1150 and bt[0]["solo_f2"] == 3250 and bt[0]["solo_mean"] == 2200
    assert bt[0]["saving"] == pytest.approx(1 - 1150 / 2200)
    assert bt[1]["session"] == 420


def test_noise_is_the_saving_against_each_repetition_alone():
    r = rows()
    judged = [t for t in w.session_turns(r) if t["pos"] >= 2]
    n = w.noise(judged, w.truth(r))
    assert n["total"]["saving_vs_f1"] == pytest.approx(1 - 420 / 600) and n["total"]["saving_vs_f2"] == pytest.approx(1 - 420 / 800)
    assert n["total"]["task_gap_max"] == pytest.approx(max(abs(1150 - 3250) / 2200, abs(600 - 800) / 700))
    assert n["total"]["task_gap_median"] == pytest.approx((abs(1150 - 3250) / 2200 + abs(600 - 800) / 700) / 2)


def kind():
    c = lambda calls, total, usd: {"calls": calls, "total": total, "usd": usd}  # noqa: E731
    return {"fresh": {"x": [c(4, 100, 1.0), c(4, 100, 1.0)], "y": [c(2, 50, 0.5), c(2, 50, 0.5)]},
            "sessions": [{"tasks": ["x", "y"], "grouped": c(3, 90, 0.3)}, {"tasks": ["x"], "grouped": c(2, 40, 0.5)}]}


def test_paired_saving_pools_whole_sessions():
    k = kind()
    assert w.paired_saving(k, "total") == pytest.approx(1 - (90 + 40) / (150 + 100))
    import numpy as np
    assert w.paired_saving(k, "usd", np.array([1, 1])) == pytest.approx(1 - 1.0 / 2.0)


def test_history_estimate_has_the_estimate_inside_a_bootstrap_range_and_is_seeded():
    k = kind()
    a, b = w.history_estimate(k, "total"), w.history_estimate(k, "total")
    assert a == b and a["sessions"] == 2
    assert a["saving"] == pytest.approx(1 - 130 / 250)
    assert a["low"] <= a["saving"] <= a["high"]
    few = {tuple(w.history_estimate(k, "total", seed=sd, resamples=3).values()) for sd in range(12)}
    assert len(few) > 1  # with a few resamples the seed decides the range
    narrow = w.history_estimate(k, "total", level=0.5)
    assert narrow["high"] - narrow["low"] <= a["high"] - a["low"]
    assert w.history_estimate(k, "total", resamples=10)["sessions"] == 2


def test_the_cost_without_carpool_is_cost_over_one_minus_the_saving():
    est = {"saving": 0.5, "low": 0.25, "high": 0.75}
    out = w.without_carpool(100.0, est)
    assert out == {"estimate": 200.0, "low": pytest.approx(100 / 0.75), "high": pytest.approx(400.0)}
    assert out["low"] < out["estimate"] < out["high"]


def test_gap_reports_points_and_whether_the_measured_value_is_inside_the_range():
    meas = {"total": {"saving": -0.5}, "usd": {"saving": 0.52}}
    est = {"total": {"saving": -0.1, "low": -0.2, "high": 0.0}, "usd": {"saving": 0.5, "low": 0.45, "high": 0.55}}
    g = w.gap(meas, est)
    assert g["total"] == {"measured_pct": -50.0, "history_pct": -10.0, "gap_points": pytest.approx(-40.0), "inside_range": False}
    assert g["usd"]["inside_range"] is True and g["usd"]["gap_points"] == pytest.approx(2.0)


def test_the_holdout_has_one_solo_session_per_stored_session_built_from_its_solo_runs():
    k = kind()
    recs = w.holdout_records(k)
    assert [r["arm"] for r in recs] == ["carpool", "solo", "carpool", "solo"]
    assert [r["tasks"] for r in recs] == [2, 2, 1, 1]
    assert recs[0]["uncached"] == 90 and recs[0]["calls"] == 3 and recs[0]["usd"] == pytest.approx(0.3)
    # the solo runs of one task are identical here, so the solo session cost is the sum of the tasks' costs
    assert recs[1]["uncached"] == 150 and recs[1]["calls"] == 6 and recs[3]["usd"] == pytest.approx(1.0)
    assert w.holdout_records(k) == recs


def test_printed_is_the_range_of_estimate_saving_on_that_holdout():
    out = w.printed(kind())
    assert set(out) == {"calls", "total", "usd"}
    assert out["total"]["method"] == "randomization" and out["total"]["sessions"] == {"carpool": 2, "solo": 2}
    assert out["total"]["low_pct"] <= out["total"]["saving_pct"] <= out["total"]["high_pct"]


def test_extract_checks_against_the_demo_fixture_and_restores_the_check(monkeypatch, tmp_path):
    seen = []

    def fake_check(root, task, arm, fixture="DEFAULT"):
        seen.append(fixture)
        return True, "ok"

    monkeypatch.setattr(l25, "check", fake_check)
    fake_check_obj = l25.check

    def fake_fresh(runmap, ws, batch):
        l25.check(ws, "t", "f1")
        return [{"kind": "fresh", "task": "t", "label": "f1", "pos": None, "accepted": True, "continues": 0, "k": 1, "inp": 1, "cw": 2, "cr": 3,
                 "out": 4, "ctx_last": 99, "models": ["m"]}]

    def fake_sess(runmap, ws, batch):
        l25.check(ws, "t", "d1")
        return [{"kind": "grouped", "task": "t", "label": "session-d1", "pos": 1, "accepted": True, "continues": 0, "k": 1, "inp": 1, "cw": 2, "cr": 3,
                 "out": 4, "carried": 7}]

    monkeypatch.setattr(m25, "extract_fresh", fake_fresh)
    monkeypatch.setattr(m25, "extract", fake_sess)
    fx = tmp_path / "fixture"
    out = w.extract({}, tmp_path, fx)
    assert seen == [fx, fx]  # both extractions saw the demo fixture
    assert l25.check is fake_check_obj  # and the check is put back
    assert [set(r) for r in out] == [set(w.KEEP) | {"kind"}] * 2


def test_extract_restores_the_check_when_the_extraction_fails(monkeypatch, tmp_path):
    def boom(*a):
        raise ValueError("no calls")

    monkeypatch.setattr(m25, "extract_fresh", boom)
    before = l25.check
    with pytest.raises(ValueError):
        w.extract({}, tmp_path, tmp_path)
    assert l25.check is before


def test_build_fixture_uses_one_package_and_this_seed_and_restores_the_engine(monkeypatch, tmp_path):
    mp = l25.mp
    plan, seed = mp.PLAN, mp.SEED_BASE
    got = {}

    def fake_build(out):
        got["plan"], got["seed"], got["out"] = dict(mp.PLAN), mp.SEED_BASE, out
        return {"t": 1}

    monkeypatch.setattr(mp, "build", fake_build)
    assert w.build_fixture(tmp_path / "f") == {"t": 1}
    assert list(got["plan"]) == ["jsonschema"] and got["seed"] == 26000100 and got["out"] == tmp_path / "f"
    assert mp.PLAN is plan and mp.SEED_BASE == seed

    def broken(out):
        raise RuntimeError("x")

    monkeypatch.setattr(mp, "build", broken)
    with pytest.raises(RuntimeError):
        w.build_fixture(tmp_path / "g")
    assert mp.PLAN is plan and mp.SEED_BASE == seed


# --- the stored example ------------------------------------------------------------------------------------------
def stored():
    return json.loads(STORED.read_text())


def test_the_stored_runs_are_the_registered_design():
    d = stored()
    r = d["rows"]
    fresh_rows = [x for x in r if x["kind"] == "fresh"]
    turns = sorted((x for x in r if x["kind"] == "grouped"), key=lambda x: x["pos"])
    names = sorted({x["task"] for x in r})
    assert len(names) == 6 and len(fresh_rows) == 12
    assert {(x["task"], x["label"]) for x in fresh_rows} == {(t, a) for t in names for a in ("f1", "f2")}
    order = list(names)
    random.Random(26001).shuffle(order)
    assert [x["task"] for x in turns] == order == ORDER
    assert [x["pos"] for x in turns] == [1, 2, 3, 4, 5, 6]
    assert all(x["accepted"] for x in r) and sum(x["continues"] for x in r) == 0
    assert d["model"] == "claude-sonnet-5-5"


def test_the_stored_report_is_what_the_stored_counts_give():
    d = stored()
    assert same(json.loads(json.dumps(w.report(d["rows"]))), d["report"])


def test_the_stored_measured_numbers_are_pinned():
    rep = stored()["report"]
    j, whole = rep["judged"], rep["whole_session"]
    assert (j["calls"]["session"], j["calls"]["solo_mean"]) == (29.0, 24.5)
    assert (j["total"]["session"], j["total"]["solo_mean"]) == (3111085.0, 2033150.0)
    assert j["usd"]["saving"] == pytest.approx(0.6516355, abs=1e-6)
    assert j["total"]["saving"] == pytest.approx(-0.5301798, abs=1e-6) and j["calls"]["saving"] == pytest.approx(-0.1836735, abs=1e-6)
    assert j["uncached"]["saving"] == pytest.approx(0.9263910, abs=1e-6) and j["cache_read"]["saving"] == pytest.approx(-0.9344605, abs=1e-6)
    assert whole["usd"]["saving"] == pytest.approx(0.5462937, abs=1e-6) and whole["total"]["saving"] == pytest.approx(-0.4554543, abs=1e-6)
    assert rep["runs"] == {"fresh": 12, "turns": 6, "unaccepted": [], "continues": 0}
    assert rep["list_price_usd"]["fresh_runs"] + rep["list_price_usd"]["session"] == pytest.approx(7.7624, abs=1e-3)


def test_the_stored_history_and_gaps_are_pinned():
    rep = stored()["report"]
    h = rep["history"]
    assert h["usd"]["saving"] == pytest.approx(0.5346924, abs=1e-6) and h["calls"]["saving"] == pytest.approx(0.1721854, abs=1e-6)
    assert h["total"]["saving"] == pytest.approx(-0.0817746, abs=1e-6) and h["usd"]["sessions"] == 6
    g = rep["measured_vs_history"]
    assert [g[c]["inside_range"] for c in ("calls", "total", "usd")] == [False, False, False]
    assert g["usd"]["gap_points"] == pytest.approx(11.69, abs=0.01) and g["total"]["gap_points"] == pytest.approx(-44.84, abs=0.01)
    p = rep["printed_by_estimate_saving"]
    assert p["usd"]["saving_pct"] == pytest.approx(53.40, abs=0.01) and p["usd"]["u_pct"] == pytest.approx(6.84, abs=0.01)
    assert p["total"]["saving_pct"] == pytest.approx(-5.30, abs=0.01) and p["calls"]["u_pct"] == pytest.approx(15.24, abs=0.01)


def test_the_stored_file_holds_counts_only():
    text = STORED.read_text()
    for needle in ("session_id", "/home", "/tmp", "demo26_ws", "agent-", "transcript", "prompt"):
        assert needle not in text
    d = stored()
    assert set(d) == {"label", "model", "report", "rows"}
    assert all(set(x) == set(w.KEEP) | {"kind"} for x in d["rows"])


def test_the_command_line_re_derives_the_stored_report_and_file(monkeypatch, capsys, tmp_path):
    out = tmp_path / "again.json"
    monkeypatch.setattr("sys.argv", ["worked_example_r26", "--rows", str(STORED), "--out", str(out)])
    w.main()
    assert same(json.loads(capsys.readouterr().out), stored()["report"])
    assert same(json.loads(out.read_text()), json.loads(STORED.read_text()))
    monkeypatch.setattr("sys.argv", ["worked_example_r26", "--rows", str(STORED)])
    w.main()
    assert same(json.loads(capsys.readouterr().out), stored()["report"])
    assert not (tmp_path / "other.json").exists()


def test_findings_item_18_quotes_the_stored_numbers():
    text = (Path(w.RES).parent / "FINDINGS-baseline-estimate.md").read_text()
    item = next(p for p in text.split("\n") if p.startswith("18. *A worked example"))
    rep = stored()["report"]
    j, whole, h, g = rep["judged"], rep["whole_session"], rep["history"], rep["measured_vs_history"]

    def pct(x):
        return f"{100 * x:.1f}%".replace("-", "-")

    for cur in ("usd", "total", "calls", "uncached", "cache_read", "output"):
        assert pct(j[cur]["saving"]) in item, cur
    for cur in ("usd", "total", "calls"):
        assert pct(whole[cur]["saving"]) in item, cur
        assert pct(h[cur]["saving"]) in item, cur
        assert f"{abs(g[cur]['gap_points']):.1f} points" in item, cur
    pr = rep["printed_by_estimate_saving"]
    for cur in ("usd", "total", "calls"):
        assert f"({pr[cur]['saving_pct']:.0f} ± {pr[cur]['u_pct']:.0f})%" in item, cur
    spend = rep["list_price_usd"]
    assert f"USD {spend['fresh_runs'] + spend['session']:.2f}" in item
    assert f"{spend['fresh_runs']:.2f}" in item and f"{spend['session']:.2f}" in item
    assert "49 injected faults" in item
