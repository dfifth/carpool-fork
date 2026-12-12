"""Candidate C (round 30, cycle 3): synthetic checks of the level, the blend, the range and the leave-one-family-out parameters."""
import math

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import cycle3_c_r30 as c3


def row(kind, task, k, label="f1", session=None, pos=0, carried=0, inp=100, cw=900, cr=50000, out=500):
    return {"kind": kind, "task": task, "label": label, "session": session, "pos": pos, "k": k, "carried": carried, "inp": inp, "cw": cw,
            "cr": cr, "out": out, "cw1": 3500, "cw2": 1000, "ctx1": 17000, "ctx2": 18000}


def test_one_history_value_uses_the_prior_variance_alone():
    est = c3.estimate(n_j=4, h=[10.0], f_replay=40.0, s0=0.3, v_r=0.09)
    assert est["v_l"] == pytest.approx(0.09 * (1 / 4 + 1))
    assert est["f_level"] == pytest.approx(40.0)


def test_the_history_variance_is_shrunk_toward_the_prior_with_four_degrees_of_freedom():
    h = [8.0, 10.0, 12.5]
    sh2 = float(np.var(np.log(h), ddof=1))
    est = c3.estimate(n_j=5, h=h, f_replay=50.0, s0=0.2, v_r=1.0)
    s2 = (2 * sh2 + 4 * 0.04) / 6
    assert est["v_l"] == pytest.approx(s2 * (1 / 5 + 1 / 3))
    assert est["f_level"] == pytest.approx(5 * np.mean(h))


def test_the_blend_is_inverse_variance_in_logs():
    est = c3.estimate(n_j=2, h=[10.0, 10.0], f_replay=40.0, s0=0.5, v_r=0.25)
    v_l = (4 * 0.25 / 5) * (1 / 2 + 1 / 2)
    w = 0.25 / (v_l + 0.25)
    assert est["w"] == pytest.approx(w)
    assert est["f_c"] == pytest.approx(math.exp(w * math.log(20.0) + (1 - w) * math.log(40.0)))
    assert est["v_c"] == pytest.approx(v_l * 0.25 / (v_l + 0.25))
    assert est["v_c"] < min(v_l, 0.25)


def test_a_poor_replay_hands_the_estimate_to_the_level_and_a_sharp_replay_keeps_it():
    loose = c3.estimate(n_j=3, h=[10.0, 11.0], f_replay=90.0, s0=0.2, v_r=1e6)
    sharp = c3.estimate(n_j=3, h=[10.0, 11.0], f_replay=90.0, s0=0.2, v_r=1e-9)
    assert loose["f_c"] == pytest.approx(31.5, rel=1e-4)
    assert sharp["f_c"] == pytest.approx(90.0, rel=1e-6)


def test_the_range_is_the_log_interval_mapped_to_the_saving():
    point, lo, hi = c3.saving_range(g=60.0, f_c=100.0, v_c=0.04)
    assert point == pytest.approx(40.0)
    assert lo == pytest.approx(100 * (1 - 0.6 * math.exp(1.645 * 0.2)))
    assert hi == pytest.approx(100 * (1 - 0.6 * math.exp(-1.645 * 0.2)))
    assert lo < point < hi
    assert c3.saving_range(60.0, 100.0, 0.0) == pytest.approx((40.0, 40.0, 40.0))


def test_pooled_sd_ignores_groups_of_one():
    assert c3.pooled_sd([[1.0, 3.0], [5.0], [2.0, 2.0, 5.0]]) == pytest.approx(math.sqrt((2.0 + 6.0) / 3))


def test_a_task_shared_by_several_batches_counts_once():
    one = lambda t: "one"
    truth = {"a": {"calls": 2.0, "total": 3.0, "usd": 4.0}, "b": {"calls": 8.0, "total": 3.0, "usd": 4.0}}
    logs = c3.group_logs([("confirm3", truth, one), ("confirm3", truth, one), ("pkgs30", {"x_1": truth["a"]}, lambda t: t.split("_")[0])])
    assert logs["confirm3"]["one:calls"] == pytest.approx([math.log(2.0), math.log(8.0)])
    assert logs["pkgs30"]["x:usd"] == pytest.approx([math.log(4.0)])
    assert logs["spread20"] == {} and logs["packages"] == {}


def test_parameters_come_from_the_other_families_only():
    sessions = [{"family": "confirm3", "f": {q: 10.0 for q in c3.CURRENCIES}, "f_replay": {q: 10.0 for q in c3.CURRENCIES}},
                {"family": "pkgs30", "f": {q: 10.0 for q in c3.CURRENCIES}, "f_replay": {q: 10.0 * math.e ** 2 for q in c3.CURRENCIES}}]
    logs = {f: {} for f in c3.FAMILIES}
    for q in c3.CURRENCIES:
        logs["confirm3"][f"one:{q}"] = [0.0, 2.0]
        logs["pkgs30"][f"a:{q}"] = [0.0, 0.0, 6.0]
    held_pkgs = c3.params(sessions, logs, "pkgs30")
    held_conf = c3.params(sessions, logs, "confirm3")
    assert held_pkgs["calls"] == pytest.approx({"s0": math.sqrt(2.0), "v_r": 0.0})
    assert held_conf["usd"] == pytest.approx({"s0": math.sqrt(12.0), "v_r": 4.0})          # the mean squared log error, (-2)^2


def test_a_session_is_built_from_its_judged_turns_and_the_history_it_has():
    rows = [row("fresh", "p_a", 4, "f2", out=900), row("fresh", "p_a", 6, "f1", out=500),
            row("fresh", "p_b", 5, "f1"), row("fresh", "p_b", 7, "f2"),
            row("fresh", "p_c", 3, "f1", out=700), row("fresh", "p_c", 3, "f2", out=700),
            row("fresh", "q_z", 9, "f1"), row("fresh", "q_z", 9, "f2"),
            row("grouped", "p_a", 5, session="s", pos=1, out=600), row("grouped", "p_b", 2, session="s", pos=2, carried=1)]
    [s] = c3.batch_sessions("pkgs30", rows, lambda t: t.split("_")[0])
    assert s["n_j"] == 1 and s["package"] == "p" and s["history_tasks"] == 2
    assert s["g"]["calls"] == 2.0 and s["f"]["calls"] == 6.0
    assert s["f_replay"]["calls"] == pytest.approx(2.0 + 1.30)
    assert s["h"]["calls"] == [6.0, 3.0, 5.0]                      # p_a's first run by label (f1), p_c, then the first turn
    first = r13.assemble(r13.row_components(rows[8]))
    assert s["h"]["usd"][-1] == pytest.approx(first["usd"])
    assert s["h"]["total"][0] == pytest.approx(100 + 900 + 50000 + 500)


def test_the_replay_of_a_turn_prices_the_k6_calls_with_the_launch():
    rows = [row("fresh", "p_a", 4), row("fresh", "p_b", 4), row("grouped", "p_a", 4, session="s", pos=1),
            row("grouped", "p_b", 3, session="s", pos=2, carried=0, inp=200, cw=400, out=300)]
    [s] = c3.batch_sessions("pkgs30", rows, lambda t: t.split("_")[0])
    from bench.optimizer_lab import baseline_estimate_r14 as r14
    a = r13.assemble(r14.e8_components(rows[3], r13.launch_of(rows[2]), 3.0))
    assert s["f_replay"]["calls"] == 3.0
    assert s["f_replay"]["usd"] == pytest.approx(a["usd"]) and s["f_replay"]["total"] == pytest.approx(a["total"])


def fake_sessions():
    out = []
    for i, fam in enumerate(c3.FAMILIES * 3):
        f = 100.0 + i
        out.append({"family": fam, "session": f"s{i}", "package": "p", "n_j": 5, "history_tasks": 3,
                    "g": {q: 60.0 for q in c3.CURRENCIES}, "f": {q: f for q in c3.CURRENCIES},
                    "f_replay": {q: f * (1.1 if i % 2 else 0.9) for q in c3.CURRENCIES},
                    "h": {q: [f / 5 * 1.05, f / 5 * 0.95, f / 5] for q in c3.CURRENCIES}})
    logs = {fam: {f"p:{q}": [0.0, 0.2, -0.2] for q in c3.CURRENCIES} for fam in c3.FAMILIES}
    return out, logs


def test_scoring_reports_coverage_width_and_family_breakdowns():
    sessions, logs = fake_sessions()
    res = c3.score(sessions, logs)
    assert res["sessions"] == 12 and res["per_family"] == {f: 3 for f in c3.FAMILIES}
    for q in c3.CURRENCIES:
        v = res["currencies"][q]
        assert v["inside"] == 12 and v["coverage"] == 1.0
        assert set(v["coverage_by_family"]) == set(c3.FAMILIES)
        for r in v["rows"]:
            assert r["low_pct"] <= r["point_pct"] <= r["high_pct"]
            assert 0.0 < r["w_level"] < 1.0
        assert v["median_half_width"] > 0


def test_a_truth_outside_the_range_is_counted_outside():
    sessions, logs = fake_sessions()
    sessions[0]["f"] = {q: 1000.0 for q in c3.CURRENCIES}
    res = c3.score(sessions, logs)
    assert res["currencies"]["calls"]["inside"] == 11
    assert res["currencies"]["calls"]["rows"][0]["inside"] is False


def test_the_verdict_uses_the_registered_floor_and_limits():
    res = {"currencies": {"calls": {"coverage": 0.85, "median_half_width": 20.0},
                          "total": {"coverage": 0.84, "median_half_width": 10.0},
                          "usd": {"coverage": 0.95, "median_half_width": 15.01}}}
    assert c3.verdict(res) == {"go": ["calls"], "failed": ["coverage total", "width usd"]}
    res["currencies"]["usd"]["median_half_width"] = float("nan")
    assert "width usd" in c3.verdict(res)["failed"]


def test_registered_constants():
    assert c3.Z == 1.645 and c3.NU0 == 4 and c3.COVERAGE_FLOOR == 0.85
    assert c3.LIMITS == {"usd": 15.0, "total": 25.0, "calls": 20.0}
    assert c3.FAMILIES == ("confirm3", "spread20", "packages", "pkgs30")
