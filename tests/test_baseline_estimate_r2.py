"""Round 2 of the offline baseline estimate (addendum B and C of PLAN-baseline-estimate.md): the calls field, E5/E6/E7 by hand,
the engagement rule, leakage, the floor gates, the oracle ceiling, and that the committed result matches a rerun and holds no private text."""
import json
import math

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate as be
from bench.optimizer_lab import baseline_estimate_r2 as r2


def run(set_, group, role, rep, output, cache_read, u, calls, engaged=False, family="f"):
    return be._run(set_, group, family, role, rep, output, cache_read, u, 1e-6 * (u + cache_read), engaged, calls)


def tiny():
    """Five groups in one fixture set; the Carpool run costs half of the baseline and uses half of the calls."""
    runs = []
    for i, g in enumerate("abcde"):
        b = 1000 * (i + 1)
        for rep in range(2):
            runs.append(run("S", g, "base", rep, 100 + 10 * i, 5000, b, 10 * (i + 1)))
            runs.append(run("S", g, "cand", rep, 50 + 5 * i, 2500, b // 2, 5 * (i + 1), engaged=True))
    return r2.Data2(runs)


def test_every_run_has_a_positive_call_count():
    runs = be.load_runs()
    assert len(runs) == 242
    assert all(isinstance(r["calls"], int) and r["calls"] > 0 for r in runs)


def test_adding_calls_did_not_move_round_one():
    committed = json.loads((be.RES / "baseline-estimate.json").read_text())
    again = be.run(None, history=False)
    assert committed["metrics"] == json.loads(json.dumps(again["metrics"], sort_keys=True))


def test_e7_is_the_median_baseline_per_candidate_call_times_the_runs_calls():
    d = tiny()
    c = {"u": 0, "total": 0, "calls": 20, "engaged": True, "group": "held"}
    c["total"] = 3000
    # leave 'a' out: groups b..e, base total mean / cand calls mean = 2000/10, 3000/15, 4000/20, 5000/25 -> all 200
    p, n = d.point("E7", "S", c, "total", {"a"})
    base = {k: d.mean(("S", k), "base", "total") + 0 for k in "bcde"}
    ratios = [d.mean(("S", k), "base", "total") / d.mean(("S", k), "cand", "calls") for k in "bcde"]
    assert n == 4 and p == pytest.approx(float(np.median(ratios)) * 20)
    assert base  # silence linters


def test_new_estimators_return_the_run_itself_when_carpool_did_not_engage():
    d = tiny()
    c = {"total": 3000, "calls": 20, "engaged": False, "group": "held"}
    for e in r2.NEW:
        p, n = d.point(e, "S", c, "total", {"a"})
        assert p == 3000 and n >= 2
    # the ungated model does not do that
    assert d.point("E5u", "S", c, "total", {"a"})[0] != 3000


def test_e5_never_sees_the_held_out_group():
    d = tiny()
    c = {"total": 3000, "calls": 20, "engaged": True, "group": "held"}
    before, _ = d.point("E5", "S", c, "total", {"a"})
    # make the held-out group's baseline absurd: the prediction must not move
    for r in d.g[("S", "a")]["base"]:
        r["total"] *= 1000
    d._mean.clear()
    d._fit.clear()
    assert d.point("E5", "S", c, "total", {"a"})[0] == pytest.approx(before)
    # but a training group's baseline does move it
    for r in d.g[("S", "b")]["base"]:
        r["total"] *= 3
    d._mean.clear()
    d._fit.clear()
    assert d.point("E5", "S", c, "total", {"a"})[0] != pytest.approx(before)


def test_e5_ridge_matches_a_direct_solution():
    d = tiny()
    c = {"total": 2500, "calls": 12, "engaged": True, "group": "held"}
    X, y = [], []
    for k in "bcde":
        for r in d.g[("S", k)]["cand"]:
            X.append([math.log(r["total"]), math.log(r["calls"]), 0.0])
            y.append(math.log(d.mean(("S", k), "base", "total")))
    X, y = np.array(X), np.array(y)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
    pen = np.eye(4)
    pen[0, 0] = 0
    beta = np.linalg.solve(Z.T @ Z + pen, Z.T @ y)
    z = (np.array([math.log(2500), math.log(12), 0.0]) - mu) / sd
    assert d.point("E5", "S", c, "total", {"a"})[0] == pytest.approx(math.exp(beta[0] + z @ beta[1:]))


def test_e6_is_a_weighted_log_blend_of_its_members():
    d = tiny()
    c = {"total": 3000, "calls": 20, "engaged": True, "group": "held"}
    w = d.e6_weights("S", "total", {"a"})
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    ps = [d.point(m, "S", c, "total", {"a"})[0] for m in r2.MEMBERS]
    assert d.point("E6", "S", c, "total", {"a"})[0] == pytest.approx(math.exp(sum(wi * math.log(p) for wi, p in zip(w, ps))))
    assert min(ps) <= d.point("E6", "S", c, "total", {"a"})[0] <= max(ps)


def test_e6_uses_equal_weights_with_fewer_than_two_training_groups():
    d = tiny()
    w = d.e6_weights("S", "total", {"a", "b", "c", "d"})
    assert w == pytest.approx(np.full(4, 0.25))


def row(**kw):
    base = {"q": "usd", "null": False, "abstain": False, "s_lo": 0.2, "s_true": 0.3, "group": "g", "set": "S"}
    return base | kw


def test_floor_gates_by_hand():
    good = [row(group=f"g{i}", set="AB"[i % 2]) for i in range(12)] + [row(null=True, s_lo=-0.1, s_true=0.0, group=f"n{i}") for i in range(12)]
    x = r2.floor_eval(good, good, groups_pooled=24)
    assert x["verdict"] == "FLOOR-CANDIDATE" and x["valid_fraction"] == 1.0
    # one shown floor above the true saving breaks validity only if it pushes validity under 90%
    bad = good + [row(group="b", s_true=0.1, s_lo=0.2)] * 3
    assert not r2.floor_eval(bad, good, 24)["gates"]["F1_valid"]
    # a floor shown on a do-nothing case breaks F2
    noisy = [row(null=True, s_lo=0.1, s_true=0.0)] * 3 + [row(null=True, s_lo=-0.1, s_true=0.0)] * 9
    assert not r2.floor_eval(good, noisy, 24)["gates"]["F2_silent_on_null"]
    # a floor below 5 points is not informative
    low = [row(group=f"g{i}", set="AB"[i % 2], s_lo=0.02) for i in range(12)] + good[12:]
    assert not r2.floor_eval(low, good, 24)["gates"]["F3_informative"]
    # too few groups
    assert not r2.floor_eval(good, good, 12)["gates"]["F5_groups"]


def test_oracle_ceiling_by_hand():
    runs = []
    for rep, v in enumerate((100.0, 110.0, 90.0)):
        runs.append(run("S", "a", "base", rep, 10, v, v + 10, 5))
    runs.append(run("S", "a", "cand", 0, 10, 50, 60, 4, engaged=True))
    d = r2.Data2(runs)
    o = r2.oracle_ceiling(d)["total"]
    logs = np.log([r["total"] for r in d.g[("S", "a")]["base"]])
    sigma = float(np.std(logs, ddof=1))
    bbar = float(np.mean([r["total"] for r in d.g[("S", "a")]["base"]]))
    c = d.g[("S", "a")]["cand"][0]["total"]
    expected = 100 * (c / (bbar * math.exp(-1.645 * sigma)) - c / (bbar * math.exp(1.645 * sigma)))
    assert o["sigma_w"]["S"] == pytest.approx(sigma)
    assert o["median_savings_width_pts"]["S"] == pytest.approx(expected)


def test_committed_round_two_result_matches_a_rerun_and_holds_no_private_text():
    path = be.RES / "baseline-estimate-r2.json"
    if not path.exists():
        pytest.skip("result not generated yet")
    committed = json.loads(path.read_text())
    again = r2.run(None)
    for key in ("verdicts", "floor", "tests_vs_E0", "metrics", "oracle_ceiling", "null_view"):
        assert committed[key] == json.loads(json.dumps(again[key], sort_keys=True)), key
    assert committed["family_size"] == 24
    round_one = json.loads((be.RES / "baseline-estimate.json").read_text())
    assert {k: v["p"] for k, v in round_one["tests_vs_E0"].items()} == {k: v["p"] for k, v in committed["round1_tests_rebh"].items()}
    text = path.read_text()
    for needle in ("/home/", "/Users/", "/tmp/", "sk-", "session_id", "prompt", "reply"):
        assert needle not in text
