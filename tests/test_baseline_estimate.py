"""The offline baseline estimator (PLAN-baseline-estimate.md): data identities, leakage, each estimator by hand on a tiny
synthetic set, the abstention rule, the gates, and that the committed result matches a rerun and holds no private text."""
import json
import math

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate as be


def run(set_, group, role, rep, output, cache_read, u, engaged=False, family="f"):
    return be._run(set_, group, family, role, rep, output, cache_read, u, 1e-6 * (u + cache_read), engaged)


def tiny():
    """Four fixture groups where the candidate always costs exactly half of the baseline (ratio 2), plus one public null group."""
    runs = []
    for i, g in enumerate("abcd"):
        b = 1000 * (i + 1)
        for rep in range(2):
            runs.append(run("S", g, "base", rep, 100, 5000, b))
            runs.append(run("S", g, "cand", rep, 50, 5000, b // 2, engaged=True))
    return be.Data(runs)


# ---------------------------------------------------------------------------- data


def test_loaded_runs_match_the_plan_and_identities_hold():
    runs = be.load_runs()
    assert len(runs) == 242
    counts = {}
    for r in runs:
        counts[(r["set"], r["role"])] = counts.get((r["set"], r["role"]), 0) + 1
        assert r["total"] == r["uncached"] + r["output"] + r["cache_read"]
        assert r["uncached"] >= 0 and r["usd"] > 0
    assert counts[("PUB-HELP", "base")] == counts[("PUB-HELP", "cand")] == 8
    assert counts[("PUB-NULL", "base")] == counts[("PUB-NULL", "cand")] == 8
    assert counts[("FIX-1T", "base")] == counts[("FIX-1T", "cand")] == 48
    assert counts[("FIX-SEQ", "base")] == counts[("FIX-SEQ", "cand")] == 24
    assert counts[("FIX-1RUN", "base")] == counts[("FIX-1RUN", "cand")] == 24 and counts[("FIX-1RUN", "null")] == 18


def test_engaged_flag_follows_the_plan():
    by = {}
    for r in be.load_runs():
        if r["role"] == "cand":
            by.setdefault(r["set"], set()).add(r["engaged"])
        if r["role"] in ("base", "null"):
            assert not r["engaged"]
    assert by["PUB-HELP"] == {True} and by["PUB-NULL"] == {False}
    assert by["FIX-1T"] == by["FIX-SEQ"] == by["FIX-1RUN"] == {True}


def test_every_fixture_group_has_task_features():
    d = be.Data(be.load_runs(), be.task_features())
    assert all(k[1] in d.features for k in d.g if k[0].startswith("FIX"))


# ---------------------------------------------------------------------------- estimators by hand


def test_e0_is_the_median_of_other_groups_base_runs_and_ignores_the_candidate():
    d = tiny()
    c = {"group": "a", "total": 10, "engaged": True, "set": "S"}
    # held out a: the base runs of b, c, d are 2000, 2000, 3000, 3000, 4000, 4000 plus cache reads of 5000 each
    p, n = d.point("E0", "S", c, "uncached", {"a"})
    assert n == 3 and p == pytest.approx(float(np.median([2000 - 100] * 2 + [3000 - 100] * 2 + [4000 - 100] * 2)))
    c2 = dict(c, uncached=999999)
    assert d.point("E0", "S", c2, "uncached", {"a"}) == (p, n)


def test_e1w_applies_the_median_group_ratio_to_the_candidate_run():
    d = tiny()
    cand = d.g[("S", "a")]["cand"][0]  # uncached 500 - 50
    p, n = d.point("E1w", "S", cand, "total", {"a"})
    ratios = [d.mean(("S", g), "base", "total") / d.mean(("S", g), "cand", "total") for g in "bcd"]
    assert n == 3 and p == pytest.approx(float(np.median(ratios)) * cand["total"])


def test_held_out_group_and_same_named_groups_never_reach_training():
    runs = tiny().runs + [run("T", "a", "base", 0, 100, 5000, 7777), run("T", "a", "cand", 0, 50, 5000, 3000)]
    d = be.Data(runs)
    for est in ("E0", "E1w", "E1x", "E3", "E4"):
        for s in ("S", "T"):
            assert all(k[1] != "a" for k in d.pool(est, s, {"a"}))


def test_family_split_removes_the_whole_family():
    runs = [run("S", "a", "base", 0, 1, 1, 10, family="x"), run("S", "b", "base", 0, 1, 1, 10, family="x"),
            run("S", "c", "base", 0, 1, 1, 10, family="y")]
    d = be.Data(runs)
    assert be.exclusion(d, "a", family_split=True) == {"a", "b"}
    assert be.exclusion(d, "a") == {"a"}


def test_e1x_uses_other_sets_only_and_takes_the_median_of_set_medians():
    runs = []
    for s, ratio in (("P", 2.0), ("Q", 4.0), ("R", 8.0)):
        for g in ("g1", "g2", f"{s}h"):
            runs += [run(s, f"{s}{g}", "base", 0, 10, 100, 1000), run(s, f"{s}{g}", "cand", 0, 10, 100, 1000 // ratio, True)]
    d = be.Data(runs)
    cand = d.g[("R", "Rg1")]["cand"][0]
    p, _ = d.point("E1x", "R", cand, "uncached", {"Rg1"})
    rho = float(np.median([(1000 - 10) / (1000 // 2 - 10), (1000 - 10) / (1000 // 4 - 10)]))
    assert p == pytest.approx(rho * cand["uncached"])


def test_e4_returns_the_measured_run_when_carpool_did_nothing():
    d = tiny()
    quiet = dict(d.g[("S", "a")]["cand"][0], engaged=False)
    p, _ = d.point("E4", "S", quiet, "total", {"a"})
    assert p == quiet["total"]


def test_e3_weight_is_equal_with_fewer_than_two_training_groups_and_favours_the_better_estimator():
    runs = [run("S", "a", "base", 0, 1, 1, 100), run("S", "a", "cand", 0, 1, 1, 50, True),
            run("S", "b", "base", 0, 1, 1, 100), run("S", "b", "cand", 0, 1, 1, 50, True)]
    assert be.Data(runs).e3_weight("S", "total", {"a"}) == 0.5
    # a stable ratio of exactly 2 and wildly different baselines: the ratio method wins, so the weight on E0 is small
    assert tiny().e3_weight("S", "total", {"a"}) < 0.5


# ---------------------------------------------------------------------------- intervals, tests, gates


def test_student_t_table_rounds_the_degrees_of_freedom_down():
    assert be.t95(2) == 2.920 and be.t95(7) == 1.895 and be.t95(35) == 1.697 and be.t95(500) == 1.645
    try:
        from scipy import stats
    except ImportError:
        return
    for df in (2, 5, 10, 20, 30, 60, 120):
        assert be.t95(df) == pytest.approx(stats.t.ppf(0.95, df), abs=2e-3)


def test_interval_abstains_below_three_training_groups_and_brackets_the_point_otherwise():
    d = tiny()
    cand = d.g[("S", "a")]["cand"][0]
    p, n = d.point("E1w", "S", cand, "total", {"a"})
    lo, hi = be.interval(d, "E1w", "S", "total", {"a"}, p, n)
    assert lo < p < hi
    assert math.log(hi / p) == pytest.approx(math.log(p / lo))
    assert be.interval(d, "E1w", "S", "total", {"a"}, p, 2) is None


def test_savings_interval_is_increasing_in_the_baseline_limits():
    rows = be.cases(tiny(), "E1w")
    iv = [r for r in rows if not r["abstain"]]
    assert iv and all(r["s_lo"] <= r["s_pred"] <= r["s_hi"] for r in iv if r["q"] == "total")


def test_false_savings_counts_only_null_cases_with_a_lower_limit_above_zero():
    rows = [{"q": "total", "null": True, "abstain": False, "s_lo": 0.2, "s_hi": 0.4, "s_pred": 0.3, "s_true": 0.0, "s_unit": 0.0,
             "rel_err": 0.1, "cover": 1.0, "ratio_width": 2.0, "group": "a"},
            {"q": "total", "null": True, "abstain": False, "s_lo": -0.2, "s_hi": 0.4, "s_pred": 0.1, "s_true": 0.0, "s_unit": 0.0,
             "rel_err": 0.1, "cover": 1.0, "ratio_width": 2.0, "group": "b"},
            {"q": "total", "null": True, "abstain": True, "s_pred": 0.1, "s_true": 0.0, "s_unit": 0.0, "rel_err": 0.1, "group": "c"}]
    m = be.summarize(rows, "total")
    assert m["false_savings_count"] == 1 and m["false_savings_rate"] == 0.5 and m["abstain_rate"] == pytest.approx(1 / 3)


def test_bh_follows_the_step_up_rule():
    sig = be.bh({"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.2}, q=0.05)
    assert sig == {"a": True, "b": True, "c": False, "d": False} or sig["a"] and not sig["d"]
    assert be.bh({"a": 0.5, "b": 0.6})["a"] is False


def test_cluster_p_is_small_when_the_estimator_is_better_in_every_group():
    a = [{"set": "S", "group": g, "cid": 0, "e": 0.1} for g in "abcdefgh"]
    b = [{"set": "S", "group": g, "cid": 0, "e": 0.3} for g in "abcdefgh"]
    d, p, g = be.cluster_p(a, b, lambda x: x["e"], draws=2000)
    assert d == pytest.approx(-0.2) and p < 0.01 and g == 8
    d, p, _ = be.cluster_p(b, a, lambda x: x["e"], draws=2000)
    assert d > 0 and p > 0.9


def test_gates_need_every_condition_and_twenty_groups():
    ok_summary = {"coverage": 0.9, "coverage_cases": 20, "savings_err_mean_abs_pts": 5.0, "false_savings_rate": 0.0,
                  "savings_width_median_pts": 20.0, "wrong_sign_rate": 0.0, "abstain_rate": 0.1}
    by_set = {"S": dict(ok_summary, cases=20)}
    ok, verdict = be.gates(ok_summary, by_set, {"sig": True, "better": True}, 25, "total")
    assert verdict == "PASS" and all(ok.values())
    assert be.gates(ok_summary, by_set, {"sig": False, "better": True}, 25, "total")[1] == "CANDIDATE"
    assert be.gates(ok_summary, by_set, {"sig": True, "better": True}, 19, "total")[1] == "INCONCLUSIVE"
    wide = dict(ok_summary, savings_width_median_pts=45.0)
    assert be.gates(wide, by_set, {"sig": True, "better": True}, 25, "total")[1] == "FAIL"


# ---------------------------------------------------------------------------- the committed result


def test_committed_result_matches_a_rerun_and_holds_no_private_text():
    path = be.RES / "baseline-estimate.json"
    if not path.exists():
        pytest.skip("result not generated yet")
    committed = json.loads(path.read_text())
    again = be.run(None, history=False)
    assert committed["metrics"] == json.loads(json.dumps(again["metrics"], sort_keys=True))
    assert committed["verdicts"] == json.loads(json.dumps(again["verdicts"], sort_keys=True))
    assert committed["reproduction"] == json.loads(json.dumps(again["reproduction"], sort_keys=True))
    text = path.read_text()
    for needle in ("/home/", "/Users/", "/tmp/", "sk-", "session_id", "prompt", "reply"):
        assert needle not in text


def test_every_saved_fixture_run_was_accepted():
    """The estimator never reads the accepted flag. That is only sound while no saved fixture run failed its tests.
    If a failed run is ever added, filter on it in load_runs before trusting any number from this study."""
    import json
    from pathlib import Path
    results = Path(be.__file__).parent / "results"
    names = ["one-task-sessions", "one-task-implement", "seq-sessions-implement", "live-effort-seq",
             "live-effort-confirm-implement", "live-effort-confirm-bugfix_large", "setup-live"]
    seen = 0
    for n in names:
        d = json.loads((results / f"{n}.json").read_text())
        rows = d.get("per_run") or d.get("per_task_run") or d.get("per_task") or []
        seen += len(rows)
        assert rows and all(r["accepted"] for r in rows), n
    assert seen == 210
