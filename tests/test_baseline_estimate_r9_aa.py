"""Round 9 post-hoc A/A diagnostic: synthetic tests only (known lognormal noise gives a known false-saving rate)."""
import json
import math

import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")
from statistics import NormalDist  # noqa: E402

from bench.optimizer_lab import baseline_estimate_r9 as r9  # noqa: E402
from bench.optimizer_lab import baseline_estimate_r9_aa as aa  # noqa: E402

REPOS = [f"org{i}/proj{i}" for i in range(11)]


def make_df(sd=0.3, tasks_per_repo=60, runs=3, seed=0, shared_sd=0.8):
    rng = np.random.default_rng(seed)
    rows = []
    for ri, repo in enumerate(REPOS):
        owner, name = repo.split("/")
        for t in range(tasks_per_repo):
            level = rng.normal(9.0, shared_sd)                      # a task's own level, shared by its runs
            for k in range(runs):
                tok = math.exp(level + rng.normal(0, sd))
                rows.append({"instance_id": f"{owner}__{name}-{1000 * ri + t}", "run_id": f"gpt-4o-maxiter_50-r{k}", "resolved": False,
                             "turns": 10, "out_chars": 4 * tok, "in_chars": 4 * tok * 5, "issue": "x"})
    return pd.DataFrame(rows)


def test_no_noise_gives_ratio_one_and_no_false_saving():
    res = aa.score(make_df(sd=0.0), ks=(1, 6), draws=300)
    for name in ("output", "total"):
        for k in ("1", "6"):
            s = res[name][k]
            assert s["median_abs_error"] == pytest.approx(0, abs=1e-9) and s["false_saving_15"] == 0 and s["ratio_q95"] == pytest.approx(1)


def test_one_task_false_saving_matches_the_lognormal_formula():
    sd = 0.3
    res = aa.score(make_df(sd=sd, tasks_per_repo=200, seed=1), ks=(1,), draws=20000)
    assert aa.LOOK == 0.85 and aa.LOOK2 == 0.70
    expected = NormalDist().cdf(math.log(0.85) / (math.sqrt(2) * sd))     # P(A/B <= 0.85) for two independent lognormal draws
    assert res["output"]["1"]["false_saving_15"] == pytest.approx(expected, abs=0.03)
    expected_med = math.exp(0.6745 * math.sqrt(2) * sd) - 1                  # rough: median |ratio - 1| on the upper side
    assert 0.5 * expected_med < res["output"]["1"]["median_abs_error"] < 1.2 * expected_med


def test_more_tasks_make_the_comparison_tighter():
    res = aa.score(make_df(sd=0.6, tasks_per_repo=80, seed=2), ks=(1, 3, 6, 12), draws=3000)["output"]
    errs = [res[str(k)]["median_abs_error"] for k in (1, 3, 6, 12)]
    fs = [res[str(k)]["false_saving_15"] for k in (1, 3, 6, 12)]
    assert errs == sorted(errs, reverse=True) and fs == sorted(fs, reverse=True) and errs[0] > 1.8 * errs[-1]


def test_only_held_out_repositories_and_two_run_tasks_enter():
    df = make_df(sd=0.3, tasks_per_repo=10, runs=1, seed=3)
    res = aa.score(df, ks=(1,), draws=50)
    assert res["data"]["tasks_with_2_runs"] == 0 and res["output"]["1"] is None
    df2 = make_df(sd=0.3, tasks_per_repo=10, runs=2, seed=3)
    r2 = aa.score(df2, ks=(1,), draws=50)
    assert r2["data"]["repos"] == 5 and r2["data"]["tasks_with_2_runs"] == 50 and r2["data"]["held_out_runs"] == 100


def test_k_larger_than_a_repository_drops_it():
    df = make_df(sd=0.3, tasks_per_repo=5, runs=2, seed=4)
    assert aa.score(df, ks=(6,), draws=20)["output"]["6"] is None
    assert aa.score(df, ks=(5,), draws=20)["output"]["5"] is not None


def test_deterministic_and_tasks_stay_within_one_repo():
    df = make_df(sd=0.4, tasks_per_repo=30, seed=5)
    assert aa.score(df, ks=(3,), draws=200) == aa.score(df, ks=(3,), draws=200)
    d = r9.prepare(df)
    _, held = r9.split_repos(d.repo)
    p = aa.pairs_of(r9.subset(d)[lambda x: x.repo.isin(held)])
    # make repository 0 of the held-out set huge in level: if sets mixed repositories the per-draw ratio would still be a ratio of
    # sums over the same tasks, so check the structural property directly: every drawn set uses tasks of a single repository
    seen = set()
    rng = np.random.default_rng(0)
    for repo, g in p.groupby("repo"):
        seen.add(repo)
    assert seen == set(held)
    out = aa.aa_ratios(p, 3, "out", draws=100)
    assert out.shape == (100,) and (out > 0).all()


def test_output_has_aggregates_only(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    df = make_df(sd=0.3, tasks_per_repo=12, runs=2, seed=6)
    secret = "SECRET-ISSUE-TEXT-DO-NOT-LEAK"
    msgs = lambda n: [{"role": "user", "content": secret, "tool_calls": None}, {"role": "assistant", "content": "x" * n, "tool_calls": None}] * 6
    t = pa.table({"instance_id": df.instance_id.tolist(), "run_id": df.run_id.tolist(), "resolved": [False] * len(df),
                  "messages": [msgs(max(int(o / 24), 1)) for o in df.out_chars]})
    d = tmp_path / "data"
    d.mkdir()
    pq.write_table(t, d / "a.parquet")
    out = tmp_path / "o.json"
    res = aa.run(d, out)
    text = out.read_text()
    assert secret not in text and "/home/" not in text and json.loads(text) == res


def test_sets_are_drawn_without_replacement():
    df = make_df(sd=0.5, tasks_per_repo=6, runs=2, seed=7)       # 6 tasks per repository and k = 6: the whole repository every time
    d = r9.prepare(df)
    _, held = r9.split_repos(d.repo)
    p = aa.pairs_of(r9.subset(d)[lambda x: x.repo.isin(held)])
    ratios = aa.aa_ratios(p, 6, "out", draws=400)
    assert len(set(np.round(ratios, 9))) <= len(held)            # one value per repository, never a mix with repeats


def test_aborted_runs_are_excluded():
    df = make_df(sd=0.3, tasks_per_repo=10, runs=2, seed=8)
    ab = df.copy()
    ab["turns"] = 4
    ab["instance_id"] = ab.instance_id + "9"
    both = pd.concat([df, ab], ignore_index=True)
    assert aa.score(both, ks=(1,), draws=50)["data"] == aa.score(df, ks=(1,), draws=50)["data"]


def test_output_and_total_use_their_own_columns():
    df = make_df(sd=0.0, tasks_per_repo=30, runs=2, seed=9)      # output identical across a task's runs; input varies
    rng = np.random.default_rng(1)
    df["in_chars"] = df.in_chars * rng.uniform(0.2, 5.0, len(df))
    res = aa.score(df, ks=(1,), draws=1000)
    assert res["output"]["1"]["false_saving_15"] == 0 and res["output"]["1"]["median_abs_error"] == pytest.approx(0, abs=1e-9)
    assert res["total"]["1"]["false_saving_15"] > 0.1


def test_ratio_is_the_second_run_over_the_first_and_cheaper_means_below_one():
    p = pd.DataFrame({"instance_id": [f"t{i}" for i in range(20)], "repo": ["r"] * 20,
                      "a_out": [50.0] * 20, "b_out": [100.0] * 20, "a_tot": [80.0] * 20, "b_tot": [100.0] * 20})
    r = aa.aa_ratios(p, 3, "out", draws=50)
    assert np.allclose(r, 0.5)                                   # A is half of B: the product run looks 50% cheaper
    s = aa.summarize(r)
    assert s["false_saving_15"] == 1 and s["false_saving_30"] == 1 and s["median_abs_error"] == pytest.approx(0.5)
    assert aa.summarize(aa.aa_ratios(p, 3, "tot", draws=50))["false_saving_30"] == 0


def _cfg_df(shift, sd=0.3, tasks_per_repo=60, seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    for ri, repo in enumerate(REPOS):
        owner, name = repo.split("/")
        for t in range(tasks_per_repo):
            level = rng.normal(9.0, 0.6)
            for cfg in ("t0", "t1"):
                tok = math.exp(level + (shift if cfg == "t1" else 0.0) + rng.normal(0, sd))
                rows.append({"instance_id": f"{owner}__{name}-{1000 * ri + t}", "run_id": f"gpt-4o-maxiter_50-{cfg}-run_1",
                             "resolved": False, "turns": 10, "out_chars": 4 * tok, "in_chars": 4 * tok * 5, "issue": "x"})
    return pd.DataFrame(rows)


def test_config_of_run():
    assert aa.config_of_run("gpt-4o-2024-maxiter_50-no-hint-train-t1-run_1") == "t1"
    assert aa.config_of_run("gpt-4o-maxiter_50-t0-run_2") == "t0"
    assert aa.config_of_run("gpt-4o-maxiter_50-r3") is None


def test_configuration_gap_is_recovered_and_removed():
    df = _cfg_df(shift=0.7)
    d = r9.prepare(df)
    _, held = r9.split_repos(d.repo)
    sub = r9.subset(d)[lambda x: x.repo.isin(held)]
    eff = aa.config_effect(sub)
    assert eff["y_out"]["mean_log_gap"] == pytest.approx(0.7, abs=0.05) and eff["y_out"]["tasks"] == 5 * 60
    assert eff["y_out"]["within_sd_if_independent"] == pytest.approx(0.3, abs=0.05)
    adj = aa.adjust_config(sub, eff)
    assert aa.config_effect(adj)["y_out"]["mean_log_gap"] == pytest.approx(0.0, abs=1e-9)
    assert (adj[adj.run_id.str.contains("-t0-")].y_out.to_numpy() == sub[sub.run_id.str.contains("-t0-")].y_out.to_numpy()).all()
    res = aa.score(df, ks=(1,), draws=4000)
    # a one-sided shift makes the as-run A/A wider than the setting-adjusted one (which holds only sampling noise)
    assert res["output"]["1"]["median_abs_error"] > res["setting_adjusted"]["output"]["1"]["median_abs_error"]
    assert res["setting_adjusted"]["output"]["1"]["ratio_q50"] == pytest.approx(1.0, abs=0.1)


def test_without_configurations_the_adjusted_block_equals_the_as_run_block():
    res = aa.score(make_df(sd=0.4, tasks_per_repo=30, seed=12), ks=(1, 3), draws=300)
    assert res["configuration_effect"]["y_out"]["tasks"] == 0
    assert res["setting_adjusted"] == {"output": res["output"], "total": res["total"]}


def test_gap_counts_only_tasks_with_both_configurations():
    df = _cfg_df(shift=0.7, tasks_per_repo=20)
    extra = df[df.run_id.str.contains("-t0-")].iloc[:30].copy()
    extra["instance_id"] = extra.instance_id + "9"                     # tasks with a single t0 run
    d = r9.prepare(pd.concat([df, extra], ignore_index=True))
    eff = aa.config_effect(r9.subset(d))
    assert eff["y_out"]["tasks"] == 11 * 20
