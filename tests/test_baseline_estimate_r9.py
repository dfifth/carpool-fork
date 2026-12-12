"""Round 9 (addendum J): tests on synthetic data only, written before the real scoring run. The synthetic trajectories carry a known
signal (or none), so a predictor that uses the issue text must win when the text carries signal and must not win when it does not.
The packages pandas, pyarrow and scikit-learn are not dependencies of carpool; the tests skip when they are missing."""
import json
import math
import random

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")
np = pytest.importorskip("numpy")

from bench.optimizer_lab import baseline_estimate_r9 as r9  # noqa: E402

REPOS = [f"org{i}/proj{i}" for i in range(11)]
WORDS_HI = ["crash", "traceback", "deadlock", "segfault", "regression", "concurrency"]
WORDS_LO = ["typo", "docs", "rename", "comment", "spelling", "formatting"]


# ----- synthetic data ------------------------------------------------------------------------------------------------------

def make_df(signal=1.0, noise=0.2, per_task=3, tasks_per_repo=14, seed=3, abort_share=0.2, model="gpt-4o", maxiter=50):
    """One row per trajectory in the shape trajectory_row() returns. The issue text holds words that predict the cost when signal > 0."""
    rng = random.Random(seed)
    rows = []
    for ri, repo in enumerate(REPOS):
        owner, name = repo.split("/")
        for t in range(tasks_per_repo):
            iid = f"{owner}__{name}-{1000 * ri + t}"
            hi = rng.random() < 0.5
            words = [rng.choice(WORDS_HI if hi else WORDS_LO) for _ in range(6)] + [rng.choice(["the", "a", "bug", "fix"]) for _ in range(6)]
            issue = " ".join(words)
            base = 9.0 + signal * (1.0 if hi else -1.0)
            for k in range(per_task):
                out_tok = math.exp(base + rng.gauss(0, noise))
                aborted = rng.random() < abort_share
                rows.append({"instance_id": iid, "run_id": f"{model}-maxiter_{maxiter}-run{k}", "resolved": False,
                             "turns": 4 if aborted else 12, "out_chars": 4 * out_tok, "in_chars": 4 * out_tok * 10,
                             "issue": issue})
    return pd.DataFrame(rows)


# ----- naming and split ----------------------------------------------------------------------------------------------------

def test_repo_of_and_config_of():
    assert r9.repo_of("getmoto__moto-5321") == "getmoto/moto"
    assert r9.repo_of("iterative__dvc-1234") == "iterative/dvc"
    assert r9.repo_of("a__b-c-12") == "a/b-c"          # only the final number is dropped
    assert r9.config_of("gpt-4o-2024-maxiter_50_N_v1") == ("gpt-4o", 50)
    assert r9.config_of("claude-3-5-sonnet-20241022-maxiter_30") == ("claude-3-5-sonnet", 30)
    assert r9.config_of("unknown-run") == (None, None)


def test_split_is_sha1_order_and_ignores_input_order():
    repos = list(REPOS)
    dev, held = r9.split_repos(repos)
    assert len(dev) == 6 and len(held) == 5 and not set(dev) & set(held)
    shuffled = list(reversed(repos)) + repos[:3]           # order and duplicates must not matter
    assert r9.split_repos(shuffled) == (dev, held)
    import hashlib
    order = sorted(repos, key=lambda r: hashlib.sha1(r.encode()).hexdigest())
    assert dev == order[:6] and held == order[6:]


def test_split_of_the_registered_repos_is_the_registered_one():
    names = ["dask/dask", "Project-MONAI/MONAI", "facebookresearch/hydra", "python/mypy", "modin-project/modin", "pydantic/pydantic",
             "iterative/dvc", "bokeh/bokeh", "getmoto/moto", "pandas-dev/pandas", "conan-io/conan"]
    dev, held = r9.split_repos(names)
    assert set(dev) == set(names[:6]) and set(held) == set(names[6:])


# ----- trajectory rows -----------------------------------------------------------------------------------------------------

def test_trajectory_row_counts_characters_and_context():
    msgs = [{"role": "system", "content": "s" * 10},
            {"role": "user", "content": "i" * 20},
            {"role": "assistant", "content": "a" * 5, "tool_calls": [{"function": {"name": "ab", "arguments": "x" * 8}}]},
            {"role": "tool", "content": "t" * 30},
            {"role": "assistant", "content": "b" * 7}]
    r = r9.trajectory_row("o__r-1", "gpt-4o-maxiter_50", True, msgs)
    assert r["turns"] == 2
    assert r["out_chars"] == (5 + 8 + 2) + 7
    # context before turn 1: system 10 + user 20 = 30; before turn 2: 30 + 15 (turn 1) + 30 (tool) = 75
    assert r["in_chars"] == 30 + 75
    assert r["issue"] == "i" * 20 and r["resolved"] is True


def test_issue_is_the_first_user_message_not_a_later_one():
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "first issue text"},
            {"role": "assistant", "content": "a"}, {"role": "user", "content": "later follow-up"},
            {"role": "assistant", "content": "b"}]
    assert r9.trajectory_row("o__r-1", "x", False, msgs)["issue"] == "first issue text"


def test_trajectory_row_handles_list_content_and_empty():
    msgs = [{"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}]},
            {"role": "assistant", "content": None, "tool_calls": None}]
    r = r9.trajectory_row("o__r-1", "x", False, msgs)
    assert r["issue"] == "hello world" and r["turns"] == 1 and r["out_chars"] == 0
    e = r9.trajectory_row("o__r-1", "x", False, [])
    assert e["turns"] == 0 and e["issue"] == ""


def test_extract_rows_parquet_round_trip(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    msgs = [{"role": "user", "content": "fix the bug", "tool_calls": None},
            {"role": "assistant", "content": "ok", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}]
    table = pa.table({"instance_id": ["o__r-1", "o__r-2"], "run_id": ["gpt-4o-maxiter_50", "gpt-4o-maxiter_50"],
                      "resolved": [True, False], "messages": [msgs, msgs], "extra": [1, 2]})
    sub = tmp_path / "shards"
    sub.mkdir()
    pq.write_table(table, sub / "a.parquet", row_group_size=1)
    pq.write_table(table.slice(0, 1), sub / "b.parquet")
    df = r9.extract_rows(sorted(sub.glob("*.parquet")))
    assert len(df) == 3 and set(df.columns) == {"instance_id", "run_id", "resolved", "turns", "out_chars", "in_chars", "issue"}
    assert (df.turns == 1).all() and (df.out_chars == 2 + 1 + 2).all() and (df.issue == "fix the bug").all()


# ----- derived columns and subset ------------------------------------------------------------------------------------------

def test_prepare_and_subset():
    df = make_df(per_task=1, tasks_per_repo=2)
    odd = df.iloc[:3].copy()
    odd["run_id"] = "claude-3-5-sonnet-maxiter_50"
    d = r9.prepare(pd.concat([df, odd], ignore_index=True))
    assert {"repo", "model", "maxiter", "y_out", "y_tot", "issue_len"} <= set(d.columns)
    assert np.allclose(d.y_out, np.log(d.out_chars / 4))
    assert np.allclose(d.y_tot, np.log((d.in_chars + d.out_chars) / 4))
    s = r9.subset(d)
    assert (s.model == "gpt-4o").all() and (s.maxiter == 50).all() and len(s) == len(df)


# ----- predictors ----------------------------------------------------------------------------------------------------------

def _frames(**kw):
    d = r9.prepare(make_df(**kw))
    d = d[d.turns >= r9.MIN_TURNS]
    dev, held = r9.split_repos(d.repo)
    return d[d.repo.isin(dev)], d[d.repo.isin(held)]


def test_p0_is_the_training_median_and_ignores_the_test_targets():
    tr, te = _frames()
    p = r9.fit_predict(tr, te, "y_out")
    assert np.allclose(p["P0"], tr.y_out.median())
    te2 = te.copy()
    te2["y_out"] = te2.y_out + 5.0
    assert np.allclose(r9.fit_predict(tr, te2, "y_out")["P0"], p["P0"])
    assert np.allclose(r9.fit_predict(tr, te2, "y_out")["P2"], p["P2"])       # no test target leaks into a trained predictor


def test_p1_recovers_a_linear_issue_length_slope():
    tr, te = _frames()
    tr = tr.copy()
    te = te.copy()
    tr["y_out"] = 2.0 + 0.5 * tr.issue_len
    te["y_out"] = 2.0 + 0.5 * te.issue_len
    p = r9.fit_predict(tr, te, "y_out")
    assert np.allclose(p["P1"], te.y_out, atol=1e-6)


def test_p2_beats_the_median_when_the_text_carries_signal():
    tr, te = _frames(signal=1.0, noise=0.2)
    p = r9.fit_predict(tr, te, "y_out")
    m0, m2 = r9.metrics(te.y_out, p["P0"]), r9.metrics(te.y_out, p["P2"])
    assert m2["mae_log"] < 0.5 * m0["mae_log"] and m2["r2"] > 0.7 and m0["r2"] < 0.05


def test_p2_does_not_beat_the_median_on_pure_noise():
    tr, te = _frames(signal=0.0, noise=1.0, seed=11)
    p = r9.fit_predict(tr, te, "y_out")
    m0, m2 = r9.metrics(te.y_out, p["P0"]), r9.metrics(te.y_out, p["P2"])
    assert m2["mae_log"] > 0.9 * m0["mae_log"]


def test_oracle_is_the_mean_of_the_other_runs_of_the_same_task():
    tr, te = _frames(per_task=3, abort_share=0.0)
    p = r9.fit_predict(tr, te, "y_out")
    t = te.assign(O=p["O"])
    for iid, g in t.groupby("instance_id"):
        for i, row in g.iterrows():
            others = g.drop(index=i).y_out
            assert row.O == pytest.approx(others.mean())


def test_oracle_falls_back_to_the_median_for_a_single_run():
    tr, te = _frames(per_task=1)
    p = r9.fit_predict(tr, te, "y_out")
    assert np.allclose(p["O"], tr.y_out.median())


# ----- metrics and variance ------------------------------------------------------------------------------------------------

def test_metrics_perfect_and_constant():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = r9.metrics(y, y)
    assert m["mae_log"] == 0 and m["r2"] == 1 and m["median_ratio_err"] == 0
    c = r9.metrics(y, np.full(4, y.mean()))
    assert c["r2"] == pytest.approx(0.0)
    # a prediction 0.5 above on the log scale is exp(0.5) - 1 above on the ratio scale
    assert r9.metrics(y, y + 0.5)["median_ratio_err"] == pytest.approx(math.exp(0.5) - 1)
    assert r9.metrics(y, y - 0.5)["median_ratio_err"] == pytest.approx(1 - math.exp(-0.5))


def test_variance_split_recovers_known_components():
    rng = np.random.default_rng(5)
    rows = []
    for i in range(400):
        mu = rng.normal(0, 0.5)
        for _ in range(3):
            rows.append({"instance_id": f"t{i}", "y": mu + rng.normal(0, 1.0)})
    v = r9.variance_split(pd.DataFrame(rows), "y")
    assert v["tasks"] == 400
    assert v["within_sd"] == pytest.approx(1.0, abs=0.06) and v["between_sd"] == pytest.approx(0.5, abs=0.08)
    assert v["icc"] == pytest.approx(0.2, abs=0.05)


def test_variance_split_ignores_single_run_tasks_and_handles_none():
    df = pd.DataFrame({"instance_id": ["a", "b", "c"], "y": [1.0, 2.0, 3.0]})
    v = r9.variance_split(df, "y")
    assert v["within_sd"] is None and v["icc"] is None and v["tasks"] == 0
    df2 = pd.DataFrame({"instance_id": ["a", "a", "b"], "y": [1.0, 3.0, 9.0]})
    v2 = r9.variance_split(df2, "y")
    assert v2["tasks"] == 1 and v2["within_sd"] is None          # one task with two runs is too few to split variance


# ----- gates ---------------------------------------------------------------------------------------------------------------

def fake_ev(gain_out=0.0, gain_tot=0.0, err_out=0.6, err_tot=0.8, sd=0.9, icc=0.2):
    def tgt(gain, err):
        return {"P0": {"mae_log": 1.0, "r2": 0.0, "median_ratio_err": 0.6},
                "P1": {"mae_log": 1.0, "r2": 0.0, "median_ratio_err": err},
                "P2": {"mae_log": 1.0 - gain, "r2": 0.0, "median_ratio_err": err},
                "variance": {"tasks": 100, "within_sd": sd, "between_sd": 0.5, "icc": icc}}
    return {"y_out": tgt(gain_out, err_out), "y_tot": tgt(gain_tot, err_tot)}


def test_m1_boundary_needs_both_targets():
    assert r9.claims(fake_ev(0.10, 0.10))["m1"]["holds"] is True
    assert r9.claims(fake_ev(0.0999, 0.20))["m1"]["holds"] is False
    assert r9.claims(fake_ev(0.20, 0.0999))["m1"]["holds"] is False


def test_m2_boundary_uses_the_best_of_p1_and_p2_on_both_targets():
    assert r9.claims(fake_ev(err_out=0.30, err_tot=0.30))["m2"]["holds"] is True
    assert r9.claims(fake_ev(err_out=0.3001, err_tot=0.2))["m2"]["holds"] is False
    assert r9.claims(fake_ev(err_out=0.2, err_tot=0.3001))["m2"]["holds"] is False


def test_verdict_needs_m1_and_m2_and_m3_is_descriptive():
    good = r9.claims(fake_ev(0.2, 0.2, 0.2, 0.2, sd=0.1))
    assert good["verdict"] == "SUPPORTED" and good["m3"]["holds"] is False
    only_m1 = r9.claims(fake_ev(0.2, 0.2, 0.6, 0.8))
    assert only_m1["verdict"] == "NOT SUPPORTED"
    only_m2 = r9.claims(fake_ev(0.0, 0.0, 0.2, 0.2))
    assert only_m2["verdict"] == "NOT SUPPORTED"
    assert r9.claims(fake_ev(sd=0.5))["m3"]["holds"] is True and r9.claims(fake_ev(sd=0.4999))["m3"]["holds"] is False
    nones = fake_ev()
    nones["y_out"]["variance"]["within_sd"] = None
    assert r9.claims(nones)["m3"]["holds"] is False


# ----- end to end on synthetic data ----------------------------------------------------------------------------------------

def test_score_supports_a_text_signal_and_rejects_noise():
    sig = r9.score(make_df(signal=1.0, noise=0.1, seed=4))
    assert sig["claims"]["verdict"] == "SUPPORTED"
    noise = r9.score(make_df(signal=0.0, noise=1.0, seed=4))
    assert noise["claims"]["verdict"] == "NOT SUPPORTED" and noise["claims"]["m3"]["holds"] is True


def test_score_uses_only_the_gpt4o_50_subset_and_drops_aborted_runs():
    df = make_df(signal=1.0, noise=0.1, abort_share=0.25, seed=6)
    other = make_df(signal=-1.0, noise=0.1, seed=7, model="claude-3-5-sonnet", maxiter=50)
    other["run_id"] = other.run_id + "-other"
    capped = make_df(signal=-1.0, noise=0.1, seed=12, model="gpt-4o", maxiter=30)       # same model, other iteration cap
    capped["run_id"] = capped.run_id + "-capped"
    both = pd.concat([df, other, capped], ignore_index=True)
    a, b = r9.score(df), r9.score(both)
    assert b["held_out"] == a["held_out"]                  # a different model's runs never enter the scoring subset
    assert b["data"]["trajectories"] == 3 * a["data"]["trajectories"]
    assert 0.1 < a["aborted_share"]["gpt4o_50"] < 0.4
    d = r9.prepare(df)
    assert a["data"]["held_out_runs"] + a["data"]["train_runs"] == int((d.turns >= r9.MIN_TURNS).sum())


def test_score_training_uses_only_development_repos():
    df = make_df(signal=1.0, noise=0.1, seed=8)
    base = r9.score(df)
    d = r9.prepare(df)
    dev, held = r9.split_repos(d.repo)
    scrambled = df.copy()
    isheld = scrambled.instance_id.map(r9.repo_of).isin(held)
    scrambled.loc[isheld, "out_chars"] = scrambled.loc[isheld, "out_chars"] * 3.0      # change held-out targets only
    changed = r9.score(scrambled)
    # a change to held-out targets alone moves the held-out error and leaves the split alone
    assert changed["held_out"]["y_out"]["P0"]["mae_log"] != pytest.approx(base["held_out"]["y_out"]["P0"]["mae_log"])
    assert changed["split"] == base["split"]
    # a change to development repos alone must change the predictors but not the held-out target statistics
    s2 = df.copy()
    isdev = s2.instance_id.map(r9.repo_of).isin(dev)
    s2.loc[isdev, "out_chars"] = s2.loc[isdev, "out_chars"] * 3.0
    c2 = r9.score(s2)
    assert c2["held_out"]["y_out"]["sd_of_target"] == pytest.approx(base["held_out"]["y_out"]["sd_of_target"])
    assert c2["held_out"]["y_out"]["P0"]["mae_log"] != pytest.approx(base["held_out"]["y_out"]["P0"]["mae_log"])


def test_score_is_deterministic():
    df = make_df(seed=9)
    assert r9.score(df) == r9.score(df)


def test_output_has_aggregates_only(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    df = make_df(signal=1.0, noise=0.2, seed=2, tasks_per_repo=6)
    secret = "SECRET-ISSUE-TEXT-DO-NOT-LEAK"
    msgs = lambda iss, n: [{"role": "user", "content": iss + " " + secret, "tool_calls": None},
                           {"role": "assistant", "content": "x" * n, "tool_calls": None}] * 6
    rows = [(r.instance_id, r.run_id, False, msgs(r.issue, int(r.out_chars / 4 / 6) + 1)) for r in df.itertuples()]
    table = pa.table({"instance_id": [r[0] for r in rows], "run_id": [r[1] for r in rows], "resolved": [r[2] for r in rows],
                      "messages": [r[3] for r in rows]})
    d = tmp_path / "data"
    d.mkdir()
    pq.write_table(table, d / "a.parquet")
    out = tmp_path / "out.json"
    res = r9.run(d, out)
    text = out.read_text()
    assert secret not in text and "crash" not in text and "typo" not in text
    assert json.loads(text) == res
    assert "/home/" not in text and "/tmp/" not in text
    assert set(res) >= {"split", "data", "aborted_share", "claims", "held_out", "held_out_by_repo"}
    assert res["data"]["trajectories"] == len(rows)
