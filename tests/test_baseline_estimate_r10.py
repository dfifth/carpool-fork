"""Round 10 (addendum K): tests on synthetic transcripts only, written before the real scoring run. The synthetic prompts carry a known
signal (or none) and embeddings come from a hashing stand-in, so a learned model must win when the prompt carries signal and must not
when it does not. Needs pandas, scikit-learn, lightgbm and scipy; skips otherwise (none is a dependency of carpool)."""
import hashlib
import json
import math
import random

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")
pytest.importorskip("lightgbm")

from bench.optimizer_lab import baseline_estimate_r10 as r10  # noqa: E402

CATS = ["debugging", "algorithms", "refactoring", "api_integration", "supplement", "data_processing", "math_problems", "code_generation",
        "hf_trace", "shell_devops"]
HI = ["concurrency", "deadlock", "migration", "distributed", "regression", "pipeline", "framework"]
LO = ["typo", "rename", "comment", "docstring", "spelling", "formatting", "trivial"]
FILL = ["please", "the", "function", "code", "this", "and", "in", "a"]


def fake_embed(texts, dim=64):
    out = np.zeros((len(texts), dim), np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, int(hashlib.sha1(w.encode()).hexdigest(), 16) % dim] += 1.0
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(n == 0, 1, n)


def make_df(signal=1.5, noise=0.3, per_cat=30, seed=1):
    rng = random.Random(seed)
    rows = []
    for c in CATS:
        for _ in range(per_cat):
            hi = rng.random() < 0.5
            prompt = " ".join([rng.choice(HI if hi else LO) for _ in range(3)] + [rng.choice(FILL) for _ in range(rng.randint(3, 12))])
            y = 7.0 + signal * (1.0 if hi else -1.0) + rng.gauss(0, noise)
            out = math.exp(y)
            rows.append({"prompt": prompt, "out": out, "total": out * 20, "calls": 5, "prompts": 1, "model": "m", "category": c,
                         "y_out": y, "y_tot": y + math.log(20)})
    return pd.DataFrame(rows)


@pytest.fixture(autouse=True)
def quick_mlp(monkeypatch):
    monkeypatch.setattr(r10, "MLP_SEEDS", 2)


# ----- reading transcripts ---------------------------------------------------------------------------------------------------

def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


def asst(mid, out, inp=1, cw=0, cr=0, model="mm", uuid="u"):
    return {"type": "assistant", "uuid": uuid, "message": {"id": mid, "model": model, "role": "assistant", "content": [],
                                                           "usage": {"output_tokens": out, "input_tokens": inp, "cache_creation_input_tokens": cw,
                                                                     "cache_read_input_tokens": cr}}}


def user(text):
    return {"type": "user", "message": {"role": "user", "content": text}}


def test_text_of():
    assert r10._text_of("hello") == "hello" and r10._text_of("  ") is None and r10._text_of(None) is None
    assert r10._text_of([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "a b"
    assert r10._text_of([{"type": "tool_result", "content": "x"}, {"type": "text", "text": "y"}]) is None
    assert r10._text_of([{"type": "image"}]) is None


def test_parse_session_takes_the_largest_usage_per_message_and_counts_prompts(tmp_path):
    p = tmp_path / "s.jsonl"
    write_jsonl(p, [user("first prompt"),
                    asst("m1", out=2, inp=10, cw=100, cr=1000, uuid="a"),
                    asst("m1", out=50, inp=10, cw=100, cr=1000, uuid="b"),         # the same API message again, final count larger
                    {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": "r"}]}},
                    asst("m2", out=30, inp=5, cw=0, cr=2000, model="<synthetic>"),
                    {"type": "user", "isSidechain": True, "message": {"role": "user", "content": "sub prompt"}},
                    user("second prompt")])
    s = r10.parse_session(p)
    assert s["out"] == 50 + 30 and s["calls"] == 2
    assert s["total"] == (50 + 10 + 100 + 1000) + (30 + 5 + 0 + 2000)
    assert s["prompt"] == "first prompt" and s["prompts"] == 2
    assert s["model"] == "mm"                                                         # the synthetic placeholder never counts as the model


def test_parse_session_survives_bad_lines(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text('{"type": "user", "message": {"content": "hi"}}\nnot json\n[1, 2]\n' + json.dumps(asst("m", 7)) + "\n")
    s = r10.parse_session(p)
    assert s["prompt"] == "hi" and s["out"] == 7


def test_load_sessions_uses_the_category_directory_and_drops_empty(tmp_path):
    write_jsonl(tmp_path / "session" / "debugging" / "a.jsonl", [user("p1"), asst("m", 10)])
    write_jsonl(tmp_path / "session" / "algorithms" / "b.jsonl", [user("p2"), asst("m", 20)])
    write_jsonl(tmp_path / "session" / "algorithms" / "c.jsonl", [user("p3")])             # no usage: dropped
    df = r10.load_sessions(tmp_path)
    assert sorted(df.category) == ["algorithms", "debugging"] and df.attrs["dropped"] == 1
    assert np.allclose(sorted(df.y_out), sorted(np.log([10, 20])))


def test_split_categories_is_sha1_order_and_ignores_input_order():
    dev, held = r10.split_categories(CATS)
    assert len(dev) == 6 and len(held) == 4
    order = sorted(CATS, key=lambda c: hashlib.sha1(c.encode()).hexdigest())
    assert dev == order[:6] and held == order[6:]
    assert r10.split_categories(list(reversed(CATS)) + CATS[:3]) == (dev, held)
    assert set(held) == {"math_problems", "code_generation", "hf_trace", "shell_devops"}          # the registered held-out categories


def test_registered_constants():
    assert (r10.N_DEV, r10.M1_RATIO, r10.M2_MAX_MEDIAN_ERR, r10.KNN_K) == (6, 0.9, 0.30, 15)
    assert r10.GRIDS == {"P2": (1, 3, 10, 30), "P4": (1, 10, 100)} and r10.ENSEMBLE == ("P2", "P3", "P4", "P5")


def test_eng_features_flags_and_counts():
    f = r10.eng_features(["Fix the bug.\nWrite a test?", "```\ncode\n```"])
    assert f.shape == (2, 6 + len(r10.VERBS))
    names = r10.VERBS
    assert f[0, 6 + names.index("fix")] == 1 and f[0, 6 + names.index("write")] == 1 and f[0, 6 + names.index("debug")] == 0
    assert f[0, 2] == 1 and f[0, 5] == 1 and f[1, 3] == 1


# ----- models --------------------------------------------------------------------------------------------------------------

def _frames(**kw):
    df = make_df(**kw)
    emb = fake_embed(df.prompt.tolist())
    dev_cats, held_cats = r10.split_categories(df.category)
    d, h = df.category.isin(dev_cats).to_numpy(), df.category.isin(held_cats).to_numpy()
    return df[d].reset_index(drop=True), df[h].reset_index(drop=True), emb[d], emb[h]


def test_p0_is_the_training_median_and_p1_recovers_a_length_slope():
    dev, held, ed, eh = _frames()
    assert np.allclose(r10.model_preds("P0", None, dev, held, ed, eh, "y_out"), dev.y_out.median())
    dev, held = dev.copy(), held.copy()
    dev["y_out"] = 2 + 0.7 * np.log1p(dev.prompt.str.len())
    held["y_out"] = 2 + 0.7 * np.log1p(held.prompt.str.len())
    assert np.allclose(r10.model_preds("P1", None, dev, held, ed, eh, "y_out"), held.y_out, atol=1e-6)


@pytest.mark.parametrize("name,hp", [("P2", 3), ("P3", None), ("P4", 1), ("P5", None), ("P6", None)])
def test_every_learned_model_beats_the_median_when_the_prompt_carries_signal(name, hp):
    dev, held, ed, eh = _frames()
    p = r10.model_preds(name, hp, dev, held, ed, eh, "y_out")
    m0 = r10.metrics(held.y_out, r10.model_preds("P0", None, dev, held, ed, eh, "y_out"))
    m = r10.metrics(held.y_out, p)
    assert m["mae_log"] < 0.75 * m0["mae_log"] and m["r2"] > 0.3 and m["spearman"] > 0.5


@pytest.mark.parametrize("name,hp", [("P2", 3), ("P3", None), ("P4", 1), ("P5", None), ("P6", None)])
def test_no_model_uses_the_held_out_targets(name, hp):
    dev, held, ed, eh = _frames(seed=4)
    a = r10.model_preds(name, hp, dev, held, ed, eh, "y_out")
    held2 = held.copy()
    held2["y_out"] = held2.y_out + 5
    assert np.allclose(a, r10.model_preds(name, hp, dev, held2, ed, eh, "y_out"))


def test_knn_is_the_mean_of_the_nearest_training_targets():
    dev, held, ed, eh = _frames(per_cat=20)
    p = r10.model_preds("P6", None, dev, held, ed, eh, "y_out")
    i = 0
    nn = np.argsort(-(eh[i] @ ed.T))[:r10.KNN_K]
    assert p[i] == pytest.approx(dev.y_out.to_numpy()[nn].mean())


def test_metrics_perfect_constant_and_spearman():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = r10.metrics(y, y)
    assert m["mae_log"] == 0 and m["r2"] == 1 and m["median_ratio_err"] == 0 and m["spearman"] == pytest.approx(1)
    c = r10.metrics(y, np.full(4, 2.5))
    assert c["r2"] == pytest.approx(0) and c["spearman"] is None
    assert r10.metrics(y, y + 0.5)["median_ratio_err"] == pytest.approx(math.exp(0.5) - 1)


# ----- selection and claims ------------------------------------------------------------------------------------------------

def test_selection_picks_a_learned_model_on_signal_and_p0_on_noise():
    dev, held, ed, eh = _frames(signal=1.5, noise=0.2)
    table, chosen = r10.select_model(dev, ed)
    assert chosen != "P0" and set(table) == {"P0", *r10.LEARNED}
    assert table[chosen]["dev_loco_mae"] < table["P0"]["dev_loco_mae"] and chosen == min(r10.LEARNED, key=lambda n: table[n]["dev_loco_mae"])
    dev, held, ed, eh = _frames(signal=0.0, noise=1.0, seed=7)
    table, chosen = r10.select_model(dev, ed)
    if chosen != "P0":
        assert table[chosen]["dev_loco_mae"] < table["P0"]["dev_loco_mae"]
    assert chosen == "P0"


def test_selection_uses_only_development_rows_and_grid_choice_is_recorded():
    dev, held, ed, eh = _frames(seed=5)
    t1, c1 = r10.select_model(dev, ed)
    assert t1["P2"]["hp"] in r10.GRIDS["P2"] and t1["P4"]["hp"] in r10.GRIDS["P4"] and t1["P1"]["hp"] is None
    t2, c2 = r10.select_model(dev, ed)
    assert t1 == t2 and c1 == c2


def fake_ev(chosen="P2", gain=0.1, err=0.3):
    base = {"mae_log": 1.0, "r2": 0.0, "median_ratio_err": 0.6, "spearman": 0.0}
    return {t: {"P0": dict(base), chosen: {**base, "mae_log": 1.0 - gain, "median_ratio_err": err}} for t in r10.TARGETS}


def test_m1_boundary_needs_both_targets_and_a_learned_model():
    assert r10.claims(fake_ev(gain=0.10), "P2")["m1"]["holds"] is True
    assert r10.claims(fake_ev(gain=0.0999), "P2")["m1"]["holds"] is False
    ev = fake_ev(gain=0.2)
    ev["y_tot"]["P2"]["mae_log"] = 0.9001
    assert r10.claims(ev, "P2")["m1"]["holds"] is False
    ev0 = {t: {"P0": {"mae_log": 1.0, "median_ratio_err": 0.1}} for t in r10.TARGETS}
    assert r10.claims(ev0, "P0")["m1"]["holds"] is False                      # the median chosen: nothing learned


def test_m2_boundary_and_verdict():
    assert r10.claims(fake_ev(err=0.30), "P2")["m2"]["holds"] is True
    assert r10.claims(fake_ev(err=0.3001), "P2")["m2"]["holds"] is False
    assert r10.claims(fake_ev(gain=0.2, err=0.2), "P2")["verdict"] == "SUPPORTED"
    assert r10.claims(fake_ev(gain=0.2, err=0.5), "P2")["verdict"] == "NOT SUPPORTED"
    assert r10.claims(fake_ev(gain=0.05, err=0.2), "P2")["verdict"] == "NOT SUPPORTED"


def test_noise_floor_recovers_a_known_within_group_sd():
    rng = np.random.default_rng(3)
    rows = []
    for g in range(200):
        for k in range(3):
            rows.append({"prompt": f"task {g}", "model": "m1" if g % 2 else "m2", "y_out": 5 + rng.normal(0, 0.8) + g * 0.01, "y_tot": 9 + rng.normal(0, 0.5)})
    rows.append({"prompt": "alone", "model": "m1", "y_out": 1.0, "y_tot": 2.0})
    nz = r10.noise_floor(pd.DataFrame(rows))
    assert nz["groups"] == 200 and nz["sessions"] == 600
    assert nz["y_out"]["within_sd"] == pytest.approx(0.8, abs=0.05) and nz["y_tot"]["within_sd"] == pytest.approx(0.5, abs=0.04)
    assert nz["by_model"] == {"m1": 300, "m2": 300}
    assert r10.noise_floor(pd.DataFrame({"prompt": ["a", "b"], "model": ["m", "m"], "y_out": [1.0, 2.0], "y_tot": [1.0, 2.0]}))["within_sd"] is None


def test_same_prompt_different_models_are_not_one_group():
    rows = [{"prompt": "same", "model": m, "y_out": y, "y_tot": y} for m, y in (("a", 1.0), ("b", 9.0))]
    assert r10.noise_floor(pd.DataFrame(rows))["groups"] == 0


# ----- end to end ----------------------------------------------------------------------------------------------------------

def test_score_supports_a_prompt_signal_and_rejects_noise():
    df = make_df(signal=1.5, noise=0.2)
    res = r10.score(df, fake_embed(df.prompt.tolist()))
    assert res["claims"]["verdict"] == "SUPPORTED" and res["claims"]["chosen"] != "P0"
    df = make_df(signal=0.0, noise=1.0, seed=9)
    res = r10.score(df, fake_embed(df.prompt.tolist()))
    assert res["claims"]["verdict"] == "NOT SUPPORTED"


def test_selection_never_sees_held_out_targets_and_held_out_never_sees_development_targets_in_its_statistics():
    df = make_df(seed=11)
    emb = fake_embed(df.prompt.tolist())
    a = r10.score(df, emb)
    _, held_cats = r10.split_categories(df.category)
    df2 = df.copy()
    h = df2.category.isin(held_cats)
    df2.loc[h, "y_out"], df2.loc[h, "y_tot"] = df2.loc[h, "y_out"] + 3, df2.loc[h, "y_tot"] + 3
    b = r10.score(df2, emb)
    assert a["dev_selection"] == b["dev_selection"] and a["claims"]["chosen"] == b["claims"]["chosen"]
    assert a["held_out"]["y_out"]["P0"]["mae_log"] != pytest.approx(b["held_out"]["y_out"]["P0"]["mae_log"])
    df3 = df.copy()
    d = ~h
    df3.loc[d, "y_out"] = df3.loc[d, "y_out"] + 3
    c = r10.score(df3, emb)
    assert c["data"]["sd_of_log_output_held_out"] == pytest.approx(a["data"]["sd_of_log_output_held_out"])


def test_score_is_deterministic():
    df = make_df(seed=12, per_cat=20)
    emb = fake_embed(df.prompt.tolist())
    assert r10.score(df, emb) == r10.score(df, emb)


def test_run_writes_aggregates_only(tmp_path):
    secret = "SECRETPROMPTWORD"
    rng = random.Random(1)
    for ci, c in enumerate(CATS):
        for k in range(14):
            hi = rng.random() < 0.5
            txt = " ".join([rng.choice(HI if hi else LO) for _ in range(3)] + [secret, "in", "the", "code"])
            write_jsonl(tmp_path / "data" / "session" / c / f"{k}.jsonl", [user(txt), asst(f"m{ci}{k}", int(math.exp(6 + (1.5 if hi else -1.5))), cr=500)])
    write_jsonl(tmp_path / "noise" / "t" / "a.jsonl", [user("same"), asst("x", 100)])
    write_jsonl(tmp_path / "noise" / "t" / "b.jsonl", [user("same"), asst("y", 140)])
    out = tmp_path / "o.json"
    res = r10.run(tmp_path / "data", tmp_path / "noise", out, embed=fake_embed)
    text = out.read_text()
    assert secret not in text and "/tmp/" not in text and "/home/" not in text and json.loads(text) == res
    assert res["data"]["sessions"] == 140 and res["noise_floor_real_claude_code"]["groups"] == 1 and res["noise_floor_real_claude_code"]["sessions"] == 2


def test_real_embedder_is_unit_norm_and_384_dimensional():
    try:
        e = r10.embed_texts(["write a function", "fix the failing test", ""])
    except Exception as exc:                                   # model not downloadable here: nothing to test
        pytest.skip(f"embedding model unavailable: {type(exc).__name__}")
    assert e.shape == (3, 384) and np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-5)
    assert float(e[0] @ e[1]) < 0.999 and float(e[0] @ e[0]) == pytest.approx(1.0, abs=1e-5)


def test_ratio_error_is_absolute_on_both_sides():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r10.metrics(y, y - 0.5)["median_ratio_err"] == pytest.approx(1 - math.exp(-0.5))
    mixed = r10.metrics(y, y + np.array([0.5, -0.5, 0.5, -0.5]))["median_ratio_err"]
    assert mixed == pytest.approx(0.5 * ((math.exp(0.5) - 1) + (1 - math.exp(-0.5))))


def test_held_out_ensemble_is_the_mean_of_p2_to_p5():
    dev, held, ed, eh = _frames(per_cat=20)
    table = {n: {"hp": hp} for n, hp in (("P1", None), ("P2", 3), ("P3", None), ("P4", 1), ("P5", None), ("P6", None))}
    p = r10.heldout_preds(dev, held, ed, eh, table)
    for t in r10.TARGETS:
        assert np.allclose(p[t]["P7"], np.mean([p[t][n] for n in ("P2", "P3", "P4", "P5")], axis=0))
        assert set(p[t]) == {"P0", *r10.LEARNED}


def test_the_neural_net_copes_with_a_large_target_offset():
    dev, held, ed, eh = _frames(signal=1.5, noise=0.2)
    dev, held = dev.copy(), held.copy()
    dev["y_out"], held["y_out"] = (dev.y_out - 7) * 40.0 + 200.0, (held.y_out - 7) * 40.0 + 200.0       # large offset and large scale
    p = r10.model_preds("P5", None, dev, held, ed, eh, "y_out")
    m = r10.metrics(held.y_out, p)
    assert m["r2"] > 0.3 and abs(p.mean() - held.y_out.mean()) < 0.3 * held.y_out.std()
