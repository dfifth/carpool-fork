"""Round 17 module on synthetic call tables (no TraceLab data): task definition, split, history, predictor, conformal, claims, simulation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.optimizer_lab import baseline_estimate_r17 as m

COLS = m.CALL_COLUMNS


def calls_frame(spec, provider="claude", cr=100):
    """spec: list of (user, session, [calls per task]). Rows look like TraceLab's: the first call of a task carries a user message."""
    rows, seq = [], 0
    for user, sess, tasks in spec:
        r = 0
        for k, n in enumerate(tasks):
            for j in range(n):
                rows.append({"provider": provider, "user": user, "session_id": sess, "round_index": r, "ingest_seq": seq,
                             "current_user_message_count": 1 if j == 0 else 0, "current_user_message_chars": 100 + 10 * k,
                             "input_tokens_total": 1000 + r, "claude_uncached_input_tokens": 5, "claude_cache_creation_input_tokens": 50,
                             "claude_cache_read_input_tokens": cr, "output_tokens": 10})
                r += 1
                seq += 1
    return pd.DataFrame(rows, columns=COLS)


def user_with_half(h, start=0):
    i = start
    while m.user_half(f"px{i}x") != h:
        i += 1
    return f"px{i}x", i + 1


def test_tasks_start_at_user_messages():
    t = m.build_tasks(calls_frame([("u", "s1", [3, 1, 2])]))
    assert list(t["calls"]) == [3, 1, 2]
    assert list(t["total"]) == [n * (55 + 100 + 10) for n in (3, 1, 2)]
    assert list(t["unc"]) == [n * 55 for n in (3, 1, 2)]                # uncached input is input plus cache writes
    assert list(t["idx"]) == [0, 1, 2]
    assert t["usd"].iloc[1] == pytest.approx(4e-6 * (1.25 * 55 + 0.05 * 100 + 5 * 10))


def test_calls_before_the_first_user_message_are_dropped():
    df = calls_frame([("u", "s1", [3, 1, 2])])
    df.loc[0, "current_user_message_count"] = 0
    t = m.build_tasks(df)
    assert list(t["calls"]) == [1, 2]                                   # calls 0 to 2 form a dropped pre-task episode


def test_other_providers_and_empty_tasks_are_dropped():
    df = pd.concat([calls_frame([("u", "s1", [2, 2])]), calls_frame([("v", "s2", [5])], provider="codex")], ignore_index=True)
    assert set(m.build_tasks(df)["user"]) == {"u"}
    z = calls_frame([("u", "s1", [2, 2])])
    z.loc[z["round_index"] >= 2, ["claude_uncached_input_tokens", "claude_cache_creation_input_tokens", "claude_cache_read_input_tokens", "output_tokens"]] = 0
    assert list(m.build_tasks(z)["calls"]) == [2]


def test_split_is_the_sha256_parity_and_balanced():
    for u in ("a", "user-7", "zz"):
        assert m.user_half(u) == int(hashlib.sha256(u.encode()).hexdigest(), 16) % 2
    share = np.mean([m.user_half(f"x{i}") for i in range(400)])
    assert 0.4 < share < 0.6
    t = m.build_tasks(calls_frame([("user-3", "s", [2])]))
    assert int(t["half"].iloc[0]) == m.user_half("user-3")


def test_history_needs_five_earlier_tasks_and_uses_the_median():
    ncalls = [1, 1, 2, 9, 30, 3, 4, 5]                                  # skewed on purpose: mean 8.6, median 2 over the first five
    spec = [("u", f"s{i}", [n]) for i, n in enumerate(ncalls)]          # one task per session, ingest order = session order
    t = m.add_history(m.build_tasks(calls_frame(spec)))
    assert t["p0"].iloc[:5].isna().all() and t["pc"].iloc[:5].isna().all()
    assert t["pc"].iloc[5] == 2 and t["pc"].iloc[7] == np.median(ncalls[:7]) == 3
    assert t["p0"].iloc[5] == np.median(t["total"].iloc[:5]) == 2 * 165
    s = m.add_history(m.build_tasks(calls_frame([("u", "s", [2, 4, 1])])))
    assert list(s["pos"]) == [1, 2, 3] and list(s["prev_calls"]) == [0, 2, 4] and list(s["first_of_session"]) == [1, 0, 0]


def test_ridge_recovers_a_linear_relation_and_ignores_noise_features():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 4))
    y = 3 + 2 * X[:, 0] - X[:, 1] + 0.01 * rng.normal(size=600)
    mod = m.fit_ridge(X, y)
    assert np.abs(m.predict_ridge(mod, X) - y).max() < 0.2
    assert abs(mod["w"][2]) < 0.05 and abs(mod["w"][3]) < 0.05


def test_conformal_quantile_covers_about_ninety_percent():
    rng = np.random.default_rng(2)
    res = np.abs(rng.normal(size=5000))
    q = m.conformal_q(res)
    fresh = np.abs(rng.normal(size=20000))
    assert 0.88 < (fresh <= q).mean() < 0.92


def test_conformal_quantile_rounds_up():
    assert m.conformal_q(np.arange(1.0, 11.0)) == 10.0                  # ceil, never the lower neighbour
    assert m.conformal_q(np.arange(1.0, 11.0), 0.5) == 6.0


def test_session_order_follows_the_first_ingest_of_the_session():
    df = calls_frame([("u", "A", [2]), ("u", "B", [2])])
    df["claude_cache_read_input_tokens"] = [1000, 1000, 10, 10]
    df["ingest_seq"] = [0, 5, 1, 2]                                    # A starts first but ends last: it comes first
    t = m.build_tasks(df)
    assert list(t["session_id"]) == ["A", "B"] and t["total"].iloc[0] > t["total"].iloc[1]


def tasks_frame(rng, users, sessions, per_session, noise, informative, calls_const=None):
    """A task table with the columns the claims read. total depends on first_in (informative) or only on noise."""
    rows = []
    for u in users:
        for si in range(sessions):
            for k in range(per_session):
                fi = float(np.exp(rng.uniform(7, 12)))
                base = 2.0 * math.log(fi) if informative else 14.0
                total = float(np.exp(base + noise * rng.normal()))
                rows.append({"user": u, "session_id": f"{u}-s{si}", "task": k + 1, "calls": calls_const if calls_const is not None else max(1, int(rng.geometric(0.3))), "unc": total * 0.02,
                             "cr": total * 0.97, "out": total * 0.01, "first_in": fi, "first_chars": float(rng.integers(10, 2000)),
                             "sess_order": si, "total": total, "usd": total * 1e-6, "half": m.user_half(u)})
    t = pd.DataFrame(rows).sort_values(["user", "sess_order", "session_id", "task"], kind="mergesort").reset_index(drop=True)
    t["idx"] = t.groupby("user").cumcount()
    return m.add_history(t)


def test_claim_r1_detects_spread_and_constant():
    rng = np.random.default_rng(3)
    wide = tasks_frame(rng, ["a", "b", "c"], 20, 3, 1.0, False)
    wide["calls"] = np.clip(np.round(np.exp(rng.normal(1.0, 1.3, len(wide)))), 1, None)
    r = m.claim_r1(wide)
    assert r["verdict"] == "SUPPORTED" and r["median_within_user_cv_calls"] >= 0.5 and r["p90_calls_per_task"] >= 8
    short = wide.copy()
    short["calls"] = rng.choice([1, 1, 2, 2, 3, 5], len(short))        # spread and a small median, but no long tasks
    r_short = m.claim_r1(short)
    assert r_short["median_within_user_cv_calls"] >= 0.5 and r_short["p90_calls_per_task"] < 8 and r_short["verdict"] == "NOT SUPPORTED"
    flat = wide.copy()
    flat["calls"] = 4
    assert m.claim_r1(flat)["verdict"] == "NOT SUPPORTED"


def run_r2(informative, noise, per_session=6, seed=4, sealed_noise=None):
    rng = np.random.default_rng(seed)
    dev_users = [user_with_half(0, 0)[0], user_with_half(0, 50)[0], user_with_half(0, 100)[0]]
    sealed_users = [user_with_half(1, 0)[0], user_with_half(1, 50)[0], user_with_half(1, 100)[0]]
    dev = tasks_frame(rng, dev_users, 40, per_session, noise, informative)
    sealed = tasks_frame(rng, sealed_users, 40, per_session, noise if sealed_noise is None else sealed_noise, informative)
    sig = m.fit_signals(dev)
    return m.claim_r2(sealed, sig), sig


def test_claim_r2_supported_when_the_signal_is_informative_and_the_noise_small():
    r, sig = run_r2(True, 0.05)
    assert r["R2a_history_level_fails"] is True            # a user's earlier median misses a task whose cost follows its own size
    assert r["median_abs_log_error_ratio_psig_over_p0"] < 0.3 and r["R2b"]
    assert 0.85 <= r["interval_coverage"] <= 0.95 and r["R2c"]
    assert r["multiplicative_half_width"] < 1.25 and r["R2d"] and r["R2e"]
    assert r["verdict"] == "SUPPORTED"


def test_claim_r2_not_supported_on_pure_heavy_noise():
    r, _ = run_r2(False, 1.4)
    assert r["R2a_history_level_fails"] is True
    assert not r["R2b"] and not r["R2d"] and not r["R2e"]
    assert r["multiplicative_half_width"] > 5
    assert r["verdict"] == "NOT SUPPORTED"


def test_interval_calibration_gate_is_two_sided():
    wide_world, _ = run_r2(True, 0.05, sealed_noise=0.10)               # the sealed spread is twice the development spread: under-coverage
    assert 0.5 < wide_world["interval_coverage"] < 0.85 and not wide_world["R2c"] and wide_world["verdict"] == "NOT SUPPORTED"
    calm_world, _ = run_r2(True, 0.10, sealed_noise=0.02)               # the interval is far too wide: coverage above the upper bound
    assert calm_world["interval_coverage"] > 0.95 and not calm_world["R2c"]


def test_only_fully_scored_sessions_enter_the_session_check():
    r, _ = run_r2(True, 0.05, per_session=10)                           # the first session of each user has five unscored tasks
    assert r["sessions_scored"] == 3 * 39


def test_r1_ignores_users_with_too_few_tasks():
    rows = [("big%d" % i, 2) for i in range(3) for _ in range(60)] + [("long", 20)] * 30
    rows += [("tiny%d" % i, c) for i in range(4) for c in (1, 1, 1, 1, 100)]
    r = m.claim_r1(pd.DataFrame(rows, columns=["user", "calls"]))
    assert r["users_used"] == 4 and r["median_within_user_cv_calls"] == 0 and r["p90_calls_per_task"] >= 8 and r["verdict"] == "NOT SUPPORTED"


def mixed_users_r2():
    """User A (many tasks): the first-call size predicts cost. Users B and C: it does not. Three tiny users that follow A."""
    rng = np.random.default_rng(21)
    dev_users = [user_with_half(0, 0)[0], user_with_half(0, 50)[0]]
    dev = tasks_frame(rng, dev_users, 40, 6, 0.05, True)
    sealed_ids = [user_with_half(1, k)[0] for k in (0, 50, 100, 150, 200, 250)]
    parts = [tasks_frame(rng, sealed_ids[:1], 120, 6, 0.05, True), tasks_frame(rng, sealed_ids[1:3], 20, 6, 0.5, False),
             tasks_frame(rng, sealed_ids[3:], 2, 6, 0.05, True)]
    sealed = pd.concat(parts, ignore_index=True)
    return dev, sealed


def test_r2b_needs_the_per_user_share_and_ignores_small_users():
    dev, sealed = mixed_users_r2()
    r = m.claim_r2(sealed, m.fit_signals(dev))
    assert r["median_abs_log_error_ratio_psig_over_p0"] <= 0.8              # pooled, the one big user decides
    assert r["users_compared"] == 3 and r["share_users_psig_better"] == pytest.approx(1 / 3)   # the three tiny users are not compared
    assert not r["R2b"] and r["verdict"] == "NOT SUPPORTED"


def test_r2a_needs_both_history_levels_to_fail():
    rng = np.random.default_rng(22)
    dev = tasks_frame(rng, [user_with_half(0, 0)[0], user_with_half(0, 50)[0]], 40, 6, 0.05, True, calls_const=3)
    sealed = tasks_frame(rng, [user_with_half(1, 0)[0], user_with_half(1, 50)[0]], 40, 6, 0.05, True, calls_const=3)
    r = m.claim_r2(sealed, m.fit_signals(dev))
    assert r["pc_calls_error"]["median"] == 0 and r["p0_total_error"]["median"] > 0.25 and r["R2a_history_level_fails"] is False


def test_sessions_needed_uses_the_assignment_share_and_both_display_widths():
    rng = np.random.default_rng(23)
    sess = pd.DataFrame({"user": ["a"] * 80, "session_id": [f"s{i}" for i in range(80)], "total": np.exp(rng.normal(0, 0.7, 80)), "usd": np.exp(rng.normal(0, 0.9, 80))})
    out = m.sessions_needed(sess)
    for q, col in (("total", "total"), ("usd", "usd")):
        cv = float(sess[col].std(ddof=1) / sess[col].mean())
        for half in (0.10, 0.20):
            assert out[q][f"half_{half:.2f}"]["median"] == pytest.approx(m.r5.tasks_needed(1.0, cv, cv, 0.5, half))
        assert out[q]["cv"]["users"] == 1 and out[q]["cv"]["median"] == pytest.approx(cv)


def test_the_first_five_tasks_of_a_user_are_not_scored():
    r, _ = run_r2(True, 0.05)
    assert r["scored_tasks"] == 3 * (40 * 6 - m.MIN_HISTORY)


def test_simulation_is_calibrated_on_lognormal_costs():
    rng = np.random.default_rng(5)
    base = np.exp(rng.normal(0, 0.8, size=(400, 1))) * np.array([[1.0, 2.0]])
    st = m.simulate_cell(base, 96, 0.25, np.random.default_rng(6), draws=500)
    for q in m.Q:
        c = st[q]["cov"] / st[q]["ok"]
        assert 0.85 <= c <= 0.97, (q, c)
    null = m.simulate_cell(base, 96, 0.0, np.random.default_rng(7), draws=800)
    fr = null["total"]["false"] / null["total"]["ok"]
    assert fr <= 0.09
    cv = m.cell_cv(base)
    an = m.r5.analytic_half(0.75, cv[0], cv[0], 96, 0.5)
    assert abs(an / st["total"]["median_half"] - 1) < 0.25


def test_simulation_shows_a_range_only_when_it_is_narrow_enough():
    rng = np.random.default_rng(8)
    narrow = np.exp(rng.normal(0, 0.1, size=(300, 2)))
    wide = np.exp(rng.normal(0, 2.0, size=(300, 2)))
    a = m.simulate_cell(narrow, 96, 0.25, np.random.default_rng(9), draws=300)["total"]
    b = m.simulate_cell(wide, 96, 0.25, np.random.default_rng(9), draws=300)["total"]
    assert a["shown"]["D10"] / a["ok"] > 0.9 and b["shown"]["D10"] / b["ok"] < 0.2
    assert b["median_half"] > a["median_half"]


def test_display_thresholds_are_applied_to_the_half_width():
    rng = np.random.default_rng(12)
    mid = np.exp(rng.normal(0, 0.33, size=(400, 2)))                   # half-width about 0.08 at n = 96: shown at 0.10 and at 0.20
    far = np.exp(rng.normal(0, 0.55, size=(400, 2)))                   # about 0.15: shown only at 0.20
    a = m.simulate_cell(mid, 96, 0.25, np.random.default_rng(13), draws=300)["total"]
    b = m.simulate_cell(far, 96, 0.25, np.random.default_rng(13), draws=300)["total"]
    assert 0.065 < a["median_half"] < 0.10 and a["shown"]["D10"] / a["ok"] > 0.85 and a["shown"]["D20"] / a["ok"] > 0.99
    assert 0.11 < b["median_half"] < 0.19 and b["shown"]["D10"] / b["ok"] < 0.15 and b["shown"]["D20"] / b["ok"] > 0.85


def test_run_cells_stores_the_analytic_width_at_the_injected_effect():
    rng = np.random.default_rng(14)
    sessions = pd.DataFrame({"user": ["a"] * 60 + ["b"] * 10, "session_id": [f"s{i}" for i in range(70)],
                             "total": np.exp(rng.normal(0, 0.5, 70)), "usd": np.exp(rng.normal(0, 0.5, 70))})
    cells = m.run_cells(sessions, draws=20, grid=(24,), effects=(0.0, 0.25))
    assert {c["cell"] for c in cells} == {"user-1", "pooled"}           # user b has fewer than 40 sessions: only in the pooled cell
    c = next(c for c in cells if c["cell"] == "user-1" and c["s"] == 0.25)
    assert c["analytic"]["total"] == pytest.approx(m.r5.analytic_half(0.75, c["cv"]["total"], c["cv"]["total"], 24, 0.5))
    assert next(c for c in cells if c["cell"] == "pooled")["n_sessions"] == 70


def fake_cells(cover_by_n, false_by_n=None, shown10=None, users=("user-1", "user-2")):
    cells = []
    for n, cov in cover_by_n.items():
        for u in users + ("pooled",):
            for s in (0.0, 0.10, 0.25):
                ok = 1000
                cv = cov if s > 0 else None
                fr = (false_by_n or {}).get(n, 0.03)
                shown = int((shown10 or {}).get(n, 0.0) * ok)
                st = {"ok": ok, "cov": int(ok * (cov if s > 0 else 0.9)), "false": int(ok * fr), "shown": {"D10": shown, "D20": shown}, "median_half": 0.2}
                cells.append({"cell": u, "n": n, "s": s, "stats": {"total": st, "usd": st}, "analytic": {"total": 0.2, "usd": 0.2}})
    return cells


def set_cell(cells, cell, n, s_, **kw):
    for c in cells:
        if c["cell"] == cell and c["n"] == n and c["s"] == s_:
            for q in m.Q:
                c["stats"][q].update(kw)


def test_one_bad_cell_fails_coverage_and_one_bad_user_fails_silence():
    cells = fake_cells({24: 0.95})
    set_cell(cells, "user-2", 24, 0.25, cov=700)                        # 0.70 in one user cell, pooled coverage still above 0.85
    e = m.evaluate_r3(cells, "total")
    assert e["by_n"][24]["coverage"] >= 0.85 and e["by_n"][24]["worst_cell_coverage"] == pytest.approx(0.7) and not e["by_n"][24]["R3a"]
    cells = fake_cells({24: 0.95})
    set_cell(cells, "user-2", 24, 0.0, false=230)                       # one user at 0.23, overall (0.03 + 0.23 + 0.03) / 3 stays under 0.10
    e = m.evaluate_r3(cells, "total")
    assert e["by_n"][24]["false_saving"] <= 0.10 and e["by_n"][24]["max_user_false"] == pytest.approx(0.23) and not e["by_n"][24]["R3b"]


def test_analytic_width_gate_needs_80_percent_of_cells_within_25_percent():
    cells = fake_cells({24: 0.95})
    for c in cells:
        for q in m.Q:
            c["analytic"][q] = 0.2
    assert m.evaluate_r3(cells, "total")["by_n"][24]["R3c"]
    for cell, s_ in (("user-1", 0.1), ("user-2", 0.25)):                # 2 of 6 cells off by 50%: 67% within tolerance
        for c in cells:
            if c["cell"] == cell and c["s"] == s_:
                c["analytic"]["total"] = 0.3
    e = m.evaluate_r3(cells, "total")
    assert e["by_n"][24]["analytic_within_25pct_share"] == pytest.approx(4 / 6) and not e["by_n"][24]["R3c"]
    for c in cells:                                                      # every cell off by 50%: no share at all
        c["analytic"]["total"] = 0.3
    assert m.evaluate_r3(cells, "total")["by_n"][24]["analytic_within_25pct_share"] == 0


def test_n_valid_is_the_smallest_n_from_which_all_gates_hold():
    cells = fake_cells({12: 0.7, 24: 0.9, 48: 0.9, 96: 0.92})
    e = m.evaluate_r3(cells, "total")
    assert e["n_valid"] == 24 and e["verdict"] == "SUPPORTED"
    assert not e["by_n"][12]["R3a"] and e["by_n"][24]["R3a"] and e["by_n"][24]["R3b"] and e["by_n"][24]["R3c"]
    broken = fake_cells({12: 0.9, 24: 0.9, 48: 0.7, 96: 0.9})
    assert m.evaluate_r3(broken, "total")["n_valid"] == 96          # a later failure moves n_valid past it
    none = fake_cells({12: 0.7, 24: 0.7})
    e2 = m.evaluate_r3(none, "total")
    assert e2["n_valid"] is None and e2["verdict"] == "NOT SUPPORTED"


def test_silence_gate_fails_when_false_savings_are_common():
    cells = fake_cells({12: 0.9, 24: 0.9}, false_by_n={12: 0.2, 24: 0.05})
    e = m.evaluate_r3(cells, "total")
    assert not e["by_n"][12]["R3b"] and e["by_n"][24]["R3b"] and e["n_valid"] == 24


def test_n_use_is_the_first_n_where_half_the_users_show_a_range():
    cells = fake_cells({12: 0.9, 24: 0.9, 48: 0.9}, shown10={12: 0.1, 24: 0.4, 48: 0.8})
    e = m.evaluate_r3(cells, "total")
    assert e["n_use10"] == 48 and e["n_use20"] == 48
    assert m.evaluate_r3(fake_cells({12: 0.9}, shown10={12: 0.0}), "total")["n_use10"] is None


def synthetic_calls(seed=11):
    rng = np.random.default_rng(seed)
    spec = []
    ids = []
    for h, start in ((0, 0), (0, 40), (1, 0), (1, 40)):
        u, _ = user_with_half(h, start)
        ids.append(u)
        for si in range(60):
            spec.append((u, f"{u}-sess{si}", [int(rng.geometric(0.35)) for _ in range(int(rng.integers(1, 7)))]))
    df = calls_frame(spec)
    df["claude_cache_read_input_tokens"] = rng.integers(1000, 200000, len(df))
    return df, ids


def test_end_to_end_small_run_has_every_key_and_no_identifier():
    df, ids = synthetic_calls()
    res = m._clean(m.score(df, draws=40, grid=(12, 24)))
    assert set(res) >= {"split", "R1", "R2", "R3", "sessions_needed", "cells", "registered"}
    assert res["split"]["dev_users"] == 2 and res["split"]["sealed_users"] == 2
    text = json.dumps(res)
    for u in ids:
        assert u not in text
    assert "-sess" not in text and "NaN" not in text
    assert {c["cell"] for c in res["cells"]} <= {"user-1", "user-2", "pooled"}
    assert res["registered"]["seed"] == 20264281
    for q in m.Q:
        assert res["R3"][q]["verdict"] in ("SUPPORTED", "NOT SUPPORTED")


def test_the_run_is_reproducible_from_the_seed():
    df, _ = synthetic_calls()
    a = json.dumps(m._clean(m.score(df, draws=30, grid=(12,))), sort_keys=True)
    b = json.dumps(m._clean(m.score(df, draws=30, grid=(12,))), sort_keys=True)
    assert a == b


def test_registered_constants_match_the_plan():
    assert m.SEED == 20264281 and m.MIN_HISTORY == 5 and m.RIDGE == 1.0 and m.CONF == 0.90
    assert m.GRID_N == (12, 24, 48, 96, 192, 384) and m.EFFECTS == (0.0, 0.10, 0.25) and m.P_ASSIGN == 0.5 and m.DRAWS == 1000
    assert (m.R2A_LIMIT, m.R2B_RATIO, m.R2B_SHARE, m.R2C_LO, m.R2C_HI, m.R2D_HALF, m.R2E_LIMIT) == (0.25, 0.80, 0.60, 0.85, 0.95, 1.25, 0.25)
    assert (m.R1_CV, m.R1_MED_LO, m.R1_MED_HI, m.R1_P90) == (0.5, 1, 5, 8)
    assert (m.R3A_COVER, m.R3A_CELL, m.R3B_FALSE, m.R3B_USER, m.R3C_TOL, m.R3C_SHARE) == (0.85, 0.75, 0.10, 0.20, 0.25, 0.80)
    assert m.MIN_USER_SESSIONS == 40 and m.MIN_USER_TASKS == 30
    plan = (Path(__file__).resolve().parents[1] / "bench/optimizer_lab/PLAN-baseline-estimate.md").read_text()
    assert "seed 20264281" in plan and "1.25" in plan and "0.80 times" in plan
