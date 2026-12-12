"""Synthetic tests for round 14 (addendum O): call ratio, fresh call count pricing, E8, same-call-count check."""
from __future__ import annotations

import json
import random

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r14 as m
from tests.test_baseline_estimate_r13 import TASK_IDS, build, make_calls

FEWER = {t: -1 for t in TASK_IDS}          # every grouped task makes one call fewer (a dict: build() draws at random otherwise)


# --- the call ratio -----------------------------------------------------------------------------------------------
def u_rows(rho, c1=100.0, ps=(1, 2, 3, 4, 6, 12), reps=6, jitter=0.0, seed=0):
    rng = random.Random(seed)
    rows = []
    for p in ps:
        c = c1 if p == 1 else c1 * (1 + (p - 1) * rho) / p
        for rep in range(reps):
            rows.append({"p": p, "rep": rep, "sessions": 12 // p, "calls": c * (1 + jitter * rng.uniform(-1, 1))})
    return rows


@pytest.mark.parametrize("rho", [0.5, 0.69, 1.0, 1.3])
@pytest.mark.parametrize("p", [2, 3, 6, 12])
def test_later_ratio_recovers_the_ratio_it_was_built_from(rho, p):
    c1 = 94.0
    cp = c1 * (1 + (p - 1) * rho) / p
    assert m.later_ratio(p, [cp] * 3, [c1] * 4) == pytest.approx(rho)


def test_u_curve_ratio_constant_data_has_a_degenerate_interval():
    res = m.u_curve_ratio(u_rows(0.7), boot=50)
    assert res["pooled"] == pytest.approx(0.7)
    assert all(v == pytest.approx(0.7) for v in res["per_p"].values())
    assert res["pooled_ci95"][0] == pytest.approx(0.7) and res["pooled_ci95"][1] == pytest.approx(0.7)
    assert set(res["per_p"]) == {"2", "3", "4", "6", "12"}
    assert res["calls_per_run"]["1"] == pytest.approx(100.0)
    assert res["calls_per_run"]["12"] == pytest.approx(100.0 * (1 + 11 * 0.7) / 12)


def test_u_curve_ratio_interval_brackets_the_point_and_is_deterministic():
    rows = u_rows(0.7, jitter=0.15, seed=3)
    a = m.u_curve_ratio(rows, boot=300)
    b = m.u_curve_ratio(rows, boot=300)
    assert a == b
    lo, hi = a["pooled_ci95"]
    assert lo < hi and lo <= a["pooled"] <= hi
    for p, (lo, hi) in a["per_p_ci95"].items():
        assert lo <= a["per_p"][p] <= hi
    assert m.u_curve_ratio(rows, boot=300, seed=99)["pooled_ci95"] != a["pooled_ci95"]


def test_u_curve_ratio_needs_the_one_task_rows():
    with pytest.raises(ValueError):
        m.u_curve_ratio([r for r in u_rows(0.7) if r["p"] != 1], boot=5)


def mp_row(cond, task, calls, session="s", ts="2026-01-01T00:00:00", status="ok"):
    return {"condition": cond, "task": task, "api_calls": calls, "session_id": session, "ts": ts, "status": status}


def test_mpeker_ratio_uses_increments_and_leaves_the_first_task_out():
    rows = [mp_row("baseline", "a", 4), mp_row("baseline", "a", 6), mp_row("baseline", "b", 8), mp_row("baseline", "b", 8),
            mp_row("baseline", "c", 99, status="error")]                        # fresh means: a 5, b 8; the error row is ignored
    # one session, cumulative calls 6, 10, 14: increments 6 (first task a), 4 (task b), 4 (task a)
    rows += [mp_row("long_session", "a", 6, ts="2026-01-01T00:00:01"), mp_row("long_session", "b", 10, ts="2026-01-01T00:00:02"),
             mp_row("long_session", "a", 14, ts="2026-01-01T00:00:03")]
    rows.append(mp_row("long_session_compact", "a", 50, session="other"))      # another condition: ignored
    res = m.mpeker_ratio(rows)
    assert res["sessions"] == 1 and res["tasks_later"] == 2
    assert res["grouped_later_mean"] == pytest.approx(4.0)
    assert res["fresh_later_mean"] == pytest.approx((8 + 5) / 2)
    assert res["ratio"] == pytest.approx(4.0 / 6.5)
    assert res["first_task_grouped_mean"] == pytest.approx(6.0) and res["first_task_fresh_mean"] == pytest.approx(5.0)


def test_mpeker_ratio_orders_a_session_by_time_not_by_row_order():
    rows = [mp_row("baseline", "a", 4), mp_row("baseline", "b", 4)]
    rows += [mp_row("long_session", "b", 9, ts="2026-01-01T00:00:02"), mp_row("long_session", "a", 4, ts="2026-01-01T00:00:01")]
    res = m.mpeker_ratio(rows)
    assert res["first_task_grouped_mean"] == pytest.approx(4.0) and res["grouped_later_mean"] == pytest.approx(5.0)


def test_batch_ratio_is_paired_by_task():
    payload = build(grouped_dk=FEWER)
    rows = payload["rows"]
    res = m.batch_ratio(rows)
    sess = r13.session_rows(rows)
    fk = m.fresh_call_means(rows)
    later = [r for rs in sess.values() for r in rs if r["pos"] >= 2]
    assert res["pooled"]["n"] == len(later) == 20
    assert res["pooled"]["ratio"] == pytest.approx(np.mean([r["k"] for r in later]) / np.mean([fk[r["task"]] for r in later]))
    assert res["pooled"]["ratio"] < 1.0
    assert set(res["by_session"]) == {"s1", "s2", "s3", "s4"} and set(res["by_position"]) == {"2", "3", "4", "5", "6"}
    assert all(v["n"] == 5 for v in res["by_session"].values())
    assert res["first_task_k"] == {s: rs[0]["k"] for s, rs in sess.items()}
    same = m.batch_ratio(build()["rows"])
    assert same["pooled"]["ratio"] == pytest.approx(1.0)


# --- the fresh call count ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_fresh_cr_matches_a_synthetic_fresh_run_up_to_two_tokens_per_call(k):
    h = 700
    calls = make_calls(k, [h] * (k - 1))
    row = r13.task_row(calls)
    f = m.fresh_cr(k, row["ctx1"], row["cw1"], row["ctx2"], h)
    assert abs(f - row["cr"]) <= 2 * k


def test_fresh_cr_small_counts_interpolation_and_monotonicity():
    L1, W1_, L2, g = 72000.0, 24000.0, 87000.0, 700.0
    assert m.fresh_cr(1, L1, W1_, L2, g) == L1 - W1_
    assert m.fresh_cr(2, L1, W1_, L2, g) == 2 * L1 - W1_
    assert m.fresh_cr(3, L1, W1_, L2, g) == 2 * L1 - W1_ + L2
    assert m.fresh_cr(0, L1, W1_, L2, g) == 0.0
    f3, f4 = m.fresh_cr(3, L1, W1_, L2, g), m.fresh_cr(4, L1, W1_, L2, g)
    assert f4 - f3 == pytest.approx(L2 + g)
    assert m.fresh_cr(3.25, L1, W1_, L2, g) == pytest.approx(0.75 * f3 + 0.25 * f4)
    ks = [3, 3.5, 4, 4.5, 5, 6]
    vals = [m.fresh_cr(k, L1, W1_, L2, g) for k in ks]
    assert vals == sorted(vals) and len(set(vals)) == len(vals)
    assert m.fresh_cr(4, L1, W1_, L2, 2 * g) > m.fresh_cr(4, L1, W1_, L2, g)


def test_khat_shrinks_toward_the_session_mean_and_divides_by_rho():
    assert m.khat(4, 3, 0.8, lam=1.0) == pytest.approx(5.0)
    assert m.khat(4, 3, 0.8, lam=0.0) == pytest.approx(3.75)
    assert m.khat(4, 3, 0.8, lam=0.2) == pytest.approx((0.2 * 4 + 0.8 * 3) / 0.8)
    assert m.khat(3, 3, 0.5) == pytest.approx(6.0)
    assert m.khat(3, 3, 0.9) < m.khat(3, 3, 0.7)
    assert m.LAMBDA_K == 0.2
    with pytest.raises(ValueError):
        m.khat(3, 3, 0.0)
    with pytest.raises(ValueError):
        m.khat(3, 3, -0.5)


def grouped_row(payload, session="s1", pos=2):
    return next(r for r in payload["rows"] if r["kind"] == "grouped" and r["session"] == session and r["pos"] == pos)


def test_e8_components_keep_the_e2_uncached_and_output_and_price_cr_by_the_call_count():
    payload = build(grouped_dk=FEWER)
    rs = r13.session_rows(payload["rows"])["s1"]
    launch = r13.launch_of(rs[0])
    r = rs[1]
    e2 = r13.e2_components(r, rs[0]["ctx_last"], launch)
    a = m.e8_components(r, launch, 4.0)
    b = m.e8_components(r, launch, 5.0)
    assert a["unc"] == pytest.approx(e2["unc"]) and a["out"] == e2["out"] == r["out"]
    assert b["cr"] > a["cr"] > 0
    assert b["unc"] == a["unc"]


# --- scoring on a synthetic batch --------------------------------------------------------------------------------
def test_estimator_names_and_the_prior_estimator_ignores_the_grouped_call_count():
    rows = build(grouped_dk=FEWER)["rows"]
    ests = m.estimators(rows)
    assert set(ests) == {"E2", "E7c", "E8@0.69", "E8@0.775", "E8@0.86", "E8@1"}
    sess = r13.session_rows(rows)
    r = sess["s1"][1]
    lower = dict(r) | {"k": r["k"] + 1}
    # the grouped call count enters E7c only through the growth per call g = unc / k (a 0.1% effect), not through the call count
    assert ests["E7c"]("s1", r)["cr"] == pytest.approx(ests["E7c"]("s1", lower)["cr"], rel=1e-3)
    assert abs(ests["E8@0.775"]("s1", r)["cr"] - ests["E8@0.775"]("s1", lower)["cr"]) > 1000
    assert ests["E8@0.775"]("s1", r)["unc"] == pytest.approx(ests["E2"]("s1", r)["unc"])


def test_dev_scores_see_the_call_count_loss_and_e7c_tracks_the_fresh_mean():
    same = m.dev_scores(build()["rows"])
    fewer = m.dev_scores(build(grouped_dk=FEWER)["rows"])
    # no change in calls: the replay is exact (up to the launch terms counted once more, the known bias of about 0.7% in addendum N)
    assert same["task_level"]["E2"]["total"]["median"] < 0.01
    assert same["task_level"]["E2"]["usd"]["median"] < 0.02
    # a grouped task with one call fewer: the replay misses downward, in the signed sense, and E8 with the right ratio does better
    assert fewer["task_level"]["E2"]["cr"]["signed_median"] < -0.05
    assert fewer["task_level"]["E8@1"]["cr"]["signed_median"] < -0.05
    assert fewer["task_level"]["E8@0.775"]["cr"]["median"] < fewer["task_level"]["E8@1"]["cr"]["median"]
    assert abs(fewer["task_level"]["E7c"]["cr"]["signed_median"]) < 0.02               # the fresh mean call count removes the bias
    assert fewer["n_task_cases"] == 20 and fewer["n_sessions"] == 4 and fewer["lambda"] == 0.2
    assert fewer["rho_grid"] == [0.69, 0.775, 0.86, 1.0]
    for name in ("E2", "E7c", "E8@0.69"):
        assert len(fewer["session_level"][name]["total"]["signed"]) == 4
        assert fewer["session_level"][name]["total"]["n"] == 4
        assert fewer["task_level"][name]["total"]["n"] == 20


def test_session_level_sums_position_one_as_observed():
    rows = build()["rows"]
    res = m.dev_scores(rows)
    # no change in calls: E2's session sum is the truth sum up to the same known bias
    assert max(abs(x) for x in res["session_level"]["E2"]["total"]["signed"]) < 0.01
    # E0-like check: the first task enters as observed, so the session error is not larger than the largest task error
    assert res["session_level"]["E2"]["total"]["max"] <= res["task_level"]["E2"]["total"]["max"] + 1e-9


def test_same_call_count_is_exact_on_the_mechanism_and_counts_unmatched_cases():
    payload = build()
    res = m.same_call_count(payload["rows"])
    assert res["cases_scored"] == 20 and res["cases_without_match"] == 0
    assert res["total"]["median"] < 0.01 and res["cr"]["max"] < 0.01
    # grouped tasks one call fewer than any fresh run of their task (3 calls and a minimum of 3: only k = 3 tasks stay equal)
    low = m.same_call_count(build(grouped_dk=FEWER)["rows"])
    assert low["cases_scored"] + low["cases_without_match"] == 20
    assert low["cases_without_match"] > 0
    assert sum(low["by_calls"].values()) == 20


def test_same_call_count_matches_on_the_task_and_the_call_count():
    payload = build()
    rows = [dict(r) for r in payload["rows"]]
    # give every fresh run of one task a different call count from the grouped task: that case must go unmatched
    t = next(r for r in rows if r["kind"] == "grouped" and r["pos"] == 2)["task"]
    for r in rows:
        if r["kind"] == "fresh" and r["task"] == t:
            r["k"] = r["k"] + 10
    res = m.same_call_count(rows)
    assert res["cases_without_match"] == 1 and res["cases_scored"] == 19


def ke_row(n, mode, question, turns, chain=1, rep=1):
    return {"run": f"N{n}-{mode}-{chain}q{question[1:]}-r{rep}", "question": question, "turns": str(turns)}


def test_kenseii_ratio_pools_matched_cells_and_ignores_other_runs():
    rows = [ke_row("05", "clear", "q4", 6), ke_row("05", "clear", "q4", 4, rep=2), ke_row("05", "continue", "q4", 5),
            ke_row("15", "clear", "q7", 4), ke_row("15", "continue", "q7", 2), ke_row("15", "continue", "q7", 2, rep=2),
            ke_row("30", "clear", "q9", 9),                                                # no continue run: dropped
            {"run": "caveman-q1-r1", "question": "q1", "turns": "99"},                  # another test: ignored
            {"run": "N05-clear-1q4-r1x", "question": "q4", "turns": "99"}]               # not a full match: ignored
    res = m.kenseii_ratio(rows)
    assert res["clear_mean"] == pytest.approx((6 + 4 + 4) / 3) and res["continue_mean"] == pytest.approx((5 + 2 + 2) / 3)
    assert res["ratio"] == pytest.approx(9 / 14) and (res["n_clear"], res["n_continue"]) == (3, 3)
    assert res["by_cell"] == {"N05-q4": pytest.approx(1.0), "N15-q7": pytest.approx(0.5)}
    with pytest.raises(ValueError):
        m.kenseii_ratio([{"run": "x", "question": "q1", "turns": "3"}])


def test_run_assembles_every_part_from_files(tmp_path):
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps(build(grouped_dk=FEWER)))
    csv_path = tmp_path / "u.csv"
    lines = ["run_id,tasks_per_session,replicate,sessions,model_calls,input_tokens,output_tokens,cache_write_tokens,cache_read_tokens,total_tokens"]
    i = 0
    for p, c in ((1, 94), (2, 84), (6, 71), (12, 63)):
        for rep in range(1, 4):
            i += 1
            lines.append(f"r{i},{p},{rep},{12 // p},{c},10,20,30,40,100")
    csv_path.write_text("\n".join(lines) + "\n")
    mp = tmp_path / "mp.jsonl"
    mp.write_text("\n".join(json.dumps(x) for x in [mp_row("baseline", "a", 4), mp_row("long_session", "a", 4)]) + "\n")
    ke = tmp_path / "ke.csv"
    ke.write_text("run,question,turns\nN05-clear-1q4-r1,q4,4\nN05-continue-1q4-r1,q4,3\n")
    res = m.run(csv_path, mp, ke, runs)
    assert res["label"] == "baseline-estimate-r14" and "no gate" in res["status"]
    assert set(res["call_ratio"]) == {"arsentev", "mpeker", "kenseii", "batch_a"}
    assert res["call_ratio"]["kenseii"]["ratio"] == pytest.approx(0.75)
    assert res["call_ratio"]["arsentev"]["pooled"] == pytest.approx(
        np.mean([m.later_ratio(p, [c] * 3, [94] * 3) for p, c in ((2, 84), (6, 71), (12, 63))]))
    assert set(res) == {"label", "status", "call_ratio", "scores", "same_call_count"}
    json.dumps(res)                                                   # serialisable


# --- independent re-computation of the pieces the first tests only bracket ----------------------------------------
def test_u_curve_bootstrap_matches_an_independent_recomputation():
    rows = u_rows(0.7, jitter=0.2, seed=5, ps=(1, 2, 6))
    by = {}
    for r in rows:
        by.setdefault(r["p"], []).append(r["calls"])
    rng = random.Random(14)
    pooled = []
    for _ in range(200):
        b1 = [rng.choice(by[1]) for _ in by[1]]
        vals = []
        for p in (2, 6):
            bp = [rng.choice(by[p]) for _ in by[p]]
            vals.append((p * np.mean(bp) / np.mean(b1) - 1.0) / (p - 1.0))
        pooled.append(np.mean(vals))
    res = m.u_curve_ratio(rows, boot=200)
    assert res["pooled_ci95"] == pytest.approx([np.quantile(pooled, 0.025), np.quantile(pooled, 0.975)])
    assert res["n_boot"] == 200 and res["seed"] == 14


def test_mpeker_error_rows_do_not_enter_the_fresh_mean():
    rows = [mp_row("baseline", "a", 4), mp_row("baseline", "a", 99, status="error"),
            mp_row("long_session", "a", 4, ts="2026-01-01T00:00:01"), mp_row("long_session", "a", 8, ts="2026-01-01T00:00:02")]
    assert m.mpeker_ratio(rows)["fresh_later_mean"] == pytest.approx(4.0)


def test_batch_ratio_by_session_pairs_each_task_with_its_own_fresh_mean():
    rows = build(grouped_dk=FEWER)["rows"]
    fk = m.fresh_call_means(rows)
    res = m.batch_ratio(rows)
    for s, rs in r13.session_rows(rows).items():
        later = [r for r in rs if r["pos"] >= 2]
        want = np.mean([r["k"] for r in later]) / np.mean([fk[r["task"]] for r in later])
        assert res["by_session"][s]["ratio"] == pytest.approx(want)
        assert res["by_session"][s]["grouped_mean"] == pytest.approx(np.mean([r["k"] for r in later]))
        assert res["by_session"][s]["fresh_mean"] == pytest.approx(np.mean([fk[r["task"]] for r in later]))
    assert len({round(v["fresh_mean"], 6) for v in res["by_session"].values()}) > 1     # the sessions differ in task mix


def test_e8_components_use_the_growth_per_grouped_call_and_the_fresh_structure():
    rows = build(grouped_dk=FEWER)["rows"]
    rs = r13.session_rows(rows)["s2"]
    launch = r13.launch_of(rs[0])
    r = rs[2]
    comp = r13.row_components(r)
    got = m.e8_components(r, launch, 4.5)
    assert got["cr"] == pytest.approx(m.fresh_cr(4.5, launch["L1"], launch["W1"], launch["L2"], comp["unc"] / r["k"]), rel=1e-12)
    assert got["unc"] == pytest.approx(comp["unc"] + launch["W1"] + launch["W2"]) and got["out"] == comp["out"]


def test_stats_are_absolute_with_a_signed_median():
    s = m._stats([0.1, -0.2, 0.3, -0.4, 0.5])
    assert s["n"] == 5 and s["median"] == pytest.approx(0.3) and s["max"] == pytest.approx(0.5)
    assert s["p90"] == pytest.approx(np.quantile([0.1, 0.2, 0.3, 0.4, 0.5], 0.9))
    assert s["signed_median"] == pytest.approx(0.1)


def test_e8_uses_the_later_task_mean_of_its_own_session_only():
    rows = build(grouped_dk=FEWER)["rows"]
    sess = r13.session_rows(rows)
    ests = m.estimators(rows)
    for s, rs in sess.items():
        later = np.mean([r["k"] for r in rs if r["pos"] >= 2])
        launch = r13.launch_of(rs[0])
        r = rs[3]
        want = r13.assemble(m.e8_components(r, launch, m.khat(r["k"], later, 0.775)))
        assert ests["E8@0.775"](s, r)["cr"] == pytest.approx(want["cr"])
    # the prior estimator uses the mean fresh call count of all fresh runs
    kfresh = np.mean([r["k"] for r in rows if r["kind"] == "fresh"])
    r = sess["s1"][1]
    want = r13.assemble(m.e8_components(r, r13.launch_of(sess["s1"][0]), kfresh))
    assert ests["E7c"]("s1", r)["cr"] == pytest.approx(want["cr"])
