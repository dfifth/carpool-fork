"""Tests for the round-23 module (`baseline_estimate_r23`, addendum X): the indicator estimator K6, the registered constants and partitions, the
gates, the verdict and the D checks on constructed records, an end-to-end scoring run on synthetic rows, the command line, and the development
facts recomputed from the stored rows."""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from bench.optimizer_lab import baseline_estimate_r13 as r13
from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import baseline_estimate_r23 as m

RES = Path("bench/optimizer_lab/results")


# --- constants and the estimator ----------------------------------------------------------------------------------
def test_constants_are_the_registered_ones():
    assert (m.C6, m.S_SESSION, m.Z90, m.SEED) == (1.30, 0.10, 1.645, 23023)
    assert m.P1_LIMITS == (0.10, 0.20) and m.P1G_LIMITS == (0.15, 0.30) and m.P2_BASE == (0.15, 0.35)
    assert (m.SAVE_PRINT, m.SAVE_HIGH, m.FALSE_MAX, m.DETECT_MIN, m.MIN_CASES) == (0.15, 0.25, 0.10, 0.60, 10)
    assert (m.COVER_MIN, m.HALF_WIDTH_MAX, m.D1_RANGE, m.D2_MIN, m.D3_RANGE) == (0.85, 0.25, (1.0, 1.6), 0.4, (-0.6, 0.6))
    assert m.P6_LIMITS == {"total": (0.15, 0.25), "usd": (0.12, 0.25)} and m.SPEND_CAP == 20.0
    assert m.GATED == ("K0", "K2", "K4", "E10") and m.BATCHES == ("G1", "G2", "H") and m.G_BATCHES == ("G1", "G2")
    assert m.BASE == {"G1": "A", "G2": "A", "H": "D"} and m.FIXTURE_OF == {"G1": "confirm3", "G2": "confirm3", "H": "spread20"}


def test_k6_adds_the_constant_once_per_carried_turn_whatever_the_count():
    out = m.k6(np.array([3, 4, 5, 6]), np.array([1, 0, 2, 0]))
    assert np.array_equal(out, np.array([4.3, 4.0, 6.3, 6.0]))
    assert np.array_equal(m.k6(np.array([3.0]), np.array([1.0]), 0.5), np.array([3.5]))
    assert m.k6(np.array([3.0]), np.array([0.0]))[0] == 3.0


# --- partitions ---------------------------------------------------------------------------------------------------
def test_g_partitions_are_the_registered_seeds_and_follow_the_rule():
    tasks = r22.confirm3_tasks()
    earlier = r22.earlier_confirm3(tasks) + [list(p.values()) for p in r22.partitions_e().values()]
    s1 = r22.find_seed_e(tasks, earlier, m.SEED_G["G1"])
    p1 = r13.partition(sorted(tasks), s1)
    s2 = r22.find_seed_e(tasks, earlier + [p1], m.SEED_G["G2"])
    assert (s1, s2) == (20270055, 20271014) and m.SEED_G == {"G1": 20270001, "G2": 20271001}
    p = m.partitions_g()
    assert list(p["G1"].values()) == p1 and list(p["G1"]) == list(m.LABELS["G1"]) and list(p["G2"]) == list(m.LABELS["G2"])
    for b, prior in (("G1", earlier), ("G2", earlier + [p1])):
        parts = list(p[b].values())
        assert sorted(t for s in parts for t in s) == sorted(tasks)
        assert all(len(set(x) & set(y)) <= 3 for batch in prior for y in batch for x in parts)
        assert r22.partition_ok(parts, prior)
    assert p["G1"] != p["G2"] and list(p["G1"].values()) != list(r22.partitions_e()["E2"].values())


def test_h_partition_has_three_sharing_sessions_and_one_control_that_shares_nothing():
    ids = sorted(json.loads((m.SPREAD20 / "tasks.json").read_text()))
    p = m.partition_h()
    assert list(p) == ["h1", "h2", "h3", "h4"] and sorted(t for s in p.values() for t in s) == ids
    assert [r22.shared_positions(p[s]) for s in p] == [4, 4, 4, 0]
    for s in ("h1", "h2", "h3"):
        mods = [t.rsplit("_", 1)[0] for t in p[s]]
        assert len(set(mods)) == 2 and sorted(mods.count(x) for x in set(mods)) == [3, 3] and sorted(p[s]) == sorted(m.H_SESSIONS[s])
    assert sorted(t.rsplit("_", 1)[0] for t in p["h4"]) == sorted(m.MODULES) and all(t.endswith("_d") for t in p["h4"])
    assert m.SEED_H == 20272001 and m.partition_h(m.SEED_H) == p and m.partition_h(1) != p
    assert m.expected_partitions()["H"] == p and set(m.expected_partitions()) == {"G1", "G2", "H"}
    # the three sharing sessions pair the registered modules
    pairs = [frozenset(t.rsplit("_", 1)[0] for t in p[s]) for s in ("h1", "h2", "h3")]
    assert pairs == [frozenset({"ipaddress", "statistics"}), frozenset({"calendar", "difflib"}), frozenset({"fractions", "ntpath"})]


# --- M0 (round 22's check, with this round's expected partitions) --------------------------------------------------
def synth_batch(batch: str, k_fn=None, carried_fn=None):
    exp = m.expected_partitions()[batch]
    fresh, gr = [], []
    tasks = sorted(t for o in exp.values() for t in o)
    base = {"inp": 100, "cw": 24000, "cr": 60000, "out": 900, "ctx1": 72300, "cw1": 24300, "ctx2": 87000, "cw2": 500, "ctx_last": 90000,
            "misses": 0, "gap_max": 5, "models": [m.MODEL], "accepted": True, "continues": 0}
    for t in tasks:
        for rep in ("r1", "r2"):
            fresh.append({"kind": "fresh", "task": t, "label": rep, "session": None, "pos": None, "k": 5} | base)
    for label, order in exp.items():
        for pos, t in enumerate(order, 1):
            k = k_fn(label, pos) if k_fn else 4
            c = carried_fn(label, pos) if carried_fn else (0 if pos == 1 else 1)
            gr.append({"kind": "grouped", "batch": batch, "task": t, "label": f"session-{label}", "session": label, "pos": pos, "k": k,
                       "carried": c, "edit_files": 1, "edit_noread": c, "read_files": 0} | dict(base))
    return fresh, gr


def test_m0_accepts_each_registered_batch_and_rejects_a_foreign_session_set():
    for b in m.BATCHES:
        fresh, gr = synth_batch(b)
        assert r22.m0_batch(fresh + gr, m.expected_partitions()[b])["all_ok"]
    fresh, gr = synth_batch("H")
    assert not r22.m0_batch(fresh + gr, m.expected_partitions()["G1"])["complete"]


# --- task-level quantities and gates ---------------------------------------------------------------------------
def test_task_level_hand_example():
    r = [{"k": np.array([3.0, 4.0, 3.0, 5.0]), "e": np.array([1.0, 0.0, 2.0, 1.0]), "truth_t": np.array([4.3, 4.0, 3.9, 6.5])}]
    t = m.task_level(r)
    assert t["n"] == 4 and t["n_carried"] == 3 and t["n_other"] == 1
    # printed savings: 1.3/4.3 = 30.2%, 0, 1.3/4.3 = 30.2%, 1.3/6.3 = 20.6%; true savings: 30.2%, 0, 23.1%, 23.1%
    assert t["n_low"] == 1 and t["false_share"] == 0.0 and t["n_high"] == 1 and t["detect_share"] == 1.0
    assert abs(t["d1_mean"] - np.mean([1.3, 0.9, 1.5])) < 1e-9 and abs(t["d3_mean"] - 0.0) < 1e-12
    assert np.allclose(t["errors"], np.array([4.3, 4.0, 4.3, 6.3]) / np.array([4.3, 4.0, 3.9, 6.5]) - 1)
    ind, av = np.array([1.0, 0.0, 1.0, 1.0]), np.array([1.3, 0.0, 0.9, 1.5])
    assert abs(t["d2_corr"] - np.corrcoef(ind, av)[0, 1]) < 1e-12


def test_task_level_without_a_carried_turn_has_no_d1_and_no_correlation():
    t = m.task_level([{"k": np.array([3.0, 4.0]), "e": np.array([0.0, 0.0]), "truth_t": np.array([3.0, 4.5])}])
    assert t["d1_mean"] is None and t["d2_corr"] is None and t["false_share"] == 0.0 and t["d3_mean"] == pytest.approx(0.25)


def test_printed_saving_boundary_is_fifteen_percent():
    # k = 7: 1.3 / 8.3 = 15.66% prints; k = 8: 1.3 / 9.3 = 13.98% does not
    r = [{"k": np.array([7.0, 8.0]), "e": np.array([1.0, 1.0]), "truth_t": np.array([7.0, 8.0])}]
    t = m.task_level(r)
    assert t["n_low"] == 2 and t["false_share"] == 0.5


def consistent_rec(session, shift=0.0, priced=(0.05, 0.03)):
    """Three carried turns (k 3, e 1, f 4.3: avoided 1.3, true saving 30%) and two other turns (k 4, e 0, f 4): D1 1.3, D3 0, D2 1."""
    k = [3, 3, 3, 4, 4]
    e = [1, 1, 1, 0, 0]
    f = np.array([4.3, 4.3, 4.3, 4.0, 4.0]) * (1.0 + shift)
    f_hat = np.array(k) + 1.3 * (np.array(e) > 0)
    return {"session": session, "k": np.array(k, float), "e": np.array(e, float), "truth_t": f, "f_hat": f_hat.astype(float),
            "error": float(f_hat.sum() / f.sum() - 1), "k0_error": float(np.sum(k) / f.sum() - 1), "priced": {"total": priced[0], "usd": priced[1]}}


def comp_cases(recs, factor):
    return [{"truth_t": r["truth_t"], "est": {e: r["truth_t"] * factor for e in ("K0", "K2", "K4", "E0h", "E10")}} for r in recs]


M0_OK = {b: {"all_ok": True} for b in m.BATCHES}
AA = (0.12, 0.30)


def scenario(shifts=None, factor=1.15, priced=(0.05, 0.03), m0=None, e0h=None, make=consistent_rec):
    shifts = shifts or {}
    recs = {b: [make(f"{b}{i}", shifts.get(b, 0.0), priced) if make is consistent_rec else make(f"{b}{i}") for i in range(4)] for b in m.BATCHES}
    comps = {b: comp_cases(recs[b], factor) for b in m.BATCHES}
    if e0h is not None:
        for b in m.BATCHES:
            for c in comps[b]:
                c["est"]["E0h"] = c["truth_t"] * e0h
    return m.judge(recs, comps, AA, m0 or M0_OK)


def test_supported_when_every_gate_holds():
    j = scenario()
    assert j["verdict"] == "SUPPORTED" and j["valid"]
    assert all(j[g]["passes"] for g in ("P1", "P1g", "P2", "P3", "P4", "P5", "P6", "D1", "D2", "D3"))
    assert j["P4"]["coverage"] == 1.0 and abs(j["P4"]["half_width"] - (np.exp(1.645 * 0.10) - 1)) < 1e-12
    assert j["P3"]["n_low"] == 24 and j["P3"]["n_high"] == 36 and j["P3"]["false_share"] == 0.0 and j["P3"]["detect_share"] == 1.0
    assert abs(j["D1"]["mean"] - 1.3) < 1e-12 and abs(j["D3"]["mean"]) < 1e-12 and abs(j["D2"]["corr"] - 1.0) < 1e-9
    assert j["D1"]["n"] == 36 and j["D3"]["n"] == 24 and j["candidate_reading_G"]["candidate"]


def test_p1_fails_when_the_session_error_is_large_and_the_verdict_follows():
    j = scenario({"H": 0.35})       # H's truth 35% above the estimate: error about -26%
    assert not j["P1"]["passes"] and not j["P1g"]["passes"] and j["verdict"] in ("CANDIDATE", "NOT SUPPORTED")
    j2 = scenario({"G1": 0.35, "G2": 0.35})
    assert j2["verdict"] == "NOT SUPPORTED" and not j2["candidate_reading_G"]["candidate"] and not j2["candidate_reading_G"]["P1_passes"]


def test_candidate_when_g_holds_and_h_fails_the_guard():
    j = scenario({"H": 0.40})
    assert j["verdict"] == "CANDIDATE" and j["candidate_reading_G"]["candidate"] and not j["P1g"]["passes"]
    assert j["P1g"]["H"]["median"] > m.P1G_LIMITS[0] and j["P1g"]["G"]["median"] < 1e-9


def test_not_informative_when_a_batch_is_invalid():
    bad = dict(M0_OK, H={"all_ok": False})
    assert scenario(m0=bad)["verdict"] == "NOT INFORMATIVE" and not scenario(m0=bad)["valid"]


def test_p5_gates_k0_k2_k4_and_e10_and_only_reports_e0h():
    j = scenario(factor=1.15, e0h=1.0)            # E0h is exact: K6 cannot be strictly below it, and it is not gated
    assert j["P5"]["passes"] and set(j["P5"]["beats"]) == {"K0", "K2", "K4", "E10"} and j["verdict"] == "SUPPORTED"
    assert j["P5"]["E0h_reported"]["k6_below"] is False and "E0h" in j["P5"]["comparators"]
    j2 = scenario(factor=1.15, e0h=1.30)
    assert j2["P5"]["E0h_reported"]["k6_below"] is True
    assert not scenario(factor=1.0)["P5"]["passes"] and scenario(factor=1.0)["verdict"] != "SUPPORTED"      # a tie is not strictly below


def test_p5_fails_when_any_one_gated_comparator_is_not_beaten():
    recs = {b: [consistent_rec(f"{b}{i}") for i in range(4)] for b in m.BATCHES}
    for e in m.GATED:
        comps = {b: comp_cases(recs[b], 1.15) for b in m.BATCHES}
        for b in m.BATCHES:
            for c in comps[b]:
                c["est"][e] = c["truth_t"] * 1.0
        j = m.judge(recs, comps, AA, M0_OK)
        assert not j["P5"]["passes"] and j["P5"]["beats"][e] is False and j["verdict"] != "SUPPORTED", e


def test_p6_priced_chain_limits_total_and_dollars():
    assert not scenario(priced=(0.16, 0.03))["P6"]["passes"]
    assert not scenario(priced=(0.05, 0.13))["P6"]["passes"]
    assert scenario(priced=(0.15, 0.12))["P6"]["passes"]


def test_p3_needs_ten_cases_in_each_group():
    recs = {b: [consistent_rec(f"{b}{i}") for i in range(1)] for b in m.BATCHES}
    j = m.judge(recs, {b: comp_cases(recs[b], 1.15) for b in m.BATCHES}, AA, M0_OK)      # 3 sessions: 6 low, 9 high
    assert j["P3"]["n_low"] == 6 and not j["P3"]["false_passes"] and not j["P3"]["passes"] and j["verdict"] != "SUPPORTED"


def noisy(session):
    r = consistent_rec(session)
    r["k"], r["e"] = np.array([4.0] * 5), np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    r["truth_t"] = np.array([4.3, 4.3, 4.0, 4.0, 4.0])      # the two carried turns print 24% but their true saving is 7%
    r["f_hat"] = r["k"] + 1.3 * (r["e"] > 0)
    r["error"] = float(r["f_hat"].sum() / r["truth_t"].sum() - 1)
    return r


def test_p3_false_saving_share_over_ten_percent_fails():
    j = scenario(make=noisy)
    assert j["P3"]["false_share"] > m.FALSE_MAX and not j["P3"]["false_passes"] and not j["P3"]["passes"]


def test_p3_detection_below_sixty_percent_fails():
    def blind(session):
        r = consistent_rec(session)
        r["e"] = np.zeros(5)          # nothing carried: no saving printed although the true saving is 30% on three turns
        r["f_hat"] = r["k"].copy()
        r["error"] = float(r["f_hat"].sum() / r["truth_t"].sum() - 1)
        return r
    j = scenario(make=blind)
    assert j["P3"]["detect_share"] == 0.0 and not j["P3"]["detect_passes"] and j["P3"]["false_passes"] and not j["P3"]["passes"]


def test_d1_d2_and_d3_fail_independently():
    def flat(session):                 # the fresh run made the calls the grouped turn made: nothing was avoided
        r = consistent_rec(session)
        r["truth_t"] = r["k"].copy()
        r["f_hat"] = r["k"] + 1.3 * (r["e"] > 0)
        r["error"] = float(r["f_hat"].sum() / r["truth_t"].sum() - 1)
        return r
    j = scenario(make=flat)
    assert not j["D1"]["passes"] and not j["D2"]["passes"] and j["D3"]["passes"] and j["verdict"] != "SUPPORTED"

    def lopsided(session):             # the non-carried turns avoided 1.0 calls each: D3 fails; the carried ones 1.3: D1 holds
        r = consistent_rec(session)
        r["truth_t"] = np.array([4.3, 4.3, 4.3, 5.0, 5.0])
        r["f_hat"] = r["k"] + 1.3 * (r["e"] > 0)
        r["error"] = float(r["f_hat"].sum() / r["truth_t"].sum() - 1)
        return r
    j3 = scenario(make=lopsided)
    assert j3["D1"]["passes"] and not j3["D3"]["passes"] and abs(j3["D3"]["mean"] - 1.0) < 1e-12 and j3["verdict"] != "SUPPORTED"


def test_d1_range_bounds_are_inclusive_and_registered():
    def with_avoided(av):
        def make(session):
            r = consistent_rec(session)
            r["truth_t"] = np.array([3 + av] * 3 + [4.0, 4.0])
            return r
        return make
    assert scenario(make=with_avoided(1.0))["D1"]["passes"] and scenario(make=with_avoided(1.6))["D1"]["passes"]
    assert not scenario(make=with_avoided(0.95))["D1"]["passes"] and not scenario(make=with_avoided(1.65))["D1"]["passes"]


def test_p2_limits_use_the_aa_floor_when_it_is_larger():
    assert scenario()["P2"]["limits"] == [0.15, 0.35]
    recs = {b: [consistent_rec(f"{b}{i}") for i in range(4)] for b in m.BATCHES}
    j2 = m.judge(recs, {b: comp_cases(recs[b], 1.15) for b in m.BATCHES}, (0.2, 0.5), M0_OK)
    assert j2["P2"]["limits"] == [0.2, 0.5] and j2["P2"]["aa"] == [0.2, 0.5]


def test_interval_coverage_uses_the_registered_session_constant():
    j = scenario({"G1": 0.25})       # truth 25% above f_hat: log error 0.22 > 1.645 * 0.10 = 0.1645, four of 12 sessions miss
    assert abs(j["P4"]["coverage"] - 8 / 12) < 1e-12 and not j["P4"]["passes"]
    j2 = scenario({"G1": 0.17})      # log error 0.157 < 0.1645: covered
    assert j2["P4"]["coverage"] == 1.0


def test_guard_alone_blocks_supported_and_the_candidate_reading_remains():
    j = scenario({"H": 0.20})        # H error about -17%: fails P1g (15%), pooled P1 median still small
    assert not j["P1g"]["passes"] and j["P1"]["passes"] and j["verdict"] == "CANDIDATE"


def test_candidate_needs_each_of_its_five_clauses_on_g():
    base = scenario({"H": 0.40})
    assert base["verdict"] == "CANDIDATE"
    assert scenario({"H": 0.40}, priced=(0.30, 0.03))["verdict"] == "NOT SUPPORTED"          # P6 on G
    assert scenario({"H": 0.40}, factor=1.0)["verdict"] == "NOT SUPPORTED"                   # P5 on G
    recs = {b: [noisy(f"{b}{i}") for i in range(4)] for b in m.BATCHES}
    j = m.judge(recs, {b: comp_cases(recs[b], 1.15) for b in m.BATCHES}, AA, M0_OK)           # P3 on G fails
    assert not j["candidate_reading_G"]["P3_passes"] and j["verdict"] == "NOT SUPPORTED"


# --- records from rows ------------------------------------------------------------------------------------------
def test_session_records_use_positions_two_to_six_the_indicator_and_the_fresh_mean():
    fresh, gr = synth_batch("G1", k_fn=lambda label, pos: 3 + pos, carried_fn=lambda label, pos: 0 if pos == 1 else (2 if pos == 2 else pos % 2))
    recs = m.session_records(fresh + gr)
    assert [r["session"] for r in recs] == list(m.LABELS["G1"]) and all(len(r["k"]) == 5 for r in recs)
    r = recs[0]
    assert list(r["k"]) == [5, 6, 7, 8, 9] and list(r["e"]) == [2, 1, 0, 1, 0]
    assert np.allclose(r["f_hat"], [5 + 1.3, 6 + 1.3, 7, 8 + 1.3, 9]) and np.allclose(r["truth_t"], 5.0)
    assert abs(r["error"] - (r["f_hat"].sum() / 25.0 - 1)) < 1e-12 and abs(r["k0_error"] - (35 / 25.0 - 1)) < 1e-12
    assert set(r["priced"]) == {"total", "usd"}
    assert "priced" not in m.session_records(fresh + gr, c=1.0)[0]


# --- end to end on synthetic rows -----------------------------------------------------------------------------
def synth_resdir(tmp_path, k_fn=None, carried_fn=None, drop=None):
    res = tmp_path / "res"
    res.mkdir()
    for f in ("baseline-estimate-r13-runs.json", "baseline-estimate-r15-runs.json", "baseline-estimate-r16-runs.json", "baseline-estimate-r20-runs.json",
              "prior-art-call-count.json"):
        shutil.copy(RES / f, res / f)
    seen = r21.load_batches(res)
    batches = {}
    for b in m.BATCHES:
        fresh, gr = synth_batch(b, k_fn, carried_fn)
        real = [r for r in seen[m.BASE[b]] if r["kind"] == "fresh"]
        tmpl = {}
        for t in sorted({r["task"] for r in real}):
            same = [r for r in real if r["task"] == t]
            tmpl[t] = {key: float(np.median([r[key] for r in same])) for key in ("inp", "cw", "cr", "out", "ctx1", "cw1", "ctx2", "cw2", "ctx_last")}
        new = []
        for g in gr:
            row = copy.deepcopy(g)
            row.update(tmpl[g["task"]])
            new.append(row)
        batches[b] = {"fixture": m.FIXTURE_OF[b], "rows": [r for r in new if not (drop and r["session"] == drop)]}
    (res / m.RUNS_FILE).write_text(json.dumps({"batches": batches}))
    return res


def test_load_joins_the_base_fresh_rows_and_the_new_grouped_rows(tmp_path):
    res = synth_resdir(tmp_path)
    rows = m.load(res)
    seen = r21.load_batches(res)
    for b in m.BATCHES:
        assert sum(r["kind"] == "fresh" for r in rows[b]) == sum(r["kind"] == "fresh" for r in seen[m.BASE[b]])
        assert sum(r["kind"] == "grouped" for r in rows[b]) == 24 and {r["session"] for r in rows[b] if r["kind"] == "grouped"} == set(m.LABELS[b])


def test_score_runs_end_to_end_on_synthetic_rows(tmp_path):
    res = synth_resdir(tmp_path)
    prior = json.loads((res / "prior-art-call-count.json").read_text())
    out = m.score(prior, res)
    assert out["verdict"] in ("SUPPORTED", "CANDIDATE", "NOT SUPPORTED") and out["verdict"] == out["gates"]["verdict"]
    assert out["gates"]["valid"] and set(out["m0"]) == set(m.BATCHES) and all(v["all_ok"] for v in out["m0"].values())
    assert out["gates"]["P4"]["n_sessions"] == 12 and len(out["descriptive"]["sessions"]) == 12 and out["gates"]["P2"]["stats"]["n"] == 60
    assert set(out["gates"]["P5"]["comparators"]) == {"K0", "K2", "K4", "E0h", "E10"} and out["gates"]["P5"]["gated"] == ["K0", "K2", "K4", "E10"]
    assert set(out["descriptive"]["avoided_by_kind"]["H"]) == {"carried", "read_and_edit", "no_file_operation_or_read_only"}
    assert out["constants"]["c6"] == 1.30 and out["constants"]["d3_range"] == [-0.6, 0.6]
    json.dumps(out, default=float)
    assert m.score(prior, res)["gates"]["P5"]["comparators"] == out["gates"]["P5"]["comparators"]       # seeded: repeatable


def test_score_is_not_informative_when_a_session_is_missing(tmp_path):
    res = synth_resdir(tmp_path)
    data = json.loads((res / m.RUNS_FILE).read_text())
    data["batches"]["H"]["rows"] = [r for r in data["batches"]["H"]["rows"] if r["session"] != "h4"]
    (res / m.RUNS_FILE).write_text(json.dumps(data))
    prior = json.loads((res / "prior-art-call-count.json").read_text())
    out = m.score(prior, res)
    assert out["verdict"] == "NOT INFORMATIVE" and out["gates"] == {"valid": False} and not out["m0"]["H"]["complete"] and out["m0"]["G1"]["all_ok"]


def test_descriptive_splits_the_avoided_calls_by_turn_kind(tmp_path):
    def carried_fn(label, pos):
        return 0 if pos == 1 else (1 if pos % 2 == 0 else 0)
    res = synth_resdir(tmp_path, k_fn=lambda label, pos: 4, carried_fn=carried_fn)
    rows = m.load(res)
    for r in rows["G1"]:
        if r["kind"] == "grouped" and r["pos"] == 5:
            r["edit_files"] = 0                  # a turn with no file operation
    recs = {b: m.session_records(rows[b]) for b in m.BATCHES}
    d = m.descriptive(recs, rows)
    kinds = d["avoided_by_kind"]["G1"]
    assert kinds["carried"]["n"] == 12 and kinds["read_and_edit"]["n"] == 4 and kinds["no_file_operation_or_read_only"]["n"] == 4
    tc = r21.truth_calls(rows["G1"])
    want = np.mean([tc[r["task"]] - 4 for r in rows["G1"] if r["kind"] == "grouped" and r["pos"] >= 2 and r["pos"] % 2 == 0])
    assert kinds["carried"]["mean"] == pytest.approx(want) and d["carried_by_position"]["G1"]["1"] == 0.0 and d["carried_by_position"]["G1"]["2"] == 1.0
    assert d["signed_median"]["G1"]["K0"] == pytest.approx(float(np.median([r["k0_error"] for r in recs["G1"]])))


# --- the command line -------------------------------------------------------------------------------------------
def test_extract_command_appends_batches_and_keeps_the_label(monkeypatch, tmp_path, capsys):
    fake = [{"kind": "grouped", "batch": "G1", "task": "t", "pos": 1}]
    calls = []
    monkeypatch.setattr(r22, "extract", lambda runmap, workspace, fixture, batch: calls.append((workspace, fixture, batch)) or [dict(x, batch=batch) for x in fake])
    (tmp_path / "map.json").write_text(json.dumps({"sessions": {}}))
    out = tmp_path / "runs.json"
    for batch in ("G1", "H"):
        monkeypatch.setattr(sys, "argv", ["x", "extract", "--batch", batch, "--runmap", str(tmp_path / "map.json"), "--workspace", str(tmp_path), "--out", str(out)])
        m.main()
    data = json.loads(out.read_text())
    assert set(data["batches"]) == {"G1", "H"} and data["model"] == m.MODEL and "no text" in data["label"]
    assert data["batches"]["G1"]["fixture"] == "confirm3" and data["batches"]["H"]["fixture"] == "spread20"
    assert calls[0][1] == m.CONFIRM3 and calls[1][1] == m.SPREAD20 and [c[2] for c in calls] == ["G1", "H"]
    assert capsys.readouterr().out.count("rows") == 2


def test_partitions_and_score_commands(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["x", "partitions"])
    m.main()
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(m.expected_partitions()))
    res = synth_resdir(tmp_path)
    real_score = m.score
    monkeypatch.setattr(m, "score", lambda prior: real_score(prior, res))
    out = tmp_path / "score.json"
    monkeypatch.setattr(sys, "argv", ["x", "score", "--out", str(out)])
    m.main()
    assert json.loads(out.read_text())["gates"]["valid"] is True and json.loads(capsys.readouterr().out)["valid"] is True


# --- the development facts of the plan, recomputed ---------------------------------------------------------------
def test_development_facts_are_the_ones_registered_in_the_plan():
    d = m.development(RES)
    assert d["n_turns"] == 140 and d["n_sessions"] == 28 and d["max_carried_files_in_a_turn"] == 1.0
    assert d["carried_turns"]["n"] == 85 and round(d["carried_turns"]["mean"], 2) == 1.30 and round(d["carried_turns"]["sd"], 2) == 0.51
    assert (d["carried_turns_by_fixture"]["confirm3"]["n"], d["carried_turns_by_fixture"]["spread20"]["n"]) == (78, 7)
    assert round(d["carried_turns_by_fixture"]["confirm3"]["mean"], 2) == 1.30 and round(d["carried_turns_by_fixture"]["spread20"]["mean"], 2) == 1.21
    assert d["read_and_edit_turns"]["n"] == 40 and round(d["read_and_edit_turns"]["mean"], 2) == -0.07 and round(d["read_and_edit_turns"]["sd"], 2) == 1.65
    assert d["no_file_operation_turns"]["n"] == 14 and round(d["no_file_operation_turns"]["mean"], 2) == 0.04
    assert d["read_only_turns"]["n"] == 1 and d["read_only_turns"]["mean"] == -0.5
    assert abs(d["carried_turns"]["mean"] - m.C6) < 0.005 and abs(d["leave_one_batch_out_rms_log"] - 0.092) < 0.0005
    assert m.S_SESSION >= d["leave_one_batch_out_rms_log"] and 1.24 <= min(d["leave_one_batch_out_c"].values()) and max(d["leave_one_batch_out_c"].values()) <= 1.34
    assert round(d["in_sample_session_error"]["p90"], 3) == 0.145 and round(d["k0_session_error"]["median"], 3) == 0.182
    assert round(d["k0_session_error"]["p90"], 3) == 0.336 and d["in_sample_session_error"]["median"] < 0.07
    assert d["carried_turns"]["n"] + d["read_and_edit_turns"]["n"] + d["no_file_operation_turns"]["n"] + d["read_only_turns"]["n"] == 140


# --- gaps found by the injected-fault check ------------------------------------------------------------------------
def _custom(make_rec, comps=None):
    recs = {b: [make_rec(b, i) for i in range(4)] for b in m.BATCHES}
    return recs, (comps or {b: comp_cases(recs[b], 1.15) for b in m.BATCHES})


def _rec(session, k, e, f, priced=(0.05, 0.03)):
    k, e, f = np.array(k, float), np.array(e, float), np.array(f, float)
    f_hat = k + 1.3 * (e > 0)
    return {"session": session, "k": k, "e": e, "truth_t": f, "f_hat": f_hat, "error": float(f_hat.sum() / f.sum() - 1),
            "k0_error": float(k.sum() / f.sum() - 1), "priced": {"total": priced[0], "usd": priced[1]}}


def test_task_level_class_boundaries_are_inclusive_where_registered(monkeypatch):
    monkeypatch.setattr(m, "C6", 1.0)
    monkeypatch.setattr(m, "SAVE_PRINT", 0.5)
    monkeypatch.setattr(m, "SAVE_HIGH", 0.5)
    # true saving exactly 0.5 (k = 1, f = 2) is high (>=) and not low (<); printed saving exactly 0.5 (k = 1, one carried turn) counts as printed (>=)
    t = m.task_level([{"k": np.array([1.0]), "e": np.array([1.0]), "truth_t": np.array([2.0])}])
    assert t["n_high"] == 1 and t["n_low"] == 0 and t["detect_share"] == 1.0
    # true saving 0.0909 is low; printed 0.5 counts (>=)
    t2 = m.task_level([{"k": np.array([1.0]), "e": np.array([1.0]), "truth_t": np.array([1.1])}])
    assert t2["n_low"] == 1 and t2["false_share"] == 1.0
    # true saving exactly 0.5 is not low
    t3 = m.task_level([{"k": np.array([1.0]), "e": np.array([0.0]), "truth_t": np.array([2.0])}])
    assert t3["n_low"] == 0 and t3["n_high"] == 1


def test_p1_p2_p6_each_need_their_90th_percentile_and_their_median():
    def three_in_twelve(big):
        def make(b, i):
            r = consistent_rec(f"{b}{i}", shift=0.5 if i == 0 else 0.0, priced=(0.40, 0.03) if (big == "priced" and i == 0) else (0.05, 0.03))
            return r
        return make
    recs, comps = _custom(lambda b, i: three_in_twelve("none")(b, i))
    j = m.judge(recs, comps, AA, M0_OK)
    assert j["P1"]["stats"]["median"] < 1e-9 and j["P1"]["stats"]["p90"] > m.P1_LIMITS[1] and not j["P1"]["passes"]       # p90 alone fails P1
    recs, comps = _custom(lambda b, i: three_in_twelve("priced")(b, i))
    j2 = m.judge(recs, comps, AA, M0_OK)
    assert j2["P6"]["priced"]["total"]["median"] <= 0.15 and j2["P6"]["priced"]["total"]["p90"] > 0.25 and not j2["P6"]["passes"]       # p90 alone fails P6
    j3 = scenario({"G1": -0.1667, "G2": -0.1667, "H": -0.1667})            # every turn about 20% off, none beyond 35%
    assert not j3["P2"]["passes"] and j3["P2"]["stats"]["p90"] <= 0.35 and j3["P2"]["stats"]["median"] > 0.15


def test_p3_detection_needs_ten_high_cases():
    recs = {b: [consistent_rec(f"{b}{i}") for i in range(1)] for b in m.BATCHES}
    j = m.judge(recs, {b: comp_cases(recs[b], 1.15) for b in m.BATCHES}, AA, M0_OK)
    assert j["P3"]["n_high"] == 9 and j["P3"]["detect_share"] == 1.0 and not j["P3"]["detect_passes"]


def test_p4_needs_the_half_width_as_well_as_the_coverage(monkeypatch):
    monkeypatch.setattr(m, "S_SESSION", 0.2)
    j = scenario()
    assert j["P4"]["coverage"] == 1.0 and j["P4"]["half_width"] > m.HALF_WIDTH_MAX and not j["P4"]["passes"] and j["verdict"] != "SUPPORTED"


def test_d2_fails_for_a_weak_correlation_that_is_not_missing():
    def make(b, i):
        return _rec(f"{b}{i}", [3, 3, 3, 4, 4], [1, 1, 1, 0, 0], [3.5, 5.1, 4.3, 5.3, 5.3])      # carried avoided 0.5, 2.1, 1.3; others 1.3, 1.3
    recs, comps = _custom(make)
    j = m.judge(recs, comps, AA, M0_OK)
    assert j["D2"]["corr"] is not None and abs(j["D2"]["corr"]) < m.D2_MIN and not j["D2"]["passes"]


def test_each_derivation_check_alone_blocks_supported():
    def run(carried_avoided, other_avoided):
        recs, comps = _custom(lambda b, i: _rec(f"{b}{i}", [3, 3, 3, 4, 4], [1, 1, 1, 0, 0], [3 + carried_avoided] * 3 + [4 + other_avoided] * 2))
        return m.judge(recs, comps, AA, M0_OK)
    base = run(1.3, 0.0)
    assert base["verdict"] == "SUPPORTED"
    d3 = run(1.3, 0.7)             # only D3 fails; G alone still reads as a candidate
    assert not d3["D3"]["passes"] and all(d3[g]["passes"] for g in ("P1", "P1g", "P2", "P3", "P4", "P5", "P6", "D1", "D2")) and d3["verdict"] == "CANDIDATE"
    d1 = run(1.7, 0.0)             # only D1 fails, and it is a clause of the candidate reading as well
    assert not d1["D1"]["passes"] and all(d1[g]["passes"] for g in ("P1", "P1g", "P2", "P3", "P4", "P5", "P6", "D2", "D3")) and d1["verdict"] == "NOT SUPPORTED"
    assert d1["candidate_reading_G"]["D1_passes"] is False and d1["candidate_reading_G"]["candidate"] is False


def test_guard_alone_blocks_supported_when_everything_else_holds():
    j = scenario({"H": 0.1779})        # H error -15.1%: over the 15% guard, inside the 90% interval; pooled D1 and D3 stay inside their ranges
    assert not j["P1g"]["passes"] and all(j[g]["passes"] for g in ("P1", "P2", "P3", "P4", "P5", "P6", "D1", "D2", "D3"))
    assert j["verdict"] == "CANDIDATE"


def test_each_candidate_clause_is_needed():
    # P1 on G: sessions 11.6% off because the two non-carried turns (10 calls each) avoided 1.7 calls each; comparators worse (1.5), the rest holds
    recs, comps = _custom(lambda b, i: _rec(f"{b}{i}", [3, 3, 3, 10, 10], [1, 1, 1, 0, 0], [4.6, 4.6, 4.6, 11.7, 11.7]), None)
    comps = {b: comp_cases(recs[b], 1.5) for b in m.BATCHES}
    j = m.judge(recs, comps, AA, M0_OK)
    c = j["candidate_reading_G"]
    assert not c["P1_passes"] and c["P3_passes"] and c["P5_passes"] and c["P6_passes"] and c["D1_passes"] and j["verdict"] == "NOT SUPPORTED"
    # P3 on G: one carried turn per session prints 24% although it avoided 0.3 calls; the carried mean stays 1.3
    recs, comps = _custom(lambda b, i: _rec(f"{b}{i}", [4, 3, 3, 4, 4], [1, 1, 1, 0, 0], [4.3, 5.3, 4.3, 4.0, 4.0]))
    j2 = m.judge(recs, comps, AA, M0_OK)
    c2 = j2["candidate_reading_G"]
    assert not c2["P3_passes"] and c2["P1_passes"] and c2["P5_passes"] and c2["P6_passes"] and c2["D1_passes"] and j2["verdict"] == "NOT SUPPORTED"


def test_the_candidate_reading_uses_the_comparators_of_g_alone_and_every_gated_one():
    recs = {b: [consistent_rec(f"{b}{i}", -0.0766) for i in range(4)] for b in m.BATCHES}       # K6 sessions about 8% off
    comps = {b: comp_cases(recs[b], 1.0) for b in m.BATCHES}
    for b in m.G_BATCHES:
        for c in comps[b]:
            for e in m.GATED:
                c["est"][e] = c["truth_t"] * 1.05                                              # G comparators 5% off: K6 does not beat them on G
    comps["H"] = comp_cases(recs["H"], 1.0) * 100
    for c in comps["H"]:
        for e in m.GATED:
            c["est"][e] = c["truth_t"] * 2.0                                                    # many H cases at 100% off: pooled comparators are far worse
    j = m.judge(recs, comps, AA, M0_OK)
    assert j["P5"]["passes"] and j["candidate_reading_G"]["P5_passes"] is False
    # one gated comparator tied on G is enough to fail the G reading
    comps2 = {b: comp_cases(recs[b], 2.0) for b in m.BATCHES}
    for b in m.G_BATCHES:
        for c in comps2[b]:
            c["est"]["E10"] = c["truth_t"] * 1.0
    comps2["H"] = comp_cases(recs["H"], 2.0) * 100
    j2 = m.judge(recs, comps2, AA, M0_OK)
    assert j2["candidate_reading_G"]["P5_passes"] is False


def test_development_excludes_carried_turns_from_the_other_two_kinds(monkeypatch):
    turns = [{"batch": "A", "session": "s", "pos": 2, "k": 4.0, "e": 1.0, "rf": 1.0, "ef": 1.0, "avoided": 1.0},      # carried a file and read another
             {"batch": "A", "session": "s", "pos": 3, "k": 4.0, "e": 1.0, "rf": 0.0, "ef": 0.0, "avoided": 2.0},
             {"batch": "A", "session": "s", "pos": 4, "k": 4.0, "e": 0.0, "rf": 1.0, "ef": 1.0, "avoided": 0.5},
             {"batch": "B", "session": "t", "pos": 2, "k": 4.0, "e": 0.0, "rf": 0.0, "ef": 0.0, "avoided": -0.5}]
    monkeypatch.setattr(m, "seen_turns", lambda res_dir=RES: turns)
    d = m.development(RES)
    assert d["carried_turns"]["n"] == 2 and d["read_and_edit_turns"] == {"n": 1, "mean": 0.5, "sd": None}
    assert d["no_file_operation_turns"] == {"n": 1, "mean": -0.5, "sd": None} and d["read_only_turns"]["n"] == 0


def test_score_uses_the_registered_aa_floor_and_the_prior_of_each_fixture(tmp_path):
    res = synth_resdir(tmp_path)
    prior = json.loads((res / "prior-art-call-count.json").read_text())
    out = m.score(prior, res)
    seen = r21.load_batches(res)
    want = [float(np.mean(x)) for x in zip(*(r21.aa_floor(seen[b]) for b in ("A", "D")))]
    assert out["gates"]["P2"]["aa"] == pytest.approx(want)
    rows = m.load(res)
    draws = r21.outside_draws(prior) | r21.fixture_draws(seen)
    rng = np.random.default_rng(m.SEED)
    comp = {b: r21.session_cases(rows[b], r21.prior_of(draws, m.FIXTURE_OF[b]), rng, priced=False) for b in m.BATCHES}
    assert out["gates"]["P5"]["comparators"] == json.loads(json.dumps(m._comparators(comp, m.BATCHES), default=float))


def test_p1_fails_on_the_median_alone():
    j = scenario({"G1": 0.136, "G2": 0.136, "H": 0.136})          # every session 12% under: the 90th percentile is inside 20%, the median outside 10%
    assert j["P1"]["stats"]["median"] > m.P1_LIMITS[0] and j["P1"]["stats"]["p90"] <= m.P1_LIMITS[1] and not j["P1"]["passes"]
