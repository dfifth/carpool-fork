"""Round 21: the single scoring run recomputed from the committed rows, the registered rules applied to the stored gates, the numbers the findings text quotes,
the post hoc diagnostics (recomputable block and local-log block), and the privacy of the stored files."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r21 as m
from bench.optimizer_lab import baseline_estimate_r21_posthoc as ph

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench/optimizer_lab/results"
SCORE = RES / "baseline-estimate-r21.json"
POSTHOC = RES / "baseline-estimate-r21-posthoc.json"
needs_score = pytest.mark.skipif(not SCORE.exists(), reason="scoring run not made yet")
needs_posthoc = pytest.mark.skipif(not POSTHOC.exists(), reason="post hoc diagnostics not made yet")


def _score() -> dict:
    return json.loads(SCORE.read_text())


@needs_score
def test_score_is_recomputed_from_the_stored_rows():
    again = m.score(m.load_batches(), json.loads((RES / "prior-art-call-count.json").read_text()), json.loads((RES / "baseline-estimate-r17.json").read_text()))
    assert json.loads(json.dumps(again, sort_keys=True)) == _score()


@needs_score
def test_stored_constants_are_the_registered_ones():
    c = _score()["constants"]
    assert (c["seed"], c["n_cal"], c["n_draws"], c["w_shrink"], c["rho_e10"], c["lambda_e10"]) == (21021, 9, 200, 0.8, 0.72, 0.8)
    assert (c["save_print"], c["false_max"], c["cover_min"], c["half_width_max"], c["d1_factor"], c["d2_tol"]) == (0.15, 0.10, 0.85, 0.25, 1.3, 0.25)
    assert c["p1_limits"] == [0.10, 0.20] and c["p2_base"] == [0.15, 0.35]


@needs_score
def test_registered_verdict_is_not_supported_and_the_derivation_does_not_hold():
    v = _score()["verdicts"]
    assert v["estimator"] == "NOT SUPPORTED" and v["derivation"] == "DOES NOT HOLD" and v["primary"] == "K4"
    assert v["D1"] is False and v["D2"] is True and v["gates_confirm3"] is False and v["gates_spread20"] is False


@needs_score
def test_the_verdict_follows_the_registered_rule_from_the_stored_gates():
    d = _score()
    fx = d["fixtures"]

    def gates(b):
        return b["P1"]["verdict"] == "SUPPORTED" and b["P2"]["passes"] and b["P3"]["passes"] and b["P4"]["passes"] and b["P5"]["passes"]

    c, s = fx["confirm3"], fx["spread20"]
    d1 = c["D1"]["passes"] and s["D1"]["passes"]
    d2 = s["D2"]["passes"]  # registered: the scaling check is made in spread20, where the fault counts differ
    assert d["verdicts"]["D1"] == d1 and d["verdicts"]["D2"] == d2
    want = "SUPPORTED" if gates(c) and gates(s) and d1 and d2 else "CANDIDATE" if gates(c) and d1 and d2 else "NOT SUPPORTED"
    assert d["verdicts"]["estimator"] == want
    assert m.verdicts(fx, d["verdicts"]["D2"])["estimator"] == want


@needs_score
def test_each_gate_follows_its_registered_threshold():
    fx = _score()["fixtures"]
    for name, b in fx.items():
        assert b["P4"]["passes"] == (b["P4"]["coverage"] >= m.COVER_MIN and b["P4"]["median_half_width"] <= m.HALF_WIDTH_MAX), name
        assert b["P3"]["passes"] == (b["P3"]["printed_share"]["K4"] <= m.FALSE_MAX), name
        assert b["D1"]["passes"] == (1 / m.D1_FACTOR <= b["D1"]["ratio"] <= m.D1_FACTOR), name
        assert b["P5"]["passes"] == all(b["P5"]["beats"].values()), name


@needs_score
def test_the_numbers_the_findings_text_quotes():
    d = _score()
    c, s = d["fixtures"]["confirm3"], d["fixtures"]["spread20"]
    assert round(c["session"]["K4"]["median"], 3) == 0.140 and round(c["session"]["K4"]["p90"], 3) == 0.286
    assert round(c["session"]["E0h"]["median"], 3) == 0.050 and round(c["session"]["K0"]["median"], 3) == 0.314
    assert round(c["D1"]["ratio"], 2) == 2.19 and round(s["D1"]["ratio"], 2) == 0.95
    assert round(c["P4"]["coverage"], 3) == 0.642 and round(s["P3"]["printed_share"]["K4"], 3) == 0.815
    assert round(s["session"]["K4"]["median"], 3) == 0.367 and round(s["session"]["K0"]["median"], 3) == 0.084
    assert round(d["draws"]["spread20"], 3) == 1.082 and round(d["draws"]["confirm3"], 3) == 0.743
    assert round(d["outside_loo"]["coverage"], 3) == 0.778 and round(d["outside_loo"]["median_abs_log_error"], 3) == 0.188
    sz = d["sample_size"]
    assert [sz[k]["n_per_arm_median_10"] for k in ("confirm3", "spread20", "real_users_round17")] == [3, 24, 115]
    assert [sz[k]["n_per_arm_median_20"] for k in ("confirm3", "spread20", "real_users_round17")] == [1, 6, 29]


@needs_score
def test_the_stored_design_is_the_registered_one():
    d = _score()
    assert d["fixtures"]["confirm3"]["n_sessions"] == 12 and d["fixtures"]["confirm3"]["n_cases"] == 2400
    assert d["fixtures"]["spread20"]["n_sessions"] == 4 and d["fixtures"]["spread20"]["n_cases"] == 800
    assert sorted(d["draws"]) == sorted(list(m.POOL_IDS) + ["confirm3", "spread20"])
    for fixture, block in d["fixtures"].items():
        assert block["prior"]["n"] == 8 and block["prior"]["theta"] > 0, fixture
        assert fixture not in block["prior"].get("members", [])


# --- the post hoc diagnostics -----------------------------------------------------------------------------------------
@needs_posthoc
def test_posthoc_recomputable_block_is_recomputed_from_the_stored_rows():
    stored = json.loads(POSTHOC.read_text())["recomputable_from_the_repository"]
    assert json.loads(json.dumps(ph.reproducible(m.load_batches()), sort_keys=True)) == stored


@needs_posthoc
def test_posthoc_states_what_it_is_and_nothing_in_it_is_a_gate():
    d = json.loads(POSTHOC.read_text())
    assert "descriptive only" in d["label"] and "nothing gated" in d["label"]
    assert "cannot be recomputed" in d["from_local_logs_not_recomputable_from_the_repository"]["label"]
    assert "not an independent test" in d["from_local_logs_not_recomputable_from_the_repository"]["post_hoc_estimator_check"]["what"]


@needs_posthoc
def test_posthoc_session_spread_exceeds_task_noise_in_confirm3_and_the_oracle_ratio_still_misses_the_limits():
    r = json.loads(POSTHOC.read_text())["recomputable_from_the_repository"]["confirm3"]
    assert r["sd_log_ratio_between_sessions"] > 2 * r["sd_log_ratio_from_task_noise_alone"] and r["excess_sd_log"] > 0.1
    o = r["oracle_fixture_ratio_error"]
    assert o["n_sessions"] == 12 and o["median"] > m.P1_LIMITS[0] and o["p90"] > m.P1_LIMITS[1]
    assert len(r["ratio_by_session"]) == 12 and 0.6 < min(r["ratio_by_session"].values()) and max(r["ratio_by_session"].values()) < 1.0


@needs_posthoc
def test_posthoc_local_log_counts_are_internally_consistent():
    split = json.loads(POSTHOC.read_text())["from_local_logs_not_recomputable_from_the_repository"]["call_class_split"]
    for fixture, d in split.items():
        for arm in ("fresh_per_task", "grouped_later_task_turns"):
            a = d[arm]
            assert abs(a["explore"] + a["non_explore"] - a["calls"]) < 0.01, (fixture, arm)
        assert d["fresh_per_task"]["n"] == {"confirm3": 96, "spread20": 48}[fixture]
        assert d["grouped_later_task_turns"]["n"] == {"confirm3": 60, "spread20": 20}[fixture]
    assert split["confirm3"]["ratio_grouped_over_fresh"]["explore"] < split["confirm3"]["ratio_grouped_over_fresh"]["non_explore"]
    corr = json.loads(POSTHOC.read_text())["from_local_logs_not_recomputable_from_the_repository"]["session_log_ratio_vs_reads_per_later_task_turn"]
    assert corr["n_sessions"] == 16 and corr["pearson"] > 0.5


# --- privacy ----------------------------------------------------------------------------------------------------------
PRIVATE = re.compile(r"/home|/tmp|/root|session_[0-9A-Za-z]{6}|agent-[0-9a-f]{8}|transcript")


@pytest.mark.parametrize("path", [SCORE, POSTHOC])
def test_stored_files_hold_no_paths_or_session_identifiers(path):
    if not path.exists():
        pytest.skip("file not made yet")
    assert PRIVATE.search(path.read_text()) is None
