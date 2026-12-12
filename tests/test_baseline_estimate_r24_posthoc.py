"""Round 24 post hoc (descriptive only, chosen after the registered result): recomputed from the committed rows, the numbers the findings quote, and the
effect of the repaired reference on rounds 22 and 23."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r24 as m
from bench.optimizer_lab import baseline_estimate_r24_posthoc as ph

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench/optimizer_lab/results"
POSTHOC = RES / "baseline-estimate-r24-posthoc.json"
needs = pytest.mark.skipif(not POSTHOC.exists(), reason="post hoc diagnostics not made yet")


def _norm(x):
    return json.loads(json.dumps(x, sort_keys=True, default=float))


def _stored() -> dict:
    return json.loads(POSTHOC.read_text())["recomputable_from_the_repository"]


@needs
def test_posthoc_is_recomputed_from_the_repository():
    assert _norm(ph.reproducible()) == _stored()


@needs
def test_posthoc_states_what_it_is():
    label = json.loads(POSTHOC.read_text())["label"]
    assert "descriptive only" in label and "nothing gated" in label and "chosen after" in label and "not results" in label


@needs
def test_call_count_depends_on_the_session_mode_not_on_the_carried_indicator_alone():
    s = _stored()["structure_of_long_runs"]
    c = s["cells"]
    assert {k: v["n"] for k, v in c.items()} == {"carried=0,k=4": 24, "carried=0,k=5": 1, "carried=1,k=3": 30, "carried=1,k=4": 11}
    assert round(c["carried=1,k=3"]["mean_avoided"], 3) == 1.458 and round(c["carried=1,k=4"]["mean_avoided"], 3) == 0.364
    assert round(c["carried=0,k=4"]["mean_avoided"], 3) == 0.469 and c["carried=0,k=5"]["mean_avoided"] == -1.0
    assert sum(v["n"] for v in c.values()) == 66
    ses = s["sessions"]
    assert {k: v["modal_k"] for k, v in ses.items()} == {"l1a": 4, "l1b": 3, "l2a": 4, "l2b": 3, "l3a": 3, "l3b": 4}
    assert [ses[k]["share_at_mode"] for k in ("l1a", "l1b", "l2b", "l3b")] == [1.0] * 4
    assert round(ses["l2a"]["share_at_mode"], 3) == 0.818 and round(ses["l3a"]["share_at_mode"], 3) == 0.636
    assert round(s["fresh_calls_overall"]["mean"], 3) == 4.417 and round(s["fresh_calls_overall"]["cv"], 3) == 0.100
    assert s["position_1_k"] == {"l1a": 5, "l1b": 5, "l2a": 4, "l2b": 4, "l3a": 4, "l3b": 4}
    assert all(sum(v["k_counts"].values()) == v["turns"] == 11 for v in ses.values())


@needs
def test_all_the_false_savings_but_one_are_in_one_session():
    f = _stored()["false_savings"]
    assert (f["n_low"], f["n_false"]) == (24, 9)
    assert f["by_session"]["l1a"] == {"low": 8, "false": 8} and f["by_session"]["l1b"] == {"low": 1, "false": 1}
    assert sum(v["false"] for k, v in f["by_session"].items() if k not in ("l1a", "l1b")) == 0
    g = json.loads((RES / "baseline-estimate-r24.json").read_text())["gates"]["P3"]
    assert (f["n_low"], f["n_false"] / f["n_low"]) == (g["n_low"], pytest.approx(g["false_share"]))  # the registered P3, recomputed


@needs
def test_the_repaired_reference_changes_no_verdict_and_no_gate_of_rounds_22_and_23():
    r = _stored()["reference_effect_on_rounds_22_and_23"]
    for name, verdict in (("round_22", "NOT SUPPORTED"), ("round_23", "CANDIDATE")):
        a, b = r[name]["stored_reference"], r[name]["warm_reference"]
        assert a["verdict"] == b["verdict"] == verdict and a["valid"] and b["valid"] and a["passes"] == b["passes"]
        assert all(a["launch_comparable"].values()) and all(b["launch_comparable"].values())
    a, b = r["round_23"]["stored_reference"], r["round_23"]["warm_reference"]
    assert (round(a["P6_total"]["p90"], 3), round(b["P6_total"]["p90"], 3)) == (0.140, 0.162) and (round(a["P6_usd"]["p90"], 3), round(b["P6_usd"]["p90"], 3)) == (0.131, 0.126)
    a, b = r["round_22"]["stored_reference"], r["round_22"]["warm_reference"]
    assert (round(a["P6_usd"]["p90"], 3), round(b["P6_usd"]["p90"], 3)) == (0.164, 0.116) and (round(a["P1"]["median"], 3), round(b["P1"]["median"], 3)) == (0.099, 0.085)


@needs
def test_the_cold_start_reference_overstated_the_fresh_dollars_of_one_task():
    p = _stored()["reference_effect_on_rounds_22_and_23"]["to_binary_r3_fresh_run_mean"]
    assert round(p["stored_batch_A"]["usd"], 3) == 0.524 and round(p["warm_repair"]["usd"], 3) == 0.276
    assert round(p["stored_batch_A"]["total"]) == 380089 and round(p["warm_repair"]["total"]) == 312400


@needs
def test_the_session_that_fails_is_the_only_one_that_puts_the_edit_and_the_test_in_two_calls():
    b = _stored()["batching_in_long_runs"]
    ses = b["sessions"]
    assert ses["l1a"]["edit_and_test_in_one_call"] == 0.0 and all(ses[k]["edit_and_test_in_one_call"] == 1.0 for k in ("l1b", "l2a", "l2b", "l3a", "l3b"))
    assert [ses[k]["calls_per_turn"] for k in m.LABELS] == pytest.approx([4.0, 3.0, 4.0, 3.0, 37 / 11, 4.0])
    assert [round(ses[k]["tool_uses_per_turn"], 2) for k in m.LABELS] == [5.0, 4.91, 5.0, 4.0, 5.0, 5.0]
    assert all(v["turns"] == 11 for v in ses.values())
    assert (round(b["fresh_confirm3"]["edit_and_test_in_one_call"], 4), b["fresh_confirm3"]["runs"]) == (0.6875, 96)
    assert (round(b["fresh_confirm3"]["calls_per_tool_use"], 3), round(b["fresh_spread20"]["calls_per_tool_use"], 3)) == (0.748, 0.817)
    assert (round(b["fresh_confirm3"]["calls_per_run"], 3), round(b["fresh_confirm3"]["tool_uses_per_run"], 3)) == (4.417, 5.906)
    assert (b["fresh_spread20"]["runs"], round(b["fresh_spread20"]["edit_and_test_in_one_call"], 4)) == (48, 0.5833)


@needs
def test_a_tool_count_removes_the_tail_on_one_fixture_and_fails_on_the_other():
    e = _stored()["tool_count_exploration"]
    c, s = e["confirm3"], e["spread20"]
    assert (c["sessions"], s["sessions"]) == (22, 8) and e["constants"] == {"c6": 1.3, "carried_tool_uses": 1.0}
    assert (round(e["rho"]["confirm3"], 3), round(e["rho"]["spread20"], 3)) == (0.817, 0.748)  # each fixture uses the OTHER fixture's fresh ratio
    k6, t2, k0 = c["K6"], c["T2"], c["K0"]
    assert [round(x, 3) for x in (k6["median_abs"], k6["p90_abs"], k6["worst_abs"], k6["signed_median"])] == [0.060, 0.160, 0.215, -0.049] and k6["over_15_percent"] == 3
    assert [round(x, 3) for x in (t2["median_abs"], t2["p90_abs"], t2["worst_abs"], t2["signed_median"])] == [0.069, 0.115, 0.168, 0.011] and t2["over_15_percent"] == 1
    assert (round(k0["median_abs"], 3), k0["over_15_percent"]) == (0.238, 14)
    assert [round(s[n]["median_abs"], 3) for n in ("K0", "K6", "T2")] == [0.080, 0.093, 0.276] and s["T2"]["over_15_percent"] == 5 and s["K6"]["over_15_percent"] == 0
    own = e["T2_with_the_fixture_own_rho"]
    assert (round(own["confirm3"]["signed_median"], 3), round(own["spread20"]["signed_median"], 3)) == (-0.075, -0.209)
    ls = e["l_sessions"]
    assert round(ls["l1a"]["K6"], 3) == 0.215 and round(ls["l1a"]["T2"], 3) == 0.124 and sorted(ls) == list(m.LABELS)
    assert round(ls["l1a"]["K6"], 6) == round(json.loads((RES / "baseline-estimate-r24.json").read_text())["descriptive"]["sessions"]["l1a"]["k6_error"], 6)


PRIVATE = re.compile(r"/home|/tmp|/root|session_[0-9A-Za-z]{6}|agent-[0-9a-f]{8}|transcript")


def test_posthoc_file_holds_no_paths_or_session_identifiers():
    if not POSTHOC.exists():
        pytest.skip("file not made yet")
    assert PRIVATE.search(POSTHOC.read_text()) is None
