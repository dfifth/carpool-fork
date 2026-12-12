"""Tests that read the committed round-9 results (aggregates only) and the report built from them."""
import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r9_report as rep

RES = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results"
R9, AA = RES / "baseline-estimate-r9.json", RES / "baseline-estimate-r9-aa.json"
pytestmark = pytest.mark.skipif(not (R9.exists() and AA.exists()), reason="round-9 results not committed yet")


def test_registered_verdict_and_gates_recompute_from_the_committed_numbers():
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    from bench.optimizer_lab import baseline_estimate_r9 as r9
    r = json.loads(R9.read_text())
    again = r9.claims(r["held_out"])
    assert again["verdict"] == r["claims"]["verdict"] == "NOT SUPPORTED"
    assert again["m1"]["holds"] is False and again["m2"]["holds"] is False and again["m3"]["holds"] is True
    for t in ("y_out", "y_tot"):
        assert r["held_out"][t]["P2"]["mae_log"] > r["held_out"][t]["P0"]["mae_log"]       # the text model is worse than the median
        assert r["held_out"][t]["variance"]["within_sd"] > 1.0 and r["held_out"][t]["variance"]["icc"] < 0.2
    assert set(r["split"]["held_out_repos"]) == {"iterative/dvc", "bokeh/bokeh", "getmoto/moto", "pandas-dev/pandas", "conan-io/conan"}


def test_results_hold_aggregates_only():
    pat = re.compile(r"/home/|/root/|/tmp/|@|sk-ant|Bearer|password|api_key", re.I)
    for p in (R9, AA):
        text = p.read_text()
        assert not pat.search(text), p.name
        assert "instance_id" not in text and "issue" not in json.loads(text).get("held_out", {})
    assert not re.search(r"/home/|/root/|/tmp/|@", rep.tables(json.loads(R9.read_text()), json.loads(AA.read_text())))


def test_aa_first_blocks_and_the_setting_adjusted_block_agree_in_shape():
    aa = json.loads(AA.read_text())
    assert aa["ks"] == [1, 3, 6, 12] and {"configuration_effect", "setting_adjusted"} <= set(aa)
    for name in ("output", "total"):
        e = [aa[name][str(k)]["median_abs_error"] for k in aa["ks"]]
        assert e == sorted(e, reverse=True)                                    # more tasks, tighter, but never tight
        assert aa[name]["12"]["false_saving_15"] > 0.2                         # still a false 15% saving in over a fifth of sets
        assert aa["setting_adjusted"][name]["12"]["false_saving_15"] > 0.2
    assert aa["configuration_effect"]["y_out"]["mean_log_gap"] > 0.5


def test_report_prints_every_table():
    text = rep.tables(json.loads(R9.read_text()), json.loads(AA.read_text()))
    for k in ("R9-1", "R9-2", "R9-3", "R9-4", "R9-5"):
        assert f"### {k}" in text
    assert "NOT SUPPORTED" in text and "setting-adjusted" in text
