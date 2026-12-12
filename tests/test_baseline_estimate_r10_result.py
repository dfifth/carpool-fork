"""Tests that read the committed round-10 result (aggregates only) and the report built from it."""
import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r10 as r10
from bench.optimizer_lab import baseline_estimate_r10_report as rep

R = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "baseline-estimate-r10.json"
pytestmark = pytest.mark.skipif(not R.exists(), reason="round-10 result not committed yet")


def test_registered_verdict_recomputes_from_the_committed_numbers():
    r = json.loads(R.read_text())
    again = r10.claims(r["held_out"], r["claims"]["chosen"])
    assert again == r["claims"] and again["verdict"] == "NOT SUPPORTED"
    assert again["m1"]["holds"] is False and again["m2"]["holds"] is False
    assert r["claims"]["chosen"] == min(r10.LEARNED, key=lambda n: r["dev_selection"][n]["dev_loco_mae"])      # the registered selection rule
    assert set(r["split"]["held_out_categories"]) == {"math_problems", "code_generation", "hf_trace", "shell_devops"}
    for t in r10.TARGETS:
        for n in r10.LEARNED:                                                           # no learned model gets under a 60% median ratio error
            assert r["held_out"][t][n]["median_ratio_err"] > 0.6


def test_result_and_report_hold_aggregates_only():
    pat = re.compile(r"/home/|/root/|/tmp/|sk-ant|Bearer|password|api_key")
    text = R.read_text()
    assert not pat.search(text) and "prompt" not in {k for k in json.loads(text)}
    assert not pat.search(rep.tables(json.loads(text)))


def test_report_prints_every_table():
    text = rep.tables(json.loads(R.read_text()))
    for k in ("R10-1", "R10-2", "R10-3", "R10-4", "R10-5"):
        assert f"### {k}" in text
    assert "NOT SUPPORTED" in text and "(chosen)" in text
