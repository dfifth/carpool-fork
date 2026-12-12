"""Round 32's stored record: invalid (relative workspace root in the prompts), never scored; the runs file keeps counts and the spend."""
from __future__ import annotations

import json

from bench.optimizer_lab import confirm_r32 as cr


def test_round_32_is_recorded_invalid_and_unscored():
    res = json.loads((cr.RES / "confirm-r32.json").read_text())
    assert res["verdict"] == {"valid": False, "calls": "NO GO", "usd": "NO GO"} and res["scored"] is False
    assert res["unaccepted"] == {"solo": 19, "solo_of": 96, "grouped": 6, "grouped_of": 48}
    assert set(res) == {"label", "verdict", "scored", "reason", "unaccepted", "spend_usd", "next"}     # no estimator block of any kind


def test_the_runs_file_keeps_counts_and_the_spend():
    data = json.loads((cr.RES / "confirm-r32-runs.json").read_text())
    rows = [r for b in data["batches"].values() for r in b["rows"]]
    assert len(rows) == 144 and sum(not r["accepted"] for r in rows) == 25
    sp = data["spend_usd"]
    assert (sp["round_total"], sp["loop_total_before"], sp["loop_total_after"]) == (6.1396, 9.5168, 15.6564)
    assert abs(sp["warm_up_and_stage_0"] + sp["solo_stage_1"] + sp["sessions_stage_2"] - sp["round_total"]) < 1e-3
    text = json.dumps(data)
    for banned in ("/tmp/", "/home/", "scratchpad", "transcript", "session_0"):
        assert banned not in text
