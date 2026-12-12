"""Pinned development-half aggregates of the public TraceLab call table (descriptive, not gated), and that nothing private is in them."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

P = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab" / "results" / "tracelab-dev-descriptive-r17.json"


@pytest.fixture(scope="module")
def r():
    return json.loads(P.read_text())


def test_only_the_development_half_is_described(r):
    assert r["claude_users_total"] == 46 and r["dev_users"] == 20
    assert "development half" in r["data"]
    assert r["file_sha256"] == "cb8c2b1d23307090c8057c747f955663bacde16a49f84a3c5071a1e2e96a7ab8"
    assert "NaN" not in P.read_text()


def test_pinned_numbers(r):
    assert r["dev_tasks"] == 15673 and r["tasks_dropped_with_zero_tokens"] == 17
    assert r["calls_per_task"]["50"] == 2 and r["calls_per_task"]["90"] == 16 and r["calls_per_task"]["99"] == 98
    assert round(r["calls_per_task"]["share_one_call"], 2) == 0.33
    assert round(r["within_user_cv_calls"]["median"], 2) == 1.58
    assert round(r["within_user_cv_total"]["median"], 2) == 1.77
    assert round(r["history_median_task_error"]["total"]["median"], 2) == 0.68
    assert round(r["history_median_task_error"]["calls"]["median"], 2) == 0.60
    assert round(r["cache_read_share_of_total"], 3) == 0.967 and round(r["output_share_of_total"], 4) == 0.0035


def test_nothing_private(r):
    text = P.read_text()
    for pat in (r"/home/", r"/root/", r"/tmp/", r"\bsession_[A-Za-z0-9]{6,}", r"@[A-Za-z0-9.-]+\.(com|org|net)\b"):
        assert not re.search(pat, text), pat
    # aggregates only: no per-user or per-session keys
    assert not any(k in r for k in ("users", "sessions", "user_ids", "session_ids"))
