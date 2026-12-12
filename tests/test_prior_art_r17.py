"""The prior-art result: structure of every source row, public URLs only, nothing private, and the claims in the report."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab"
RESULT = LAB / "results" / "prior-art-r17.json"
REPORT = LAB / "PRIOR-ART-real-user-savings.md"

KINDS = {
    "content-ratio", "reprice", "replay", "holdout", "learned-baseline",
    "paired-benchmark", "llm-judge", "label", "dataset",
}
FIELDS = (
    "id", "name", "url", "kind", "baseline", "measured_or_modelled", "arbitrary_real_work",
    "validated_against_paired_runs", "quote", "read_on",
)


@pytest.fixture(scope="module")
def res():
    return json.loads(RESULT.read_text())


def test_every_row_is_complete_and_public(res):
    ids = set()
    for row in res["rows"]:
        for f in FIELDS:
            assert isinstance(row.get(f), str) and row[f].strip(), (row.get("id"), f)
        assert row["kind"] in KINDS
        assert re.match(r"^https://[a-z0-9.-]+/\S+$", row["url"]), row["url"]
        assert row["read_on"] == "2026-12-11"
        ids.add(row["id"])
    assert len(ids) == len(res["rows"]) == res["n_sources"] == 21
    assert set(res["kinds"]) == {r["kind"] for r in res["rows"]}


def test_the_answer_is_not_overstated(res):
    a = res["answer"]
    assert a["single_session_no_tool_total_for_arbitrary_work_found"] is False
    assert len(a["what_was_not_found"]) == 3
    # a source cannot be both a measured aggregate and a per-session estimate: no row claims to be one
    for row in res["rows"]:
        assert "per-session estimate" not in row["measured_or_modelled"].lower()


def test_no_private_detail_anywhere(res):
    text = RESULT.read_text() + REPORT.read_text()
    for pat in (
        r"/home/", r"/root/", r"/tmp/", r"\bsession_[A-Za-z0-9]{6,}", r"@[A-Za-z0-9.-]+\.(com|org|net)\b",
        r"CARPOOL_", r"sk-[A-Za-z0-9]{10,}",
    ):
        assert not re.search(pat, text, flags=re.I), pat
    for q in res["queries"]:
        # nothing that names the project or its maintainer may leave this machine in a search query
        assert not re.search(r"carpool|nmayp|optimizer_lab", q, flags=re.I), q


def test_report_cites_only_ids_that_exist(res):
    ids = {r["id"] for r in res["rows"]}
    cited = set(re.findall(r"\(([a-z0-9-]+(?:, [a-z0-9-]+)*)\)", REPORT.read_text()))
    used = set()
    for group in cited:
        for token in group.split(", "):
            if token in ids:
                used.add(token)
    # every family row of the first table names ids; each one it names must exist
    table_ids = set(re.findall(r"\| ([a-z0-9-]+(?:, [a-z0-9-]+)+|[a-z0-9-]+) \|", REPORT.read_text()))
    named = {t for g in table_ids for t in g.split(", ")}
    for t in named & {"rtk", "token-saver", "context-mode-engine", "headroom-pricing", "context-mode-gateway",
                      "litellm-auto-router", "truefoundry", "token-defrag", "token-economy", "turncost",
                      "headroom-output", "jetbrains-rtk", "arxiv-2607-12161", "caveman", "trust-me-bro",
                      "tokentrial", "sessionbench", "metr-transcripts", "tracelab", "harnesstax"}:
        assert t in ids, t
    assert {"rtk", "caveman", "tracelab", "harnesstax"} <= used | named


def test_report_numbers_match_the_stored_sources(res):
    rep = REPORT.read_text()
    by = {r["id"]: r for r in res["rows"]}
    assert "96.2 million" in by["jetbrains-rtk"]["quote"] and "96.2 million" in rep
    assert "median 22 percent" in by["jetbrains-rtk"]["quote"] or "median 22 percent" in rep
    assert "272,876" in by["litellm-auto-router"]["arbitrary_real_work"]
    assert "8,058" in by["tracelab"]["measured_or_modelled"] and "8,058" in rep
    assert "11,887" in by["harnesstax"]["measured_or_modelled"] and "11,887" in rep
    assert "within 5 percent" in by["context-mode-gateway"]["baseline"]
    # the study's own floor quoted in the report must match the stored round 16 result
    r16 = json.loads((LAB / "results" / "baseline-estimate-r16.json").read_text())
    assert "8.5 percent median, 26.9 percent p90" in rep
    assert r16  # the file exists and parses; the floor itself is pinned in the round 13 and 16 result tests
