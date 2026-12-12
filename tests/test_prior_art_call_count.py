"""The call-count prior-art result: structure of every source row, the ratio table recomputed from its inputs and from this
study's stored results, nothing private, and the claims in the note."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1] / "bench" / "optimizer_lab"
RES = LAB / "results"
RESULT = RES / "prior-art-call-count.json"
REPORT = LAB / "PRIOR-ART-agent-call-count.md"

KINDS = {
    "content-ratio", "reprice", "replay", "holdout", "learned-baseline",
    "paired-benchmark", "llm-judge", "label", "dataset", "observational",
}
FIELDS = (
    "id", "name", "url", "kind", "baseline", "measured_or_modelled", "arbitrary_real_work",
    "validated_against_paired_runs", "quote", "calls_finding", "read_on",
)


@pytest.fixture(scope="module")
def res():
    return json.loads(RESULT.read_text())


def test_every_row_is_complete_and_public(res):
    ids, urls = set(), set()
    for row in res["rows"]:
        for f in FIELDS:
            assert isinstance(row.get(f), str) and row[f].strip(), (row.get("id"), f)
        assert row["kind"] in KINDS
        assert re.match(r"^https://[a-z0-9.-]+/\S+$", row["url"]), row["url"]
        assert row["read_on"] == res["read_on"] == "2026-12-11"
        ids.add(row["id"])
        urls.add(row["url"])
    assert len(ids) == len(urls) == len(res["rows"]) == res["n_sources"] == 13
    assert set(res["kinds"]) == {r["kind"] for r in res["rows"]}


def test_ratio_entries_follow_from_their_inputs(res):
    ids = {r["id"] for r in res["rows"]}
    r17 = {r["id"] for r in json.loads((RES / "prior-art-r17.json").read_text())["rows"]}
    seen = set()
    for e in res["call_ratios"]:
        assert e["id"] not in seen
        seen.add(e["id"])
        assert e["kind"] in {"session", "policy", "harness"}
        src = e["source"]
        if src.startswith("study:"):
            assert (RES / src.split(":", 1)[1]).exists(), src
        elif src.startswith("prior-art-r17:"):
            assert src.split(":", 1)[1] in r17, src
        else:
            assert src in ids, src
        lo, hi = e["ratio_low"], e["ratio_high"]
        assert lo is not None and 0 < lo <= hi
        if e["calls_treated"] is not None:
            assert lo == hi == pytest.approx(e["calls_treated"] / e["calls_baseline"], abs=1e-3), e["id"]


def test_study_ratios_are_those_of_the_stored_results(res):
    by = {e["id"]: e["ratio_low"] for e in res["call_ratios"]}
    r14 = json.loads((RES / "baseline-estimate-r14.json").read_text())["call_ratio"]
    assert by["study-arsentev-later"] == pytest.approx(r14["arsentev"]["pooled"], abs=1e-3)
    assert by["study-mpeker-later"] == pytest.approx(r14["mpeker"]["ratio"], abs=1e-3)
    assert by["study-kenseii-later"] == pytest.approx(r14["kenseii"]["ratio"], abs=1e-3)
    for rnd, key in ((15, "study-r15"), (16, "study-r16"), (20, "study-r20")):
        d = json.loads((RES / f"baseline-estimate-r{rnd}.json").read_text())
        assert by[key] == pytest.approx(d["descriptive"]["call_ratio"]["pooled"]["ratio"], abs=1e-3), key
    r18 = json.loads((RES / "baseline-estimate-r18.json").read_text())
    assert r18["primary"]["S1"]["total"]["median"] == pytest.approx(0.195, abs=5e-4)


def test_the_answer_is_not_overstated(res):
    a = res["answer"]
    assert a["per_session_no_tool_call_count_estimator_found"] is False
    assert len(a["what_was_not_found"]) == 3
    assert a["closest_method"] in {r["id"] for r in res["rows"]}
    # the data decides what the note says about the ratio: it is not a constant, and round 20 is the only session ratio above 1
    sess = {e["id"]: e["ratio_low"] for e in res["call_ratios"] if e["kind"] == "session"}
    assert max(sess.values()) == sess["study-r20"] > 1.0
    assert sorted(v for k, v in sess.items() if k != "study-r20")[-1] < 0.92
    assert min(sess.values()) < 0.5
    pol = [e["ratio_high"] for e in res["call_ratios"] if e["kind"] == "policy"]
    assert min(e["ratio_low"] for e in res["call_ratios"] if e["kind"] == "policy") < 0.7 and max(pol) > 1.2


def test_the_note_matches_the_file(res):
    text = REPORT.read_text()
    for r in res["rows"]:
        assert r["id"] in text, r["id"]
    by = {
        e["id"]: (e["calls_treated"] / e["calls_baseline"] if e["calls_treated"] is not None else e["ratio_low"])
        for e in res["call_ratios"]
    }
    for key in ("noreset-opus", "noreset-gpt", "noreset-deepseek", "arsentev-run", "codeunlimited-run",
                "study-mpeker-later", "study-kenseii-later", "study-r15", "study-r16", "study-r20",
                "physical-eager-loc", "physical-compact-loc", "bai-opus5", "bai-kimi"):
        assert f"{by[key]:.2f}" in text, key
    assert "13 sources, 25 call-ratio entries" in text
    assert res["n_sources"] == 13 and len(res["call_ratios"]) == 25


def test_no_private_detail_anywhere(res):
    text = RESULT.read_text() + REPORT.read_text()
    for pat in (
        r"/home/", r"/root/", r"/tmp/", r"\bsession_[A-Za-z0-9]{6,}", r"@[A-Za-z0-9.-]+\.(com|org|net)\b",
        r"CARPOOL_", r"sk-[A-Za-z0-9]{10,}",
    ):
        assert not re.search(pat, text, flags=re.I), pat
    for q in res["queries"]:
        assert not re.search(r"carpool|nmayp|optimizer_lab", q, flags=re.I), q
    assert not re.search(r"carpool|nmayp", res["queries_note"], flags=re.I)
