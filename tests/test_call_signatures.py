"""Call signatures: the categories, the stored file against the stored rows of every batch, and its privacy."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate_r21 as r21
from bench.optimizer_lab import baseline_estimate_r22 as r22
from bench.optimizer_lab import baseline_estimate_r23 as r23
from bench.optimizer_lab import baseline_estimate_r24 as r24
from bench.optimizer_lab import baseline_estimate_r25 as r25
from bench.optimizer_lab import call_signatures as cs

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench/optimizer_lab/results"
FILE = RES / cs.SIGNATURES_FILE
needs = pytest.mark.skipif(not FILE.exists(), reason="signature file not made yet")


def _use(name, **inp):
    return {"type": "tool_use", "name": name, "input": inp}


def test_each_tool_falls_in_its_category():
    assert cs.category(_use("Read")) == "R"
    assert [cs.category(_use(n)) for n in ("Grep", "Glob", "LS")] == ["S", "S", "S"]
    assert [cs.category(_use(n)) for n in ("Edit", "MultiEdit", "Write", "NotebookEdit")] == ["E"] * 4
    assert cs.category(_use("Bash", command="python run_tests.py -x")) == "T"
    assert cs.category(_use("Bash", command="ls -la")) == "B" and cs.category(_use("Bash")) == "B"
    assert cs.category(_use("TodoWrite")) == "O" and cs.category(_use("Task")) == "O"


def test_signature_sorts_categories_inside_a_call_and_marks_text_only_calls():
    calls = [{"blocks": [_use("Glob"), _use("Read"), {"type": "text", "text": "x"}]}, {"blocks": [{"type": "text", "text": "done"}]},
             {"blocks": [_use("Bash", command="python run_tests.py"), _use("Edit")]}, {"blocks": ["not a dict", _use("Task")]}]
    assert cs.signature(calls) == ["RS", ".", "ET", "O"]
    assert cs.signature([]) == []


def test_counts_over_a_signature():
    sig = ["RS", ".", "ET", "O", "RR"]
    assert cs.n_tools(sig) == 7 and cs.count(sig, "R") == 3 and cs.count(sig, "E") == 1 and cs.count(sig, "S") == 1 and cs.count(sig, ".") == 0
    assert cs.edit_test_merged(["R", "ET", "O"]) is True and cs.edit_test_merged(["R", "E", "T", "O"]) is False and cs.edit_test_merged([".", "O"]) is False


def test_merge_joins_per_batch_files(tmp_path):
    a, b, c = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "c.json"
    a.write_text(json.dumps([{"kind": "grouped", "session": "s", "task": "t", "pos": 1, "sig": ["R", "ET", "O"]}]))
    b.write_text(json.dumps([]))
    c.write_text(json.dumps([{"kind": "fresh", "session": None, "task": "t", "pos": None, "label": "x", "sig": ["O"]}]))
    out = cs.merge({"C": c, "A": a, "B": b})
    assert list(out["batches"]) == ["A", "B", "C"] and out["batches"]["A"][0]["sig"] == ["R", "ET", "O"] and out["categories"] == cs.CATEGORIES
    assert out["batches"]["C"][0]["label"] == "x" and "no text" in out["label"]


def test_extract_reads_the_sessions_in_order_and_the_fresh_runs_when_asked(monkeypatch):
    from bench.optimizer_lab import session_tokens as st
    call = lambda *cats: {"blocks": [_use(c) for c in cats]}  # noqa: E731
    parts = {"t1": [call("Glob", "Read"), call("Edit"), {"blocks": []}], "t2": [call("Read"), call("Task")]}
    monkeypatch.setattr(r22, "session_parts", lambda s, label: (["t1", "t2"], parts))
    monkeypatch.setattr(st, "load", lambda path, main_only=True: [call("Read"), call("Edit"), call("Bash")] if not main_only else [])
    runmap = {"sessions": {"sb": {}, "sa": {}}, "fresh": [{"task": "t9", "label": "d0", "transcript": "x"}]}
    rows = cs.extract(runmap, "L")
    assert [(r["kind"], r["session"], r["task"], r["pos"]) for r in rows] == [("grouped", "sa", "t1", 1), ("grouped", "sa", "t2", 2), ("grouped", "sb", "t1", 1), ("grouped", "sb", "t2", 2),
                                                                           ("fresh", None, "t9", None)]
    assert rows[0]["sig"] == ["RS", "E", "."] and rows[1]["sig"] == ["R", "O"] and rows[-1]["sig"] == ["R", "E", "B"] and rows[-1]["label"] == "d0"
    assert [r["kind"] for r in cs.extract(runmap, "L", fresh=False)] == ["grouped"] * 4
    assert [r["kind"] for r in cs.extract({"fresh": runmap["fresh"]}, "L")] == ["fresh"]


@needs
def test_every_stored_grouped_row_has_a_signature_of_its_call_count():
    sigs = cs.load(RES)
    seen = r21.load_batches(RES)
    rows22, rows23, rows24 = r22.load(RES), r23.load(RES), r24.load(RES)
    stored = {"A": seen["A"], "D": seen["D"], "E1": rows22["E1"], "E2": rows22["E2"], "F": rows22["F"], "G1": rows23["G1"], "G2": rows23["G2"], "H": rows23["H"], "L": rows24,
              "r25": r25.load(RES)}
    assert sorted(sigs) == sorted([*stored, "repair"])
    for b, rows in stored.items():
        sg = {(r["session"], r["task"], r["pos"]): len(r["sig"]) for r in sigs[b] if r["kind"] == "grouped"}
        rk = {(r["session"], r["task"], r["pos"]): r["k"] for r in rows if r["kind"] == "grouped"}
        assert sg == rk, b


@needs
def test_the_fresh_signatures_match_the_stored_fresh_runs():
    sigs = cs.load(RES)
    seen = r21.load_batches(RES)
    for b in ("A", "D"):
        assert sorted(len(r["sig"]) for r in sigs[b] if r["kind"] == "fresh") == sorted(r["k"] for r in seen[b] if r["kind"] == "fresh"), b
        assert {(r["task"], r["label"]): len(r["sig"]) for r in sigs[b] if r["kind"] == "fresh"} == {(r["task"], r["label"]): r["k"] for r in seen[b] if r["kind"] == "fresh"}
    fresh25 = {(r["task"], r["label"]): r["k"] for r in r25.load(RES) if r["kind"] == "fresh"}
    assert {(r["task"], r["label"]): len(r["sig"]) for r in sigs["r25"] if r["kind"] == "fresh"} == fresh25 and len(fresh25) == 36
    rep = json.loads((RES / r24.REPAIR_FILE).read_text())["batches"][r24.REPAIR_BATCH]["rows"]
    assert {(r["task"], r["label"]): len(r["sig"]) for r in sigs["repair"]} == {(r["task"], r["label"]): r["k"] for r in rep}


@needs
def test_the_file_holds_categories_only():
    d = json.loads(FILE.read_text())
    assert set(d["categories"]) == set(cs.CATEGORIES)
    chars = {ch for rows in d["batches"].values() for r in rows for s in r["sig"] for ch in s}
    assert chars <= set(cs.CATEGORIES)
    assert all(set(r) <= {"kind", "session", "task", "pos", "label", "sig"} for rows in d["batches"].values() for r in rows)
    assert re.search(r"/home|/tmp|/root|session_[0-9A-Za-z]{6}|agent-[0-9a-f]{8}|transcript", FILE.read_text()) is None
