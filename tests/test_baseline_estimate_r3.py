"""Round 3 of the baseline estimate (addendum D of PLAN-baseline-estimate.md): the 24 fresh fixture tasks, the loader, the claim gates by hand,
and the scoring pipeline on synthetic runs (no live run is needed for any test here)."""
import json
import math
import random
import shutil
from pathlib import Path

import pytest

from bench.optimizer_lab import baseline_estimate as be
from bench.optimizer_lab import baseline_estimate_r2 as r2
from bench.optimizer_lab import baseline_estimate_r3 as r3
from bench.optimizer_lab.fixtures import make_confirm3 as mk

FIXTURES = Path(be.FIXTURES)


def synthetic_rows(n_groups, seed=3, accepted=True):
    rng = random.Random(seed)
    rows = []
    for g in range(n_groups):
        task = f"synth{g:02d}_r3"
        scale = math.exp(rng.gauss(0, 0.35))
        for label in r3.LABELS:
            arm = label.rstrip("0123456789")
            k = 0.78 if arm == "low" else 1.0
            calls = max(3, round(4 * scale * k * math.exp(rng.gauss(0, 0.15))))
            out = int(900 * scale * k * math.exp(rng.gauss(0, 0.2)))
            u = int(4500 * scale * math.exp(rng.gauss(0, 0.1)) + out)
            rows.append({"task": task, "arm": arm, "label": label, "accepted": accepted, "tests": "30 passed", "continues": 0,
                         "fixed_write": 65000, "models": ["synthetic-model"], "calls": calls, "input": 5, "cache_write": u - out - 5,
                         "cache_read": int(66000 * calls * math.exp(rng.gauss(0, 0.05))), "output": out, "thinking": 0, "U": u})
    return rows


# ----------------------------------------------------------------------------- the fixtures

def test_the_committed_fixture_is_what_the_generator_writes(tmp_path):
    out = tmp_path / "confirm3"
    mk.build(out)
    committed = FIXTURES / "confirm3"
    names = sorted(p.relative_to(committed).as_posix() for p in committed.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    assert names == sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for name in names:
        assert (committed / name).read_bytes() == (out / name).read_bytes(), name


def test_every_new_task_fails_as_built_and_passes_with_the_correct_function(tmp_path):
    out = tmp_path / "confirm3"
    mk.build(out)
    rows = mk.check(out)
    assert len(rows) == 24
    assert all(250 <= lines <= 300 for _, lines, *_ in rows)


def test_the_new_functions_do_not_appear_in_any_saved_task():
    new = json.loads((FIXTURES / "confirm3" / "tasks.json").read_text())
    assert len(new) == 24 and all(t.endswith("_r3") for t in new)
    functions = {v["function"] for v in new.values()}
    assert len(functions) == 24
    old_names, old_functions = set(), set()
    for d in FIXTURES.iterdir():
        if d.is_dir() and d.name != "confirm3" and (d / "tasks.json").exists():
            for name, spec in json.loads((d / "tasks.json").read_text()).items():
                old_names.add(name)
                old_functions |= set([spec["function"]] if "function" in spec else spec.get("functions", []))
    assert not (set(new) & old_names)
    assert not (functions & old_functions)
    runs = {r["group"] for r in be.load_runs()}
    assert not (set(new) & runs)


def test_issue_texts_name_the_module_size():
    for name, spec in json.loads((FIXTURES / "confirm3" / "tasks.json").read_text()).items():
        assert "which has" in spec["issue"] and spec["issue"].endswith("lines)")


# ----------------------------------------------------------------------------- the loader

def test_loader_maps_arms_to_roles_and_drops_incomplete_groups():
    rows = synthetic_rows(3)
    rows = [r for r in rows if not (r["task"] == "synth02_r3" and r["label"] == "default2")]   # one group has only 2 default runs
    runs, info = r3.load_fresh(rows)
    assert info == {"groups": 2, "incomplete_groups": ["synth02_r3"]}
    assert {r["role"] for r in runs} == {"base", "cand", "null"}
    assert all(r["set"] == r3.SET for r in runs)
    one = next(r for r in runs if r["group"] == "synth00_r3" and r["role"] == "null")
    src = next(r for r in rows if r["task"] == "synth00_r3" and r["arm"] == "repeat")
    assert one["total"] == src["U"] + src["cache_read"] and one["output"] == src["output"] and one["calls"] == src["calls"]
    assert one["usd"] == pytest.approx(4e-6 * (1.25 * (src["U"] - src["output"]) + 0.05 * src["cache_read"] + 5 * src["output"]))
    assert one["engaged"] is False and all(r["engaged"] for r in runs if r["role"] == "cand")


def test_accepted_only_keeps_groups_with_three_accepted_default_runs():
    rows = synthetic_rows(2)
    rows[0]["accepted"] = False                       # a default run of the first group did not pass
    runs, info = r3.load_fresh(rows, accepted_only=True)
    assert info["groups"] == 1 and info["incomplete_groups"] == ["synth00_r3"]


def test_arm_of_label():
    assert [r3.arm_of(x) for x in r3.LABELS] == ["default", "default", "default", "repeat", "low", "low"]


# ----------------------------------------------------------------------------- the claim gates, by hand

def pooled(**kw):
    base = {"coverage": 0.9, "savings_err_mean_abs_pts": 8.0, "savings_width_median_pts": 30.0, "wrong_sign_rate": 0.05,
            "wrong_sign_cases": 20, "abstain_rate": 0.0}
    return base | kw


U = {"false_savings_rate": 0.0, "null_cases_with_interval": 24}
SIG = {"bh_significant": True, "mean_diff": -3.0}


def test_claim_r_is_replicated_when_every_gate_holds():
    c = r3.claim_r("usd", pooled(), U, 25.0, SIG, 24)
    assert c["verdict"] == "REPLICATED" and all(c["gates"].values())


def test_claim_r_is_a_candidate_without_the_bh_condition():
    assert r3.claim_r("usd", pooled(), U, 25.0, {"bh_significant": False, "mean_diff": -3.0}, 24)["verdict"] == "CANDIDATE"
    assert r3.claim_r("usd", pooled(), U, 25.0, {"bh_significant": True, "mean_diff": 1.0}, 24)["verdict"] == "CANDIDATE"


@pytest.mark.parametrize("change,gate", [
    ({"coverage": 0.84}, "R1_coverage"), ({"savings_err_mean_abs_pts": 10.5}, "R2_savings_error"),
    ({"savings_width_median_pts": 37.6}, "R3_width_vs_oracle"), ({"wrong_sign_rate": 0.11}, "R5_direction"),
    ({"abstain_rate": 0.51}, "R6_abstain")])
def test_claim_r_fails_on_each_single_gate(change, gate):
    c = r3.claim_r("usd", pooled(**change), U, 25.0, SIG, 24)
    assert c["verdict"] == "NOT REPLICATED" and not c["gates"][gate]


def test_claim_r_limits_differ_by_quantity_and_the_width_limit_is_relative():
    assert r3.claim_r("total", pooled(savings_err_mean_abs_pts=12.9), U, 25.0, SIG, 24)["gates"]["R2_savings_error"]
    assert not r3.claim_r("total", pooled(savings_err_mean_abs_pts=13.1), U, 25.0, SIG, 24)["gates"]["R2_savings_error"]
    assert r3.claim_r("usd", pooled(savings_width_median_pts=37.5), U, 25.0, SIG, 24)["gates"]["R3_width_vs_oracle"]
    assert not r3.claim_r("usd", pooled(savings_width_median_pts=37.5), U, 24.0, SIG, 24)["gates"]["R3_width_vs_oracle"]


def test_claim_r_false_savings_gate_reads_the_ungated_model():
    c = r3.claim_r("usd", pooled(), {"false_savings_rate": 0.10, "null_cases_with_interval": 24}, 25.0, SIG, 24)
    assert not c["gates"]["R4_false_savings_E6u"] and c["verdict"] == "NOT REPLICATED"


def test_claim_r_is_inconclusive_with_too_few_groups_or_cases():
    assert r3.claim_r("usd", pooled(), U, 25.0, SIG, 19)["verdict"] == "INCONCLUSIVE"
    assert r3.claim_r("usd", pooled(wrong_sign_cases=9), U, 25.0, SIG, 24)["verdict"] == "INCONCLUSIVE"
    assert r3.claim_r("usd", pooled(), {"false_savings_rate": 0.0, "null_cases_with_interval": 9}, 25.0, SIG, 24)["verdict"] == "INCONCLUSIVE"


def test_floor_gate_with_one_set_needs_eight_groups_and_is_called_confirmed():
    def case(i, s_true, s_lo, null=False):
        return {"q": "usd", "set": "S", "group": f"g{i}", "null": null, "abstain": False, "s_true": s_true, "s_lo": s_lo}
    rows = [case(i, 0.30, 0.08) for i in range(10)] + [case(i, 0.0, -0.1, null=True) for i in range(12)]
    out = r2.floor_eval(rows, rows, 24, min_sets=1, label="FLOOR-CONFIRMED")
    assert out["verdict"] == "FLOOR-CONFIRMED" and all(out["gates"].values())
    assert r2.floor_eval(rows, rows, 24)["verdict"] == "FAIL"                       # round 2's default still wants two sets
    seven = [case(i % 7, 0.30, 0.08) for i in range(10)]                               # ten floors, but in only 7 groups
    assert r2.floor_eval(seven + rows[10:], seven + rows[10:], 24, min_sets=1)["gates"]["F3_informative"] is False


# ----------------------------------------------------------------------------- the pipeline

def test_scoring_runs_end_to_end_on_synthetic_runs_and_scores_only_the_new_groups():
    result = r3.score(synthetic_rows(8))
    assert result["groups"] == 8
    assert result["claim_R_E6"]["usd"]["verdict"] == "INCONCLUSIVE"                 # fewer than 20 groups
    cases = result["metrics"]["E0"]["usd"]["cases"]
    assert cases == 8 * 3                                                            # 2 low runs and 1 repeat per group
    assert result["metrics"]["E0"]["usd"]["groups"] == 8
    assert set(result["acceptance"]) == {"default", "repeat", "low"} and result["acceptance"]["default"]["runs"] == 24
    json.dumps(result)                                                               # serialisable
    assert result["shift"]["fresh"]["runs"] == 24 and result["shift"]["saved_fixture_sets"]["runs"] > 0
    assert "E5o" in result["metrics"]


def test_old_groups_are_never_scored_and_the_old_results_do_not_move():
    r1 = json.loads((be.RES / "baseline-estimate.json").read_text())
    data = r2.Data2(be.load_runs() + r3.load_fresh(synthetic_rows(3))[0], be.task_features())
    rows = be.cases(data, "E0", only_sets={r3.SET})
    assert {x["set"] for x in rows} == {r3.SET}
    full = be.cases(r2.Data2(be.load_runs(), be.task_features()), "E0")
    assert be.summarize(full, "usd")["savings_err_mean_abs_pts"] == pytest.approx(r1["metrics"]["E0"]["usd"]["pooled"]["savings_err_mean_abs_pts"])


def test_the_result_of_a_synthetic_run_holds_no_private_text(tmp_path):
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps({"per_run": synthetic_rows(4)}))
    out = tmp_path / "out.json"
    r3.run(runs, out)
    text = out.read_text() + runs.read_text()
    for needle in ("/home/", "/Users/", "/tmp/", "sk-", "session_id", "prompt", "reply", "transcript"):
        assert needle not in text


def test_committed_round_three_files_hold_no_private_text_when_present():
    for name in ("baseline-estimate-r3-runs.json", "baseline-estimate-r3.json"):
        path = be.RES / name
        if not path.exists():
            pytest.skip("round-3 result not generated yet")
        text = path.read_text()
        for needle in ("/home/", "/Users/", "/tmp/", "sk-", "session_id", "prompt", "reply", "transcript"):
            assert needle not in text, (name, needle)
