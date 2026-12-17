"""Validate and score paired Claude Code queues from aggregate JSON."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from carpool.session import label

FORMAT = "carpool-claude-pilot/1"
ARMS = ("fresh", "shared", "repeat", "balanced", "trim", "cache", "relay", "caveman", "rtk")
MATCH = ("revision", "model", "effort", "permissions", "client", "cache", "schedule", "rubric")
COUNTS = ("calls", "retries", "resends", "input", "cache_read", "cache_write", "output")
# Each block is a queue. Split the repair, refactor and test blocks from the documentation queue.
PROJECTS = ("click", "requests", "lodash", "semver")
BLOCKS = (("repair", 1), ("refactor", 1), ("tests", 2), ("docs", 2))


def template(baseline="shared", candidate="balanced"):
    blocks = []
    for project in PROJECTS:
        for family, n in BLOCKS:
            block = {"id": f"{project}-{family}", "family": family}
            for arm in (baseline, candidate):
                block[arm] = {**dict.fromkeys(MATCH + COUNTS + ("usd", "seconds")),
                              "checks": {f"{family}-{i + 1}": None for i in range(n)}}
            blocks.append(block)
    return {"format": FORMAT, "synthetic": False, "baseline": baseline, "candidate": candidate,
            "versions": {baseline: None, candidate: None}, "blocks": blocks}


def fixture():
    """Invented counts to exercise the scorer, including a failed check and a more expensive family."""
    data = template("shared", "repeat")
    data.update(synthetic=True, versions={"shared": "fixture-a", "repeat": "fixture-b"})
    for i, block in enumerate(data["blocks"]):
        for arm in data["versions"]:
            run = block[arm]
            run.update(dict.fromkeys(MATCH, "fixture"))
            run.update(calls=3, retries=0, resends=0, input=200, cache_read=500, cache_write=80, output=30,
                       usd=0.1 if arm == "shared" else 0.13 if block["family"] == "docs" else 0.095,
                       seconds=10 + i)
            run["checks"] = dict.fromkeys(run["checks"], True)
    data["blocks"][0]["repeat"]["checks"]["repair-1"] = False
    return data


def _validate(data):
    if not (isinstance(data, dict) and data.get("format") == FORMAT and type(data.get("synthetic")) is bool
            and isinstance(data.get("blocks"), list) and data["blocks"] and isinstance(data.get("versions"), dict)):
        raise ValueError("expected a paired pilot file with blocks")
    arms = (data.get("baseline"), data.get("candidate"))
    if arms[0] == arms[1] or any(a not in ARMS for a in arms):
        raise ValueError("choose two distinct arms")
    for a in arms:
        label(data["versions"].get(a))
    seen = set()
    for block in data["blocks"]:
        if not isinstance(block, dict) or set(block) != {"id", "family", *arms}:
            raise ValueError("each block needs an ID, family and both arms")
        key = label(block["id"])
        label(block["family"])
        if key in seen:
            raise ValueError("duplicate block ID")
        seen.add(key)
        for arm in arms:
            r = block[arm]
            if not isinstance(r, dict) or set(r) != {*MATCH, *COUNTS, "seconds", "usd", "checks"}:
                raise ValueError(f"{key} must include all fields, including failed attempts")
            for name in MATCH:
                label(r[name])
                if r[name] != block[arms[0]][name]:
                    raise ValueError(f"{key} differs in {name}")
            if any(type(r[k]) is not int or not 0 <= r[k] < 10**14 for k in COUNTS):
                raise ValueError(f"{key} has invalid usage")
            for name in ("usd", "seconds"):
                if type(r[name]) not in (int, float) or not 0 <= r[name] < 1e12:
                    raise ValueError(f"{key} has missing or invalid {name}")
            if not isinstance(r["checks"], dict) or not r["checks"]:
                raise ValueError("provide a pass or fail for every task")
            for task, result in r["checks"].items():
                label(task)
                if type(result) is not bool:
                    raise ValueError("task decisions must be true or false")
        if block[arms[0]]["checks"].keys() != block[arms[1]]["checks"].keys():
            raise ValueError("different tasks or checks")
    return arms


def _arm(blocks, arm):
    runs = [b[arm] for b in blocks]
    totals = {k: sum(r[k] for r in runs) for k in (*COUNTS, "usd", "seconds")}
    accepted = sum(sum(r["checks"].values()) for r in runs)
    n = sum(len(r["checks"]) for r in runs)
    uncached = totals["input"] + totals["output"] + totals["cache_write"]
    return dict(totals, tasks=n, accepted=accepted, pass_rate=accepted / n,
                usd_per_accepted=totals["usd"] / accepted if accepted else None,
                uncached_plus_output_per_accepted=uncached / accepted if accepted else None)


def _cost_change(blocks, a, b):
    def per(arm):
        accepted = sum(sum(x[arm]["checks"].values()) for x in blocks)
        return sum(x[arm]["usd"] for x in blocks) / accepted if accepted else None
    left, right = per(a), per(b)
    return 100 * (1 - right / left) if left and right is not None else None


def _compare(blocks, a, b):
    changes = {"regressions": [], "improvements": []}
    for x in blocks:
        for task, before in x[a]["checks"].items():
            if before != x[b]["checks"][task]:
                changes["regressions" if before else "improvements"].append([x["id"], task])
    interval = None
    if len(blocks) >= 10:
        rng = random.Random(0)
        reps = [_cost_change(rng.choices(blocks, k=len(blocks)), a, b) for _ in range(2000)]
        if None not in reps:
            reps.sort()
            interval = [reps[49], reps[1950]]
    return {"queues": len(blocks), a: _arm(blocks, a), b: _arm(blocks, b), **changes,
            "usd_per_accepted_savings_pct": _cost_change(blocks, a, b),
            "exploratory_paired_95_pct": interval,
            "more_expensive": [x["id"] for x in blocks if x[b]["usd"] > x[a]["usd"]],
            "slower": [x["id"] for x in blocks if x[b]["seconds"] > x[a]["seconds"]]}


def score(data):
    a, b = _validate(data)
    blocks = data["blocks"]
    return {"synthetic": data["synthetic"], "baseline": a, "candidate": b,
            "versions": {k: data["versions"][k] for k in (a, b)},
            "decision": "fixture only" if data["synthetic"] else "inconclusive pilot",
            "overall": _compare(blocks, a, b),
            "families": {f: _compare([x for x in blocks if x["family"] == f], a, b)
                         for f in sorted({x["family"] for x in blocks})}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", action="store_true", help="score synthetic inputs")
    source.add_argument("--template", action="store_true", help="emit an unfilled 24-task design")
    source.add_argument("--score", type=Path, help="score paired aggregate JSON")
    parser.add_argument("--baseline", choices=ARMS, default="shared")
    parser.add_argument("--candidate", choices=ARMS, default="balanced")
    args = parser.parse_args()
    try:
        if args.template:
            if args.baseline == args.candidate:
                parser.error("choose two distinct arms")
            result = template(args.baseline, args.candidate)
        else:
            result = score(fixture() if args.fixture else json.loads(args.score.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
