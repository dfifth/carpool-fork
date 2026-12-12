"""Round 9, post-hoc diagnostic (not gated): the A/A null on real coding tasks. Two runs of the same task, no treatment: how far apart are
the totals of k tasks, and how often does the second look at least 15% cheaper? This is the floor under any one-run-against-one-run
comparison of the same work (an A/B with one run each), measured on the held-out repositories of baseline_estimate_r9 (same subset and filters).

    PYTHONPATH=. python -I -m bench.optimizer_lab.baseline_estimate_r9_aa --data DIR --out bench/optimizer_lab/results/baseline-estimate-r9-aa.json

Proxies, not usage records (characters / 4, one agent harness, gpt-4o). Only aggregates are written.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from bench.optimizer_lab import baseline_estimate_r9 as r9

KS = (1, 3, 6, 12)
DRAWS = 5000
SEED = 9
LOOK = 0.85                # "looks 15% cheaper"
LOOK2 = 0.70               # "looks 30% cheaper"


def pairs_of(d, seed=SEED):
    """One pair (A, B) of distinct runs for each task with at least two runs; tokens = exp(log proxy)."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    rows = []
    for iid, g in d.groupby("instance_id", sort=True):
        if len(g) < 2:
            continue
        i, j = rng.choice(len(g), size=2, replace=False)
        a, b = g.iloc[i], g.iloc[j]
        rows.append({"instance_id": iid, "repo": a.repo, "a_out": float(np.exp(a.y_out)), "b_out": float(np.exp(b.y_out)),
                     "a_tot": float(np.exp(a.y_tot)), "b_tot": float(np.exp(b.y_tot))})
    return pd.DataFrame(rows, columns=["instance_id", "repo", "a_out", "b_out", "a_tot", "b_tot"])


def config_of_run(run_id):
    """The sampling configuration in a run identifier ("t0" or "t1" in the SWE-Gym runs), or None."""
    m = re.search(r"-(t\d)-run", run_id)
    return m.group(1) if m else None


def config_effect(sub):
    """Mean log difference (t1 - t0) between the two configurations over tasks that have both, per target; added after the first run
    of this script, because the paired runs of one task are mostly one of each configuration."""
    cfg = sub.run_id.map(config_of_run)
    out = {}
    for tgt in r9.TARGETS:
        w = sub.assign(cfg=cfg).pivot_table(index="instance_id", columns="cfg", values=tgt, aggfunc="mean")
        if not {"t0", "t1"} <= set(w.columns):
            out[tgt] = {"tasks": 0, "mean_log_gap": 0.0, "sd_of_gap": None, "within_sd_if_independent": None}
            continue
        w = w[["t0", "t1"]].dropna()
        gap = w["t1"] - w["t0"]
        out[tgt] = {"tasks": int(len(w)), "mean_log_gap": float(gap.mean()) if len(w) else 0.0,
                    "sd_of_gap": float(gap.std()) if len(w) > 1 else None,
                    "within_sd_if_independent": float(gap.std() / 2 ** 0.5) if len(w) > 1 else None}
    return out


def adjust_config(sub, effect):
    """Remove the mean t1 - t0 gap from the t1 runs (descriptive: estimated on the same runs)."""
    a = sub.copy()
    is1 = a.run_id.map(config_of_run) == "t1"
    for tgt in r9.TARGETS:
        a.loc[is1, tgt] = a.loc[is1, tgt] - effect[tgt]["mean_log_gap"]
    return a


def aa_ratios(pairs, k, col, draws=DRAWS, seed=SEED):
    """Ratio of sums A/B over k tasks of one repository, drawn without replacement; repositories weighted by their task count."""
    import numpy as np
    rng = np.random.default_rng(seed + 1000 * k)
    groups = {r: g[[f"a_{col}", f"b_{col}"]].to_numpy() for r, g in pairs.groupby("repo", sort=True) if len(g) >= k}
    if not groups:
        return np.array([])
    names = sorted(groups)
    w = np.array([len(groups[r]) for r in names], float)
    out = np.empty(draws)
    for n in range(draws):
        g = groups[names[rng.choice(len(names), p=w / w.sum())]]
        s = g[rng.choice(len(g), size=k, replace=False)].sum(axis=0)
        out[n] = s[0] / s[1]
    return out


def summarize(ratios):
    import numpy as np
    r = np.asarray(ratios, float)
    if r.size == 0:
        return None
    e = np.abs(r - 1)
    q = np.quantile(r, [0.05, 0.5, 0.95])
    return {"draws": int(r.size), "median_abs_error": float(np.median(e)), "p90_abs_error": float(np.quantile(e, 0.9)),
            "false_saving_15": float((r <= LOOK).mean()), "false_saving_30": float((r <= LOOK2).mean()),
            "ratio_q05": float(q[0]), "ratio_q50": float(q[1]), "ratio_q95": float(q[2])}


def score(df, ks=KS, draws=DRAWS):
    d = r9.prepare(df)
    _, held = r9.split_repos(d.repo)
    sub = r9.subset(d)
    sub = sub[(sub.turns >= r9.MIN_TURNS) & sub.repo.isin(held)]
    pairs = pairs_of(sub)
    res = {"label": "post-hoc A/A on real tasks (not gated): two runs of the same tasks, no treatment; offline, no model call, no spend",
           "data": {"held_out_runs": int(len(sub)), "tasks_with_2_runs": int(len(pairs)), "repos": int(pairs.repo.nunique())},
           "ks": list(ks), "look": LOOK, "look2": LOOK2}
    for col, name in (("out", "output"), ("tot", "total")):
        res[name] = {str(k): summarize(aa_ratios(pairs, k, col, draws)) for k in ks}
    # added after the first run (logged deviation): the same pairs with the configuration gap removed, so only sampling noise is left
    eff = config_effect(sub)
    adj = pairs_of(adjust_config(sub, eff))
    res["configuration_effect"] = eff
    res["setting_adjusted"] = {name: {str(k): summarize(aa_ratios(adj, k, col, draws)) for k in ks}
                               for col, name in (("out", "output"), ("tot", "total"))}
    return res


def run(data_dir: Path, out=None):
    res = r9._clean(score(r9.extract_rows(sorted(Path(data_dir).glob("*.parquet")))))
    if out:
        Path(out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    print(json.dumps(run(a.data, a.out), indent=1)[:3000])


if __name__ == "__main__":
    main()
