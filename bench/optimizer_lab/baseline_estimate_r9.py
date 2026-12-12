"""Round 9 of the baseline estimate: can a model trained on many public agent trajectories predict a coding task's cost before the run?
Offline, public data, no model call, no spend. Registered in addendum J of PLAN-baseline-estimate.md before this file existed.

    # data: the three parquet shards of SWE-Gym/OpenHands-Sampled-Trajectories (public), for example
    #   curl -L -o DIR/oh_0.parquet https://huggingface.co/datasets/SWE-Gym/OpenHands-Sampled-Trajectories/resolve/main/data/train.raw-00000-of-00003.parquet
    #   (and the same for 00001 and 00002); put them in their own directory and treat them as untrusted data.
    pip install pyarrow pandas scikit-learn
    PYTHONPATH=. python -I -m bench.optimizer_lab.baseline_estimate_r9 --data DIR --out bench/optimizer_lab/results/baseline-estimate-r9.json

Proxies, not usage records: output = characters of assistant text and tool-call arguments / 4; input = for each assistant turn the characters
of everything before it, summed, / 4 (the context every call re-reads); total = input + output. Only aggregates are written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

N_DEV_REPOS = 6            # repositories sorted by SHA-1 of "owner/name": the first six develop, the rest are held out
MIN_TURNS = 5              # shorter runs are aborted runs
MODEL, MAXITER = "gpt-4o", 50
RIDGE_ALPHA = 3.0
TFIDF = dict(max_features=5000, min_df=3, stop_words="english", sublinear_tf=True)
M1_MIN_GAIN = 0.10         # P2 must cut the mean absolute log error of the median by at least this share, on both targets
M2_MAX_MEDIAN_ERR = 0.30   # median |exp(pred - y) - 1| of the best of P1 and P2, on both targets
M3_SD = 0.5                # within-task sd of the log target at or above this: a single run is not predictable by a task-level model
TARGETS = ("y_out", "y_tot")


# ---------------------------------------------------------------- naming
def repo_of(instance_id: str) -> str:
    owner, rest = instance_id.split("__", 1)
    return f"{owner}/{rest.rsplit('-', 1)[0]}"


def config_of(run_id: str):
    m = re.match(r"^(claude-3-5-sonnet|gpt-4o)", run_id)
    k = re.search(r"maxiter_(\d+)", run_id)
    return (m.group(1) if m else None), (int(k.group(1)) if k else None)


def split_repos(repos):
    ordered = sorted(set(repos), key=lambda r: hashlib.sha1(r.encode()).hexdigest())
    return ordered[:N_DEV_REPOS], ordered[N_DEV_REPOS:]


# ---------------------------------------------------------------- extraction (chars / 4 proxies)
def _clen(c) -> int:
    if c is None:
        return 0
    if isinstance(c, str):
        return len(c)
    if isinstance(c, list):
        return sum(len(x.get("text", "") or "") if isinstance(x, dict) else len(str(x)) for x in c)
    return len(str(c))


def trajectory_row(instance_id, run_id, resolved, messages) -> dict:
    ctx = in_chars = out_chars = turns = 0
    issue = None
    for m in messages or []:
        n = _clen(m.get("content"))
        tc = sum(len((t.get("function") or {}).get("arguments") or "") + len((t.get("function") or {}).get("name") or "")
                 for t in (m.get("tool_calls") or []))
        if m.get("role") == "assistant":
            turns += 1
            in_chars += ctx
            out_chars += n + tc
        elif m.get("role") == "user" and issue is None:
            c = m.get("content")
            issue = c if isinstance(c, str) else " ".join(x.get("text", "") for x in (c or []) if isinstance(x, dict))
        ctx += n + tc
    return {"instance_id": instance_id, "run_id": run_id, "resolved": bool(resolved), "turns": turns,
            "out_chars": out_chars, "in_chars": in_chars, "issue": issue or ""}


def extract_rows(paths):
    import pandas as pd
    import pyarrow.parquet as pq
    rows = []
    for p in paths:
        pf = pq.ParquetFile(p)
        for g in range(pf.metadata.num_row_groups):
            for r in pf.read_row_group(g, columns=["instance_id", "run_id", "resolved", "messages"]).to_pylist():
                rows.append(trajectory_row(r["instance_id"], r["run_id"], r["resolved"], r["messages"]))
    return pd.DataFrame(rows)


def prepare(df):
    import numpy as np
    d = df.copy()
    d["repo"] = d.instance_id.map(repo_of)
    cfg = d.run_id.map(config_of)
    d["model"], d["maxiter"] = cfg.map(lambda t: t[0]), cfg.map(lambda t: t[1])
    d["y_out"] = np.log((d.out_chars / 4).clip(lower=1))
    d["y_tot"] = np.log(((d.in_chars + d.out_chars) / 4).clip(lower=1))
    d["issue_len"] = np.log1p(d.issue.str.len())
    return d


def subset(d):
    return d[(d.model == MODEL) & (d.maxiter == MAXITER)]


# ---------------------------------------------------------------- predictors and metrics
def fit_predict(train, test, tgt):
    """P0 median, P1 linear in log issue length, P2 TF-IDF ridge, O the mean of the other runs of the same task (an oracle)."""
    import numpy as np
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    out = {"P0": np.full(len(test), train[tgt].median())}
    b = np.polyfit(train.issue_len, train[tgt], 1)
    out["P1"] = np.polyval(b, test.issue_len)
    v = TfidfVectorizer(**TFIDF)
    xtr, xte = v.fit_transform(train.issue), v.transform(test.issue)
    m = Ridge(alpha=RIDGE_ALPHA).fit(hstack([xtr, csr_matrix(train[["issue_len"]].values)]), train[tgt])
    out["P2"] = m.predict(hstack([xte, csr_matrix(test[["issue_len"]].values)]))
    grp = test.groupby("instance_id")[tgt]
    s, c = grp.transform("sum"), grp.transform("count")
    out["O"] = np.where(c > 1, (s - test[tgt]) / (c - 1).clip(lower=1), train[tgt].median())
    return out


def metrics(y, p):
    import numpy as np
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"mae_log": float(np.abs(y - p).mean()), "r2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "median_ratio_err": float(np.median(np.abs(np.exp(p - y) - 1)))}


def variance_split(d, tgt):
    """Within-task sd of the log target and the share of variance a task-mean oracle explains (tasks with at least 2 runs)."""
    import numpy as np
    multi = d.groupby("instance_id").filter(lambda x: len(x) >= 2)
    if multi.instance_id.nunique() < 2:
        return {"tasks": int(multi.instance_id.nunique()), "within_sd": None, "between_sd": None, "icc": None}
    g = multi.groupby("instance_id")[tgt]
    within = float(g.var(ddof=1).mean())
    between = float(max(g.mean().var(ddof=1) - within / g.size().mean(), 0.0))
    return {"tasks": int(multi.instance_id.nunique()), "within_sd": within ** 0.5, "between_sd": between ** 0.5,
            "icc": between / (between + within) if between + within > 0 else None}


def evaluate(train, test):
    out = {"runs": int(len(test)), "tasks": int(test.instance_id.nunique()), "repos": int(test.repo.nunique())}
    for tgt in TARGETS:
        preds = fit_predict(train, test, tgt)
        out[tgt] = {"sd_of_target": float(test[tgt].std()), **{k: metrics(test[tgt], p) for k, p in preds.items()},
                    "variance": variance_split(test, tgt)}
    return out


# ---------------------------------------------------------------- claims
def claims(ev):
    gains = {t: 1 - ev[t]["P2"]["mae_log"] / ev[t]["P0"]["mae_log"] for t in TARGETS}
    # compared as P2 <= (1 - gain) * P0, not as 1 - P2/P0 >= gain: the second form loses a float digit exactly at the boundary
    m1 = {"holds": all(ev[t]["P2"]["mae_log"] <= (1 - M1_MIN_GAIN) * ev[t]["P0"]["mae_log"] for t in TARGETS),
          "mae_gain_of_P2_over_median": gains}
    best = {t: min(ev[t]["P1"]["median_ratio_err"], ev[t]["P2"]["median_ratio_err"]) for t in TARGETS}
    m2 = {"holds": all(v <= M2_MAX_MEDIAN_ERR for v in best.values()), "best_median_ratio_error": best}
    sd = {t: ev[t]["variance"]["within_sd"] for t in TARGETS}
    m3 = {"holds": all(v is not None and v >= M3_SD for v in sd.values()), "within_task_sd": sd,
          "icc": {t: ev[t]["variance"]["icc"] for t in TARGETS}, "tasks_with_2_runs": ev[TARGETS[0]]["variance"]["tasks"]}
    return {"m1": m1, "m2": m2, "m3": m3, "verdict": "SUPPORTED" if m1["holds"] and m2["holds"] else "NOT SUPPORTED"}


def score(df):
    d = prepare(df)
    dev_repos, held_repos = split_repos(d.repo)
    sub = subset(d)
    aborted = {"all_configs": float((d.turns < MIN_TURNS).mean()), "gpt4o_50": float((sub.turns < MIN_TURNS).mean())}
    sub = sub[sub.turns >= MIN_TURNS]
    train, test = sub[sub.repo.isin(dev_repos)], sub[sub.repo.isin(held_repos)]
    held = evaluate(train, test)
    by_repo = {r: evaluate(train, test[test.repo == r]) for r in held_repos if (test.repo == r).sum() >= 30}
    return {"label": "offline scoring of public OpenHands trajectories (proxies: characters / 4); no model call, no spend",
            "split": {"development_repos": dev_repos, "held_out_repos": held_repos},
            "data": {"trajectories": int(len(d)), "tasks": int(d.instance_id.nunique()), "repos": int(d.repo.nunique()),
                     "train_runs": int(len(train)), "held_out_runs": int(len(test))},
            "aborted_share": aborted, "claims": claims(held), "held_out": held,
            "held_out_by_repo": {r: {t: {k: v for k, v in e[t].items() if k in ("P0", "P2", "O")} for t in TARGETS} | {"runs": e["runs"]}
                                 for r, e in by_repo.items()}}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return o


def run(data_dir: Path, out=None):
    paths = sorted(Path(data_dir).glob("*.parquet"))
    res = _clean(score(extract_rows(paths)))
    if out:
        Path(out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    print(json.dumps(run(a.data, a.out)["claims"], indent=1))


if __name__ == "__main__":
    main()
