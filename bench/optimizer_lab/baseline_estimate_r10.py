"""Round 10 of the baseline estimate: do stronger learned models predict a real Claude Code session's cost from the first prompt, on task
categories they never saw? Offline, public data, no model call, no spend. Registered in addendum K of PLAN-baseline-estimate.md before this file existed.

    pip install pandas scikit-learn lightgbm torch transformers
    # data: choucsan/mimo-claude-code-traces-1k (sessions) and crispwisp/wisp-claude-code-sessions (noise), downloaded with huggingface_hub
    PYTHONPATH=. python -m bench.optimizer_lab.baseline_estimate_r10 --data DIR_SESSIONS --noise DIR_WISP --out bench/optimizer_lab/results/baseline-estimate-r10.json

Targets are logs of the transcripts' own usage records (one record set per API message id, the largest value of each field): output tokens,
and total tokens = input + cache creation + cache read + output. The feature source is the first human prompt only. Only aggregates are written.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import warnings
from pathlib import Path

N_DEV = 6                        # categories sorted by SHA-1 of the name: the first six develop, the rest are held out
TARGETS = ("y_out", "y_tot")
GRIDS = {"P2": (1, 3, 10, 30), "P4": (1, 10, 100)}
LEARNED = ("P1", "P2", "P3", "P4", "P5", "P6", "P7")
ENSEMBLE = ("P2", "P3", "P4", "P5")
M1_RATIO = 0.9                   # chosen model's mean absolute log error must be at most this times P0's
M2_MAX_MEDIAN_ERR = 0.30
KNN_K, MLP_SEEDS, EMBED_MODEL, EMBED_LEN = 15, 5, "BAAI/bge-small-en-v1.5", 256
VERBS = ("write", "implement", "fix", "debug", "refactor", "explain", "optimize", "test", "create", "convert")


# ---------------------------------------------------------------- reading transcripts
def _text_of(content):
    """The text of a human prompt, or None when the record is a tool result or has no text."""
    if isinstance(content, str):
        return content if content.strip() else None
    if isinstance(content, list):
        if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            return None
        t = " ".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
        return t if t.strip() else None
    return None


def parse_session(path):
    prompt, by, models, n_prompts = None, {}, collections.Counter(), 0
    with open(path, errors="replace") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                continue
            m = r.get("message") if isinstance(r, dict) and isinstance(r.get("message"), dict) else None
            if m is None:
                continue
            if r.get("type") == "assistant":
                u = m.get("usage")
                if isinstance(u, dict):
                    d = by.setdefault(m.get("id") or r.get("uuid") or f"r{len(by)}", {"o": 0, "i": 0, "cw": 0, "cr": 0})
                    for k, f in (("o", "output_tokens"), ("i", "input_tokens"), ("cw", "cache_creation_input_tokens"), ("cr", "cache_read_input_tokens")):
                        d[k] = max(d[k], u.get(f) or 0)
                if m.get("model"):
                    models[m["model"]] += 1
            elif r.get("type") == "user" and not r.get("isSidechain"):
                t = _text_of(m.get("content"))
                if t is not None:
                    n_prompts += 1
                    prompt = t if prompt is None else prompt
    out = sum(d["o"] for d in by.values())
    tot = sum(d["o"] + d["i"] + d["cw"] + d["cr"] for d in by.values())
    models.pop("<synthetic>", None)
    return {"prompt": prompt or "", "out": out, "total": tot, "calls": len(by), "prompts": n_prompts,
            "model": models.most_common(1)[0][0] if models else None}


def load_sessions(root, layout="category"):
    import numpy as np
    import pandas as pd
    rows, dropped = [], 0
    for dp, _, fs in sorted(os.walk(root)):
        for f in sorted(fs):
            if not f.endswith(".jsonl"):
                continue
            p = Path(dp) / f
            s = parse_session(p)
            parts = p.relative_to(root).parts
            if s["out"] <= 0 or not s["prompt"]:
                dropped += 1
                continue
            s["category"] = parts[1] if len(parts) > 2 else parts[0]
            rows.append(s)
    df = pd.DataFrame(rows, columns=["prompt", "out", "total", "calls", "prompts", "model", "category"])
    df["y_out"], df["y_tot"] = np.log(df.out.clip(lower=1)), np.log(df.total.clip(lower=1))
    df.attrs["dropped"] = dropped
    return df


def split_categories(cats):
    order = sorted(set(cats), key=lambda c: hashlib.sha1(c.encode()).hexdigest())
    return order[:N_DEV], order[N_DEV:]


# ---------------------------------------------------------------- features and embeddings
def eng_features(texts):
    import numpy as np
    rows = []
    for t in texts:
        low = t.lower()
        rows.append([math.log1p(len(t)), math.log1p(len(t.split())), t.count("\n"), t.count("```") // 2,
                     sum(c.isdigit() for c in t) / max(len(t), 1), t.count("?")] + [1.0 if re.search(rf"\b{v}", low) else 0.0 for v in VERBS])
    return np.array(rows, float)


def embed_texts(texts, batch=32):
    """Frozen BGE-small-en-v1.5, CLS pooling, L2-normalised."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok, mod = AutoTokenizer.from_pretrained(EMBED_MODEL), AutoModel.from_pretrained(EMBED_MODEL).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            b = tok(list(texts[i:i + batch]), padding=True, truncation=True, max_length=EMBED_LEN, return_tensors="pt")
            h = mod(**b).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(h, dim=1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


# ---------------------------------------------------------------- models
def model_preds(name, hp, tr, te, e_tr, e_te, tgt):
    import numpy as np
    from scipy.sparse import csr_matrix, hstack
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    y = tr[tgt].to_numpy(float)
    if name == "P0":
        return np.full(len(te), np.median(y))
    if name == "P1":
        b = np.polyfit(np.log1p(tr.prompt.str.len().to_numpy(float)), y, 1)
        return np.polyval(b, np.log1p(te.prompt.str.len().to_numpy(float)))
    if name == "P2":
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        return Ridge(alpha=hp).fit(v.fit_transform(tr.prompt), y).predict(v.transform(te.prompt))
    if name == "P3":
        import lightgbm as lgb
        v = TfidfVectorizer(min_df=3, sublinear_tf=True, stop_words="english")
        xtr, xte = v.fit_transform(tr.prompt), v.transform(te.prompt)
        k = max(1, min(50, xtr.shape[1] - 1, xtr.shape[0] - 1))
        svd = TruncatedSVD(n_components=k, random_state=0).fit(xtr)
        ftr, fte = np.hstack([eng_features(tr.prompt), svd.transform(xtr)]), np.hstack([eng_features(te.prompt), svd.transform(xte)])
        m = lgb.LGBMRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, min_child_samples=20, random_state=0, n_jobs=1, verbose=-1)
        return m.fit(ftr, y).predict(fte)
    if name == "P4":
        return Ridge(alpha=hp).fit(e_tr, y).predict(e_te)
    if name == "P5":
        mu, sd = y.mean(), y.std() or 1.0
        ps = []
        for seed in range(MLP_SEEDS):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = MLPRegressor(hidden_layer_sizes=(64,), solver="adam", early_stopping=True, validation_fraction=0.15,
                                 n_iter_no_change=20, max_iter=500, random_state=seed).fit(e_tr, (y - mu) / sd)
            ps.append(m.predict(e_te) * sd + mu)
        return np.mean(ps, axis=0)
    if name == "P6":
        k = min(KNN_K, len(y))
        idx = np.argsort(-(e_te @ e_tr.T), axis=1)[:, :k]
        return y[idx].mean(axis=1)
    raise ValueError(name)


def mae(y, p):
    import numpy as np
    return float(np.abs(np.asarray(y, float) - np.asarray(p, float)).mean())


def metrics(y, p):
    import numpy as np
    from scipy.stats import spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    sst = ((y - y.mean()) ** 2).sum()
    rho = spearmanr(y, p)[0] if len(set(np.round(p, 12))) > 1 and len(y) > 2 else None
    return {"mae_log": mae(y, p), "r2": float(1 - ((y - p) ** 2).sum() / sst) if sst > 0 else None,
            "median_ratio_err": float(np.median(np.abs(np.exp(p - y) - 1))), "spearman": None if rho is None or rho != rho else float(rho)}


def loco_preds(dev, emb, name, hp, tgt):
    import numpy as np
    pred = np.empty(len(dev))
    for c in sorted(dev.category.unique()):
        te = (dev.category == c).to_numpy()
        pred[te] = model_preds(name, hp, dev[~te], dev[te], emb[~te], emb[te], tgt)
    return pred


def select_model(dev, emb):
    """Leave-one-category-out on the development categories only. Returns the table, the chosen hyperparameters and the chosen model."""
    import numpy as np
    table, preds = {}, {}
    p0 = {t: loco_preds(dev, emb, "P0", None, t) for t in TARGETS}
    table["P0"] = {"hp": None, "dev_loco_mae": float(np.mean([mae(dev[t], p0[t]) for t in TARGETS]))}
    for name in LEARNED[:-1]:                                  # P1 to P6; P7 is built from the selected P2 to P5
        best = None
        for hp in GRIDS.get(name, (None,)):
            pr = {t: loco_preds(dev, emb, name, hp, t) for t in TARGETS}
            e = float(np.mean([mae(dev[t], pr[t]) for t in TARGETS]))
            if best is None or e < best[0]:
                best = (e, hp, pr)
        table[name] = {"hp": best[1], "dev_loco_mae": best[0]}
        preds[name] = best[2]
    ens = {t: np.mean([preds[n][t] for n in ENSEMBLE], axis=0) for t in TARGETS}
    table["P7"] = {"hp": None, "dev_loco_mae": float(np.mean([mae(dev[t], ens[t]) for t in TARGETS]))}
    best_learned = min(LEARNED, key=lambda n: table[n]["dev_loco_mae"])
    chosen = best_learned if table[best_learned]["dev_loco_mae"] < table["P0"]["dev_loco_mae"] else "P0"
    return table, chosen


def heldout_preds(dev, held, e_dev, e_held, table):
    import numpy as np
    out = {t: {"P0": model_preds("P0", None, dev, held, e_dev, e_held, t)} for t in TARGETS}
    for t in TARGETS:
        for name in LEARNED[:-1]:
            out[t][name] = model_preds(name, table[name]["hp"], dev, held, e_dev, e_held, t)
        out[t]["P7"] = np.mean([out[t][n] for n in ENSEMBLE], axis=0)
    return out


# ---------------------------------------------------------------- claims
def claims(ev, chosen):
    m1_gain = {t: 1 - ev[t][chosen]["mae_log"] / ev[t]["P0"]["mae_log"] for t in TARGETS}
    m1 = {"holds": chosen != "P0" and all(ev[t][chosen]["mae_log"] <= M1_RATIO * ev[t]["P0"]["mae_log"] for t in TARGETS),
          "mae_gain_over_median": m1_gain}
    err = {t: ev[t][chosen]["median_ratio_err"] for t in TARGETS}
    m2 = {"holds": all(v <= M2_MAX_MEDIAN_ERR for v in err.values()), "median_ratio_error": err}
    return {"chosen": chosen, "m1": m1, "m2": m2, "verdict": "SUPPORTED" if m1["holds"] and m2["holds"] else "NOT SUPPORTED"}


# ---------------------------------------------------------------- noise of real runs (descriptive)
def noise_floor(df):
    """Within-prompt sd of the log targets among sessions with an identical first prompt and the same model (groups of 2 or more)."""
    import numpy as np
    out = {"groups": 0, "sessions": 0}
    d = df.assign(h=df.prompt.map(lambda t: hashlib.sha1(t.encode()).hexdigest()))
    g = d.groupby(["h", "model"]).filter(lambda x: len(x) >= 2)
    if g.empty:
        return {**out, "within_sd": None, "by_model": {}}
    gg = g.groupby(["h", "model"])
    out["groups"], out["sessions"] = int(gg.ngroups), int(len(g))
    for t in TARGETS:
        ss = float(((g[t] - gg[t].transform("mean")) ** 2).sum())
        out[t] = {"within_sd": math.sqrt(ss / (len(g) - gg.ngroups)) if len(g) > gg.ngroups else None}
    out["by_model"] = {str(m): int(n) for m, n in g.model.value_counts().items()}
    out["group_size_median"] = float(np.median(gg.size()))
    return out


# ---------------------------------------------------------------- scoring
def score(df, emb, noise_df=None):
    dev_cats, held_cats = split_categories(df.category)
    dev_m, held_m = df.category.isin(dev_cats).to_numpy(), df.category.isin(held_cats).to_numpy()
    dev, held, e_dev, e_held = df[dev_m].reset_index(drop=True), df[held_m].reset_index(drop=True), emb[dev_m], emb[held_m]
    table, chosen = select_model(dev, e_dev)
    preds = heldout_preds(dev, held, e_dev, e_held, table)
    ev = {t: {n: metrics(held[t], p) for n, p in preds[t].items()} for t in TARGETS}
    by_cat = {c: {t: metrics(held[t][held.category == c], preds[t][chosen][(held.category == c).to_numpy()])
                  for t in TARGETS} | {"sessions": int((held.category == c).sum())} for c in held_cats if (held.category == c).sum() >= 10}
    return {"label": "offline scoring of public Claude Code transcripts (real usage records; the model is not Claude); no model call, no spend",
            "split": {"development_categories": dev_cats, "held_out_categories": held_cats},
            "data": {"sessions": int(len(df)), "dev_sessions": int(len(dev)), "held_out_sessions": int(len(held)),
                     "dropped_without_usage_or_prompt": int(df.attrs.get("dropped", 0)),
                     "sd_of_log_output_held_out": float(held.y_out.std()), "sd_of_log_total_held_out": float(held.y_tot.std())},
            "dev_selection": table, "claims": claims(ev, chosen), "held_out": ev, "chosen_by_category": by_cat,
            "noise_floor_real_claude_code": noise_floor(noise_df) if noise_df is not None else None}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return o


def run(data_dir, noise_dir=None, out=None, embed=embed_texts):
    df = load_sessions(data_dir)
    nz = load_sessions(noise_dir) if noise_dir else None
    res = _clean(score(df, embed(df.prompt.tolist()), nz))
    if out:
        Path(out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--noise", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    print(json.dumps(run(a.data, a.noise, a.out)["claims"], indent=1))


if __name__ == "__main__":
    main()
