"""Round 17 development-half descriptive aggregates for the public TraceLab call table (Claude Code rows, users with an even sha256). No gate.
Run: python3 -I tracelab_dev_descriptive_r17.py <rounds/train.parquet> <out.json>. The parquet is public data (CC BY 4.0), downloaded outside the repository."""
import hashlib, json, sys
import numpy as np, pandas as pd
src, out = sys.argv[1], sys.argv[2]
cols = ["provider","user","session_id","round_index","current_user_message_count",
        "claude_uncached_input_tokens","claude_cache_creation_input_tokens","claude_cache_read_input_tokens","output_tokens"]
d = pd.read_parquet(src, columns=cols); d = d[d.provider == "claude"].copy()
users = d.user.unique(); half = lambda u: int(hashlib.sha256(u.encode()).hexdigest(), 16) % 2
dev = {u for u in users if half(u) == 0}
d = d[d.user.isin(dev)].sort_values(["user","session_id","round_index"]).reset_index(drop=True)
d["task"] = d.groupby(["user","session_id"]).current_user_message_count.transform(lambda s: (s > 0).cumsum())
t = d.groupby(["user","session_id","task"]).agg(calls=("round_index","size"), unc=("claude_uncached_input_tokens","sum"),
        cw=("claude_cache_creation_input_tokens","sum"), cr=("claude_cache_read_input_tokens","sum"), out=("output_tokens","sum")).reset_index()
t = t[t.task > 0].copy(); t["total"] = t.unc + t.cw + t.cr + t.out; r_dropped = int((t.total <= 0).sum()); t = t[t.total > 0].copy()
pct = lambda x, ps: {str(p): float(np.percentile(x, p)) for p in ps}
r = {"tasks_dropped_with_zero_tokens": r_dropped, "data": "TraceLab v0.0.2 rounds table, Claude Code rows, development half (users with an even sha256 of the pseudonymous id)",
     "file_sha256": "cb8c2b1d23307090c8057c747f955663bacde16a49f84a3c5071a1e2e96a7ab8", "licence": "CC BY 4.0",
     "task_definition": "a call that carries a user message plus the calls after it until the next such call; calls before the first user message dropped",
     "claude_users_total": int(len(users)), "dev_users": int(len(dev)), "dev_sessions": int(d.session_id.nunique()), "dev_tasks": int(len(t))}
r["calls_per_task"] = pct(t.calls, (10,25,50,75,90,99)); r["calls_per_task"]["mean"] = float(t.calls.mean()); r["calls_per_task"]["share_one_call"] = float((t.calls == 1).mean())
r["total_tokens_per_task"] = pct(t.total, (10,25,50,75,90,99)); r["sd_log_total_per_task"] = float(np.log(t.total.clip(lower=1)).std())
r["cache_read_share_of_total"] = float(t.cr.sum() / t.total.sum()); r["output_share_of_total"] = float(t.out.sum() / t.total.sum())
x, y = np.log(t.calls), np.log(t.total.clip(lower=1)); r["r2_log_total_on_log_calls"] = float(np.corrcoef(x, y)[0,1] ** 2)
u = t.groupby("user").agg(n=("calls","size"), m=("calls","mean"), s=("calls","std"), tm=("total","mean"), ts=("total","std")); u = u[u.n >= 20]
r["users_with_20_tasks"] = int(len(u)); r["within_user_cv_calls"] = {"median": float((u.s/u.m).median()), "p90": float((u.s/u.m).quantile(.9))}
r["within_user_cv_total"] = {"median": float((u.ts/u.tm).median()), "p90": float((u.ts/u.tm).quantile(.9))}
t["pos"] = t.groupby(["user","session_id"]).task.rank(method="first")
r["first_task_calls"] = {"mean": float(t[t.pos == 1].calls.mean()), "median": float(t[t.pos == 1].calls.median())}
r["later_task_calls"] = {"mean": float(t[t.pos > 1].calls.mean()), "median": float(t[t.pos > 1].calls.median())}
s = t.groupby(["user","session_id"]).size(); r["tasks_per_session"] = pct(s, (10,50,90))
# naive history predictors, using only the user's own earlier tasks (first 5 skipped)
e = {"calls": [], "total": []}
for _, g in t.sort_values(["user","session_id","task"]).groupby("user"):
    c, tot = g.calls.values, g.total.values
    for i in range(5, len(c)):
        e["calls"].append(abs(np.median(c[:i]) - c[i]) / c[i]); e["total"].append(abs(np.median(tot[:i]) - tot[i]) / tot[i])
r["history_median_task_error"] = {k: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "n": len(v)} for k, v in e.items()}
# per session: sum of the session's task totals vs the user's earlier sessions' median per-task total times the session's task count
ss = t.groupby(["user","session_id"]).agg(n=("total","size"), tot=("total","sum"), ts=("task","min")).reset_index()
se = []
for _, g in t.sort_values(["user","session_id","task"]).groupby("user"):
    sess = list(g.groupby("session_id", sort=False)); seen = []
    for sid, h in sess:
        if len(seen) >= 5 and len(h) >= 5: se.append(abs(np.mean(seen) * len(h) - h.total.sum()) / h.total.sum())
        seen.extend(h.total.tolist())
r["history_mean_session_error_for_sessions_with_5plus_tasks"] = {"median": float(np.median(se)), "p90": float(np.percentile(se, 90)), "n": len(se)} if se else None
json.dump(r, open(out, "w"), indent=2); print(json.dumps(r, indent=1)[:2500])
