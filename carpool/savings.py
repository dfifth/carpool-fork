"""How much one carpool session saved, read from that session's own log. No second run, no model call.

A grouped session runs several tasks one after another in one conversation, so later tasks reuse what earlier ones
read. `estimate` gives the share of cost saved on tasks 2..n against running each of those tasks in a fresh
conversation (one helper per task), with a 90% range, in two currencies. It is not a saving against doing the tasks
in the main conversation yourself, which the public SWE-bench check found cheaper than any way of delegating
(bench/optimizer_lab/results/public-own-arm.json).

- dollars: API list price with Anthropic's current ratios (cache write 1.25x input, cache read 0.05x, output 5x;
  Claude Opus 5.5 and Sonnet 5.5). The first task costs the same either way and is not counted.
- plan: subscription usage, weighted input + cache write + r * cache read + o * output. The weights (r, o) were fit
  after the fact from plan-meter readings; the range is the union over the 90% set of weights.

Method: replay each task's calls as if in a fresh conversation (carried context removed from every cache read, the
fresh first-call cache write put back), then scale by a factor calibrated on 22 recorded sessions in 11 Python
packages, where every task was also run alone twice. The range is split-conformal by package: half-width = the
largest package error in the calibration set. Each saving is reported as S ± u: S is the middle of the range
and u half its width. Numbers and checks: results/savings/README.md.

Tested only on Claude Code subagent sessions (Sonnet 5.5) doing 6 to 12 small bug fixes in one conversation. In 8
held-out sessions on 4 packages the calibration never saw, the range held 8 of 8 times, ±5.5 points for dollars and
±10.4 for plan. Eight sessions cannot prove 90%; elsewhere, treat the range as a rough guide.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Iterable, Optional

FORMAT = "carpool-savings/1"
CALIBRATION = Path(__file__).parent / "data" / "savings_calibration.json"
CALIBRATION_V3 = Path(__file__).parent / "data" / "savings_calibration_v3.json"
CALIBRATION_V4 = Path(__file__).parent / "data" / "savings_calibration_v4.json"
TESTED_MODELS = ("claude-sonnet-5-5",)
TESTED_TASKS = (6, 12)
FOLLOW_UP_WORDS = 4  # a typed prompt of fewer words is a reply to the task before it, not a new task
# Dollars in units of the input price: input and 5-minute cache write 1.25, cache read 0.05, output 5.
USD = {"input": 1.25, "cache_write": 1.25, "cache_read": 0.05, "output": 5.0}
USD_WRITE_1H = 2.0  # a 1-hour cache write, in the same units
SYNTHETIC = "<synthetic>"
CHECK_MARK = "[carpool check]"  # starts the message `carpool code --check` sends when a check fails: not a new task
_NOT_TASKS = ("<command-", "<local-command", "<bash-", "[Request interrupted", "Caveat: ", CHECK_MARK)


# --- reading a log -------------------------------------------------------------------------------------------------
def _usage(u: dict) -> dict:
    """Token counts of one call. cw1h is the part of the cache write kept for 1 hour, when the log says so."""
    split = u.get("cache_creation") if isinstance(u.get("cache_creation"), dict) else {}
    cw = int(u.get("cache_creation_input_tokens") or 0)
    return {"inp": int(u.get("input_tokens") or 0), "cw": cw,
            "cr": int(u.get("cache_read_input_tokens") or 0), "out": int(u.get("output_tokens") or 0),
            "cw1h": min(cw, int(split.get("ephemeral_1h_input_tokens") or 0))}


def _text_of(content) -> Optional[str]:
    """The prompt text of a user event, or None for tool results and other non-prompt events."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            return None
        texts = [b.get("text") or "" for b in content if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(texts) if texts else None
    return None


def _prompt_kind(event: dict) -> Optional[str]:
    """'delivered' for a message an agent sent to a subagent, 'typed' for a prompt a person (or `claude -p`) sent,
    None for anything that does not start a task (tool results, commands, meta events, compaction summaries)."""
    if event.get("type") != "user" or event.get("isCompactSummary"):
        return None
    origin = event.get("origin")
    delivered = isinstance(origin, dict) and origin.get("kind") in ("coordinator", "agent", "user")
    if event.get("isMeta") and not delivered:
        return None
    text = _text_of((event.get("message") or {}).get("content"))
    if not (text and text.strip()) or text.lstrip().startswith(_NOT_TASKS):
        return None
    if delivered:
        return "delivered"
    # A typed reply of fewer than FOLLOW_UP_WORDS words ("yes", "ok go", "continue") carries on the task before it.
    return "followup" if len(text.split()) < FOLLOW_UP_WORDS else "typed"


def _starts_task(event: dict) -> bool:
    """A task starts at a prompt: one the user typed, or a message delivered to a subagent by the agent that runs it.
    A short typed reply does not start one (see `_prompt_kind`)."""
    return _prompt_kind(event) in ("delivered", "typed")


def read_transcript(path: Path | str, merge_followups: bool = True) -> dict:
    """Calls per task from a Claude Code transcript (JSONL), the models seen, and how the tasks started. A call belongs
    to the task whose prompt came last before it. Streamed copies of one response (same message ID) count once, with
    the largest output count. Only usage numbers and counts are kept, no text."""
    tasks: list[list[dict]] = []
    seen: dict[str, dict] = {}
    models: set[str] = set()
    kinds: list[str] = []
    merged = 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = _prompt_kind(event)
        if kind == "followup" and (not merge_followups or not tasks):
            kind = "typed"  # the first prompt always starts a task
        if kind == "followup":
            merged += 1
            continue
        if kind:
            if not tasks or tasks[-1]:
                tasks.append([])
                kinds.append(kind)
            continue
        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        if event.get("type") != "assistant" or not message.get("usage") or message.get("model") == SYNTHETIC:
            continue
        ident = message.get("id") or event.get("requestId")
        usage = _usage(message["usage"])
        if ident in seen:
            if usage["out"] >= seen[ident]["out"]:
                seen[ident].update(usage)
            continue
        if not tasks:
            tasks.append([])
            kinds.append("typed")
        tasks[-1].append(usage)
        if ident:
            seen[ident] = usage
        if message.get("model"):
            models.add(str(message["model"]))
    kept = [(t, k) for t, k in zip(tasks, kinds) if t]
    return {"tasks": [t for t, _ in kept], "models": models, "typed_tasks": sum(k == "typed" for _, k in kept),
            "merged_followups": merged}


def tasks_from_transcript(path: Path | str) -> tuple[list[list[dict]], set[str]]:
    """Calls per task and the models seen (see `read_transcript`)."""
    info = read_transcript(path)
    return info["tasks"], info["models"]


def task_rows(tasks: Iterable[list[dict]]) -> list[dict]:
    """Per-task totals. Each call is a dict with inp, cw, cr, out (as `tasks_from_transcript` gives) or with
    Anthropic usage field names (input_tokens, cache_creation_input_tokens, ...)."""
    rows = []
    for calls in tasks:
        calls = [c if "inp" in c else _usage(c) for c in calls]
        if not calls:
            continue
        first = calls[0]
        rows.append({"k": len(calls), **{f: sum(c[f] for c in calls) for f in ("inp", "cw", "cr", "out")},
                     "cw1h": sum(c.get("cw1h", 0) for c in calls),
                     "cw2": calls[1]["inp"] + calls[1]["cw"] if len(calls) > 1 else 0,
                     "ctx1": first["inp"] + first["cw"] + first["cr"], "cw1": first["inp"] + first["cw"]})
    return rows


# --- the estimate --------------------------------------------------------------------------------------------------
def load_calibration(path: Path | str = CALIBRATION) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cost(r: dict, cur: str) -> float:
    if cur == "usd":
        h = r.get("cw1h", 0)
        return (USD["input"] * r["inp"] + USD["cache_write"] * (r["cw"] - h) + USD_WRITE_1H * h
                + USD["cache_read"] * r["cr"] + USD["output"] * r["out"])
    rho_r, rho_o = _weights(cur)
    return r["inp"] + r["cw"] + rho_r * r["cr"] + rho_o * r["out"]


def _replay(r: dict, cur: str, c0: float, w0: float, share_1h: float = 0.0) -> float:
    """The task's own calls priced as in a fresh conversation: context carried above c0 comes off every call's cache
    read, and the fresh first call's uncached input w0 is written instead of the task's own first write. In dollars
    that write is priced at the session's mix of 5-minute and 1-hour writes (share_1h of them 1-hour)."""
    write_usd = USD["cache_write"] + share_1h * (USD_WRITE_1H - USD["cache_write"])
    read, write = (USD["cache_read"], write_usd - USD["cache_read"]) if cur == "usd" else \
                  (_weights(cur)[0], 1 - _weights(cur)[0])
    return _cost(r, cur) - read * r["k"] * (r["ctx1"] - c0) + write * (w0 - r["cw1"])


def _weights(cur: str) -> tuple[float, float]:
    r, o = cur.split("@", 1)[1].split(",")
    return float(r), float(o)


def plan_name(w) -> str:
    return "plan@%g,%g" % tuple(w)


def constants(first: dict, kappa: float) -> tuple[float, float, bool]:
    """(c0, w0, cold): a fresh conversation's first-call context and uncached input, from the session's first task.
    If that first call read nothing from cache (a cold start), w0 is kappa * c0, kappa from the calibration."""
    cold = first["ctx1"] - first["cw1"] <= 0
    return first["ctx1"], (kappa * first["ctx1"] if cold else first["cw1"]), cold


def calibration_factor(cal: dict, cur: str, exclude_package: Optional[str] = None) -> tuple[float, float, int]:
    """(L, q, packages): L = mean log(solo / replay) over the calibration sessions; q = the largest package error,
    a package's error being its sessions' largest |o - mean o of the other packages|."""
    pool = [s for s in cal["sessions"] if s["package"] != exclude_package]
    by_pkg: dict[str, list[float]] = {}
    for s in pool:
        by_pkg.setdefault(s["package"], []).append(s["o"][cur])
    errors = []
    for pkg, values in by_pkg.items():
        rest = statistics.mean(s["o"][cur] for s in pool if s["package"] != pkg)
        errors.append(max(abs(v - rest) for v in values))
    return statistics.mean(s["o"][cur] for s in pool), max(errors), len(by_pkg)


def _plus_minus(low: float, high: float) -> dict:
    """The range as S ± u: S is its middle, u half its width, so S - u and S + u are exactly its ends."""
    return {"saving": (low + high) / 2, "plus_minus": (high - low) / 2, "low": low, "high": high}


def _range(G: float, R: float, L: float, q: float) -> dict:
    return _plus_minus(1 - G / (R * math.exp(L - q)), 1 - G / (R * math.exp(L + q)))


def estimate(rows: list[dict], cal: Optional[dict] = None, *, models: Iterable[str] = (),
             exclude_package: Optional[str] = None, typed_tasks: int = 0, merged_followups: int = 0,
             sent_tasks: Optional[int] = None) -> dict:
    """Savings of one grouped session from its per-task rows (`task_rows`), in order. Shares are fractions (0.58 = 58%).
    typed_tasks and merged_followups come from `read_transcript`; sent_tasks is the number of tasks `carpool code`
    sent, when it ran the session (then the task boundaries are known and no follow-up note is needed)."""
    if len(rows) < 2:
        raise ValueError("found fewer than two tasks. The estimate needs the tasks sent as separate messages to one "
                         "conversation; a helper given every task in one launch prompt cannot be split into tasks yet")
    cal = cal or load_calibration()
    c0, w0, cold = constants(rows[0], cal["kappa"])
    judged = rows[1:]
    writes = sum(r["cw"] for r in rows)
    share_1h = sum(r.get("cw1h", 0) for r in rows) / writes if writes else 0.0

    def one(cur: str) -> dict:
        R = sum(_replay(r, cur, c0, w0, share_1h) for r in judged)
        G = sum(_cost(r, cur) for r in judged)
        if R <= 0 or G <= 0:
            raise ValueError("this log has no usable token counts")
        L, q, m = calibration_factor(cal, cur, exclude_package)
        return {**_range(G, R, L, q), "packages": m}

    dollars = one("usd")
    plans = {plan_name(w): one(plan_name(w)) for w in cal["plan_weights"]}
    models = sorted(set(models))
    notes = []
    if not TESTED_TASKS[0] <= len(rows) <= TESTED_TASKS[1]:
        notes.append(f"{len(rows)} tasks: tested on {TESTED_TASKS[0]} to {TESTED_TASKS[1]}, so the range may be off")
    if models and not set(models) <= set(TESTED_MODELS):
        notes.append("models " + ", ".join(models) + ": tested on " + ", ".join(TESTED_MODELS) + " only")
    if cold:
        notes.append("the first task started with an empty cache, so the fresh first-call write is estimated")
    if share_1h > 0:
        notes.append(f"{100 * share_1h:.0f}% of cache writes were 1-hour ones, priced at 2x input in dollars; the range "
                     "was calibrated on 5-minute chats, and plan weights for 1-hour writes are not measured")
    if sent_tasks is not None:
        if sent_tasks != len(rows):
            notes.append(f"carpool code sent {sent_tasks} tasks but the log shows {len(rows)}, so the range may be off")
    elif typed_tasks >= 2:
        notes.append("each message you typed counts as a new task; if one built on earlier ones (\"now add tests\"), "
                     "a fresh chat could not have done it alone, and the saving shown is too high")
    if merged_followups and sent_tasks is None:
        notes.append(f"{merged_followups} short repl{'y' if merged_followups == 1 else 'ies'} (under {FOLLOW_UP_WORDS} "
                     "words) counted as part of the task before")
    return {"format": FORMAT, "tasks": len(rows), "judged_tasks": len(judged), "models": models,
            "cache_writes_1h_share": round(share_1h, 4),
            "baseline": "each task in its own fresh conversation (one helper per task)",
            "dollars": dollars,
            "plan": {**_plus_minus(min(p["low"] for p in plans.values()), max(p["high"] for p in plans.values())),
                     "packages": dollars["packages"], "weights": "fit after the fact (R52 plan-meter readings)"},
            "tested_on": "Claude Code subagent sessions (Sonnet 5.5), 6 to 12 small bug fixes in one conversation",
            "notes": notes}


# --- v3: computed from the session's own log, luck band from paired sessions (R77) ----------------------------------
def _prices(cur: str, share_1h: float = 0.0) -> tuple[float, float]:
    """(read, write) price per token in a currency; in dollars the write is priced at the session's 1-hour share."""
    if cur == "usd":
        return USD["cache_read"], USD["cache_write"] + share_1h * (USD_WRITE_1H - USD["cache_write"])
    return _weights(cur)[0], 1.0


def fresh_chat(rows: list[dict], kappa: float) -> tuple[float, float, float, bool]:
    """What starting a fresh chat costs in this session's setup, read from its first task, which is one: c0 the first
    call's context, w0 its uncached part, r0 the extra write a fresh chat makes at its second call (the part of the
    first task's second-call write above what later tasks' second calls write)."""
    c0, w0, cold = constants(rows[0], kappa)
    later = [r["cw2"] for r in rows[1:] if r["k"] >= 2]
    r0 = max(0.0, rows[0].get("cw2", 0) - statistics.median(later)) if rows[0]["k"] >= 2 and later else 0.0
    return c0, w0, r0, cold


def replay_v3(r: dict, cur: str, c0: float, w0: float, r0: float, share_1h: float = 0.0) -> tuple[float, float]:
    """(cost, own work) of one task's calls priced as in a fresh chat: carried context comes off every read, the fresh
    first-call write w0 and second-call write r0 go in. Own work is that cost less the fixed fresh-chat start."""
    read, write = _prices(cur, share_1h)
    extra = r0 if r["k"] >= 2 else 0.0
    R = _cost(r, cur) - read * r["k"] * (r["ctx1"] - c0) + (write - read) * (w0 - r["cw1"] + extra)
    fixed = (write - read) * (w0 + extra) + read * c0
    return R, max(R - fixed, 0.0)


def conformal_q(scores: Iterable[float], level: float) -> float:
    """Split-conformal quantile: the ceil(level * (m + 1))-th smallest of m scores (the largest if that is past m)."""
    s = sorted(scores)
    return s[min(len(s), math.ceil(level * (len(s) + 1))) - 1]


HELD_OUT_STARTUP = (70_000, 73_000)  # first-call context of the held-out sessions (tokens; R77, R79)


LOOK_AROUND_NOTE = 0.4  # above this share of the fresh-chat cost, 4 of 5 sessions missed (R79, picked after the fact)


def _v3_notes(n_tasks: int, models: list[str], cold: bool, share_1h: float, c0: float, typed_tasks: int,
              merged_followups: int, sent_tasks: Optional[int], method: str = "v3", look_share: float = 0.0) -> list[str]:
    notes = []
    if n_tasks > TESTED_TASKS[1]:
        notes.append(f"{n_tasks} tasks: tested up to {TESTED_TASKS[1]}")
    elif n_tasks < TESTED_TASKS[0]:
        notes.append(f"{n_tasks} tasks: held out on 6-task chats; shorter ones only in a secondary check, which held "
                     "for 2 and 5 tasks and missed slightly for 3 and 4 (13 of 16 inside) (R79)" if method == "v4" else
                     f"{n_tasks} tasks: 2 to 5 tasks held only in a secondary check (R77)")
    if models and not set(models) <= set(TESTED_MODELS):
        notes.append("models " + ", ".join(models) + ": the held-out check used " + ", ".join(TESTED_MODELS) + " only")
    if not HELD_OUT_STARTUP[0] <= c0 <= HELD_OUT_STARTUP[1]:
        notes.append(f"this chat starts with a {c0 / 1000:.0f}k-token block, unlike the ~72k of the main held-out "
                     "check. On Claude Opus 5.5 main chats like this the range held in a live check (3 of 3 inside, "
                     "R80), but it is wider there: about ±18 points" if method == "v4" else
                     f"this chat starts with a {c0 / 1000:.0f}k-token block, unlike the ~72k of the held-out test. On "
                     "chats like this (Claude Opus 5.5 main chats) the range failed a live check: 1 of 4 inside, and in "
                     "the other 3 the actual saving was a little above the top of the range (R78)")
    if look_share > LOOK_AROUND_NOTE:
        notes.append(f"the first task was much bigger than the later ones, so each fresh chat is taken to spend "
                     f"{100 * look_share:.0f}% of its cost finding its way around; if the first task was simply harder, "
                     "the saving shown is too high (4 of 5 chats like this missed in R79's checks)")
    if cold:
        notes.append("the first task started with an empty cache, so the fresh first-call write is estimated")
    if share_1h > 0:
        notes.append(f"{100 * share_1h:.0f}% of cache writes were 1-hour ones, priced at 2x input in dollars; tested on "
                     "5-minute chats only, and plan weights for 1-hour writes are not measured")
    if sent_tasks is not None:
        if sent_tasks != n_tasks:
            notes.append(f"carpool code sent {sent_tasks} tasks but the log shows {n_tasks}, so the range may be off")
    elif typed_tasks >= 2:
        notes.append("each message you typed counts as a new task; if one built on earlier ones (\"now add tests\"), "
                     "a fresh chat could not have done it alone, and the saving shown is too high")
    if merged_followups and sent_tasks is None:
        notes.append(f"{merged_followups} short repl{'y' if merged_followups == 1 else 'ies'} (under {FOLLOW_UP_WORDS} "
                     "words) counted as part of the task before")
    return notes


def look_around(rows: list[dict], cur: str, r0: float, share_1h: float, own_later: list[float]) -> float:
    """Own work a fresh chat spends finding its way around the code before it starts the task (R78, R79). The
    session's first task is a fresh start, so this is its own work above the median own work of the later tasks;
    zero when it is not above."""
    if not own_later:
        return 0.0
    read, write = _prices(cur, share_1h)
    f = rows[0]
    own1 = _cost(f, cur) - (write - read) * (f["cw1"] + (r0 if f["k"] >= 2 else 0.0)) - read * f["ctx1"]
    return max(0.0, own1 - statistics.median(own_later))


def share_1h_of(rows: list[dict]) -> float:
    writes = sum(r["cw"] for r in rows)
    return sum(r.get("cw1h", 0) for r in rows) / writes if writes else 0.0


def replay_session(rows: list[dict], cur: str, kappa: float, method: str = "v3") -> tuple[float, float, float, float]:
    """(R, own, G, extra) over the judged tasks: the fresh chats' cost, their own work, the grouped cost, and (v4) the
    look-around included in R and own."""
    c0, w0, r0, _ = fresh_chat(rows, kappa)
    share_1h = share_1h_of(rows)
    parts = [replay_v3(r, cur, c0, w0, r0, share_1h) for r in rows[1:]]
    R, own = sum(p[0] for p in parts), sum(p[1] for p in parts)
    extra = look_around(rows, cur, r0, share_1h, [p[1] for p in parts]) * len(parts) if method == "v4" else 0.0
    return R + extra, own + extra, sum(_cost(r, cur) for r in rows[1:]), extra


def estimate_v3(rows: list[dict], cal: Optional[dict] = None, *, models: Iterable[str] = (),
                exclude_package: Optional[str] = None, typed_tasks: int = 0, merged_followups: int = 0,
                sent_tasks: Optional[int] = None) -> dict:
    """Savings of one grouped session against one fresh chat per task, computed from the log: the middle is the
    replay itself (no fitted factor); the range is the replay plus or minus q times the tasks' own work, q the 90%
    split-conformal quantile of |solo - replay| / own work over paired sessions. Shares are fractions."""
    return _estimate_fresh(rows, cal or load_calibration(CALIBRATION_V3), "v3", models=models,
                           exclude_package=exclude_package, typed_tasks=typed_tasks,
                           merged_followups=merged_followups, sent_tasks=sent_tasks)


def estimate_v4(rows: list[dict], cal: Optional[dict] = None, *, models: Iterable[str] = (),
                exclude_package: Optional[str] = None, typed_tasks: int = 0, merged_followups: int = 0,
                sent_tasks: Optional[int] = None) -> dict:
    """v3 plus the look-around: each fresh chat also pays the first task's extra own work (`look_around`), and the
    range is calibrated on that replay (R79)."""
    return _estimate_fresh(rows, cal or load_calibration(CALIBRATION_V4), "v4", models=models,
                           exclude_package=exclude_package, typed_tasks=typed_tasks,
                           merged_followups=merged_followups, sent_tasks=sent_tasks)


def _estimate_fresh(rows: list[dict], cal: dict, method: str, *, models: Iterable[str], exclude_package: Optional[str],
                    typed_tasks: int, merged_followups: int, sent_tasks: Optional[int]) -> dict:
    if len(rows) < 2:
        raise ValueError("found fewer than two tasks. The estimate needs the tasks sent as separate messages to one "
                         "conversation; a helper given every task in one launch prompt cannot be split into tasks yet")
    c0, w0, r0, cold = fresh_chat(rows, cal["kappa"])
    share_1h = share_1h_of(rows)
    judged = rows[1:]

    def one(cur: str) -> dict:
        R, own, G, extra = replay_session(rows, cur, cal["kappa"], method)
        if R <= 0 or G <= 0:
            raise ValueError("this log has no usable token counts")
        pool = [x["score"][cur] for x in cal["sessions"] if x["package"] != exclude_package]
        q = conformal_q(pool, cal["level"])
        low = 1 - G / (R - q * own) if R - q * own > 0 else -1.0
        return {**_plus_minus(max(low, -1.0), 1 - G / (R + q * own)), "middle": 1 - G / R,
                **({"look_around_share": extra / R} if method == "v4" else {})}

    dollars = one("usd")
    plans = [one(plan_name(w)) for w in cal["plan_weights"]]
    models = sorted(set(models))
    return {"format": FORMAT, "method": method, "tasks": len(rows), "judged_tasks": len(judged), "models": models,
            "baseline": "each task in its own fresh conversation, started right after the one before",
            "cache_writes_1h_share": round(share_1h, 4), "cold_first_task": cold,
            "fresh_chat": {"context": c0, "first_write": w0, "second_write": r0}, "dollars": dollars,
            "plan": {**_plus_minus(min(p["low"] for p in plans), max(p["high"] for p in plans)),
                     "weights": "fit after the fact (R52 plan-meter readings)"},
            "tested_on": "Claude Code helper chats (Sonnet 5.5), small bug fixes, held out on 16 sessions (R79)"
                         if method == "v4" else "Claude Code helper chats (Sonnet 5.5), small bug fixes (R77; its "
                         "held-out pass was a scoring error, R79)",
            "notes": _v3_notes(len(rows), models, cold, share_1h, c0, typed_tasks, merged_followups, sent_tasks,
                               method, dollars.get("look_around_share", 0.0))}


def estimate_transcript(path: Path | str, cal: Optional[dict] = None, sent_tasks: Optional[int] = None) -> dict:
    """`estimate` for one transcript. With sent_tasks (a `carpool code` run) every typed prompt is a task."""
    info = read_transcript(path, merge_followups=sent_tasks is None)
    return estimate_v4(task_rows(info["tasks"]), cal, models=info["models"], typed_tasks=info["typed_tasks"],
                       merged_followups=info["merged_followups"], sent_tasks=sent_tasks)


def plus_minus_text(r: dict) -> str:
    """'S% ± u' to 0.1 point. u is rounded up, so the printed range never leaves out part of the 90% range."""
    s = round(100 * r["saving"], 1)
    u = math.ceil(10 * max(100 * r["high"] - s, s - 100 * r["low"]) - 1e-6) / 10
    return f"{s:.1f}% ± {u:.1f}"


def render(result: dict) -> str:
    d, p = result["dollars"], result["plan"]
    lines = [f"{result['tasks']} tasks in one conversation, against one fresh conversation per task.",
             f"The first task costs the same either way, so {result['judged_tasks']} are counted.",
             f"API dollars:  saved {plus_minus_text(d)}",
             f"Plan usage:   saved {plus_minus_text(p)}  (plan weights fit after the fact)",
             "The ± is a 90% range.",
             "Tested on Claude Code helper chats (Sonnet 5.5)"]
    lines += [f"Note: {n}." for n in result["notes"]]
    return "\n".join(lines)
