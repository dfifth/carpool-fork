"""Opt-in Claude Code PostToolUse hook. Factor out repeated labels before the first cache write.

Run directly with isolated Python. No tool execution, file access, model calls or history rewriting.
Unrecognized shapes, small gains and failures leave the original result in place.
"""
from __future__ import annotations

import itertools
import json
import re
import sys

MAX_EVENT = 1024 * 1024
MIN_OUTPUT = 800
# Match complete lines only. Keep the opaque part (test ID or numbered match) in its original order.
_PATH = r"[A-Za-z0-9_./@+\-]+"
_PYTEST = re.compile(rf"({_PATH}\.py)::(.+?) PASSED +\[ *(\d{{1,3}}%)\]")
_SEARCH = re.compile(rf"({_PATH}):([0-9]+:.*)")
_RUST = re.compile(r"test ([A-Za-z0-9_:]+::)([A-Za-z0-9_]+) \.\.\. ok")
_PREFIX = "[carpool "


def _format(event):
    args = event.get("tool_input")
    if not isinstance(args, dict):
        return None
    if event.get("tool_name") == "Grep":
        if args.get("output_mode") == "content" and args.get("-n", True) is True:
            return _SEARCH, "content", "line:match"
        return None
    cmd = args.get("command")
    if event.get("tool_name") != "Bash" or not isinstance(cmd, str) or args.get("run_in_background"):
        return None
    # A wrapper, pipeline, command substitution, redirection or leading assignment opts out.
    if any(c in cmd for c in "\n\r|&;<>$`"):
        return None
    words = cmd.split()
    if words[:1] == ["pytest"] or words[:3] in (["python", "-m", "pytest"], ["python3", "-m", "pytest"]):
        return _PYTEST, "stdout", "PASSED"
    if words[:2] == ["cargo", "test"]:
        return _RUST, "stdout", "ok"
    if words[:1] in (["rg"], ["grep"]) or words[:2] == ["git", "grep"]:
        return _SEARCH, "stdout", "line:match"
    return None


def _group(text, pattern, label):
    def rows():
        for line in text.split("\n"):
            match = pattern.fullmatch(line)
            yield (match[1] if match else None, line, match)

    out = []
    for path, group in itertools.groupby(rows(), key=lambda row: row[0]):
        items = list(group)
        if path is None or len(items) < 4:
            out.extend(line for _, line, _ in items)
            continue
        out.append(f"{_PREFIX}{len(items)} {label} in {path}]")
        for _, _, match in items:
            out.append(match[2] + (" " + match[3] if pattern is _PYTEST else ""))
    return "\n".join(out)


def replace(event):
    if not isinstance(event, dict) or event.get("hook_event_name") != "PostToolUse":
        return None
    spec, result = _format(event), event.get("tool_response")
    if not spec or not isinstance(result, dict):
        return None
    pattern, key, label = spec
    if key == "stdout":
        if (result.get("interrupted") is not False or not isinstance(result.get("stderr"), str)
                or result.get("isImage") or result.get("backgroundTaskId") or result.get("persistedOutputPath")):
            return None
    elif result.get("mode") != "content":
        return None
    text = result.get(key)
    if not isinstance(text, str) or not MIN_OUTPUT <= len(text) <= MAX_EVENT:
        return None
    if any(c in text for c in ("\r", "\x00", "\x1b", _PREFIX, "<persisted-output>")):
        return None
    shorter = _group(text, pattern, label)
    if 5 * len(shorter.encode()) > 4 * len(text.encode()):
        return None
    return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "updatedToolOutput": {**result, key: shorter}}}


def main():
    try:
        data = sys.stdin.buffer.read(MAX_EVENT + 1)
        if len(data) <= MAX_EVENT:
            answer = replace(json.loads(data))
            if answer is not None:
                print(json.dumps(answer, allow_nan=False, separators=(",", ":")))
    except (ValueError, RecursionError, OSError):
        pass  # An empty successful hook response keeps the original output.


if __name__ == "__main__":
    main()
