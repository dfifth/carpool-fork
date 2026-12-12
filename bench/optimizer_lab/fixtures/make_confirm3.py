"""Build the round-3 confirmation fixture (`fixtures/confirm3/`): 24 new bug-fix tasks, deterministically.

Each task is one module of ten documented functions (about 290 lines, like `fixtures/bugfix_large/`): nine correct helpers and
one buggy target, with the target in the middle. Every function is new: none of the 24 targets or helpers appears in
`bugfix`, `bugfix_large*` or `implement`, so the groups are fresh for the baseline-estimate study (plan addendum D). The tests
cover all ten functions (the target's tests in full, three per helper) and the runner reports like `pytest -v`, the same
runner as `make_bugfix_large.py`. Public synthetic fixture; no external code.

    python bench/optimizer_lab/fixtures/make_confirm3.py          # writes fixtures/confirm3/ and checks every task
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "confirm3"

_spec = importlib.util.spec_from_file_location("make_bugfix_large", HERE / "make_bugfix_large.py")
_large = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_large)  # only for RUNNER, documented, function_name: no side effects on import


def spec(name, summary, issue, correct, buggy, cases):
    return {"name": name, "summary": summary, "issue": issue, "correct": correct, "buggy": buggy, "cases": cases}


SPECS = [
    spec("lcm", "Return the least common multiple of two integers (0 if either is 0).",
         "lcm(0, 0) should return 0 instead of raising.",
         "def lcm(a, b):\n    if a == 0 or b == 0:\n        return 0\n    x, y = abs(a), abs(b)\n    while y:\n        x, y = y, x % y\n"
         "    return abs(a * b) // x\n",
         "def lcm(a, b):\n    x, y = abs(a), abs(b)\n    while y:\n        x, y = y, x % y\n    return abs(a * b) // x\n",
         [("4, 6", "12"), ("0, 5", "0"), ("0, 0", "0"), ("-4, 6", "12"), ("7, 3", "21")]),
    spec("transpose", "Return the transpose of a rectangular matrix given as a list of rows.",
         "transpose of a 2x3 matrix should be a 3x2 matrix.",
         "def transpose(matrix):\n    if not matrix:\n        return []\n    return [[row[j] for row in matrix] for j in range(len(matrix[0]))]\n",
         "def transpose(matrix):\n    return [[row[j] for row in matrix] for j in range(len(matrix))]\n",
         [("[[1, 2], [3, 4]]", "[[1, 3], [2, 4]]"), ("[[1, 2, 3], [4, 5, 6]]", "[[1, 4], [2, 5], [3, 6]]"),
          ("[[1], [2], [3]]", "[[1, 2, 3]]"), ("[]", "[]"), ("[[7]]", "[[7]]")]),
    spec("snake_to_camel", "Convert a snake_case name to camelCase.",
         "snake_to_camel('make_it_so') should return 'makeItSo'.",
         'def snake_to_camel(text):\n    first, *rest = text.split("_")\n    return first + "".join(part.capitalize() for part in rest)\n',
         'def snake_to_camel(text):\n    return "".join(part.capitalize() for part in text.split("_"))\n',
         [('"make_it_so"', '"makeItSo"'), ('"word"', '"word"'), ('"a_b"', '"aB"'), ('""', '""'), ('"get_http_code"', '"getHttpCode"')]),
    spec("most_common", "Return the item that occurs most often; on a tie, the one that appears first.",
         "most_common should return the first item to reach the top count when several tie.",
         "def most_common(items):\n    counts = {}\n    for item in items:\n        counts[item] = counts.get(item, 0) + 1\n"
         "    best = None\n    for item in items:\n        if best is None or counts[item] > counts[best]:\n            best = item\n    return best\n",
         "def most_common(items):\n    counts = {}\n    for item in items:\n        counts[item] = counts.get(item, 0) + 1\n"
         "    best = None\n    for item in items:\n        if best is None or counts[item] >= counts[best]:\n            best = item\n    return best\n",
         [("[1, 2, 2, 3]", "2"), ("[1, 2, 2, 1]", "1"), ('["x", "y", "z"]', '"x"'), ("[]", "None"), ("[5]", "5"), ('["b", "a", "b", "a"]', '"b"')]),
    spec("is_anagram", "Return True if two strings use the same letters, ignoring case and spaces.",
         "is_anagram('Listen', 'Silent') should be True (ignore case and spaces).",
         'def is_anagram(a, b):\n    def clean(text):\n        return sorted(text.replace(" ", "").lower())\n    return clean(a) == clean(b)\n',
         'def is_anagram(a, b):\n    def clean(text):\n        return sorted(text.replace(" ", ""))\n    return clean(a) == clean(b)\n',
         [('"listen", "silent"', "True"), ('"Listen", "Silent"', "True"), ('"dormitory", "dirty room"', "True"), ('"abc", "abd"', "False"),
          ('"", ""', "True")]),
    spec("digit_sum", "Return the sum of the decimal digits of an integer, ignoring its sign.",
         "digit_sum(-123) should return 6.",
         "def digit_sum(n):\n    return sum(int(ch) for ch in str(abs(n)))\n",
         "def digit_sum(n):\n    return sum(int(ch) for ch in str(n))\n",
         [("123", "6"), ("0", "0"), ("-123", "6"), ("999", "27"), ("-5", "5")]),
    spec("truncate", "Shorten text to at most n characters, ending with '...' when it was cut.",
         "truncate('hello world', 8) should return 'hello...' (8 characters in total).",
         'def truncate(text, n):\n    if len(text) <= n:\n        return text\n    return text[: n - 3] + "..."\n',
         'def truncate(text, n):\n    if len(text) <= n:\n        return text\n    return text[:n] + "..."\n',
         [('"hello world", 8', '"hello..."'), ('"hi", 8', '"hi"'), ('"exactly8", 8', '"exactly8"'), ('"abcdefghij", 6', '"abc..."'), ('"", 5', '""')]),
    spec("moving_average", "Return the averages of every window of k consecutive values.",
         "moving_average([1, 2, 3, 4], 2) should return [1.5, 2.5, 3.5].",
         "def moving_average(values, k):\n    return [sum(values[i:i + k]) / k for i in range(len(values) - k + 1)]\n",
         "def moving_average(values, k):\n    return [sum(values[i:i + k]) / k for i in range(len(values) - k)]\n",
         [("[1, 2, 3, 4], 2", "[1.5, 2.5, 3.5]"), ("[2, 4, 6], 3", "[4.0]"), ("[1, 2, 3], 1", "[1.0, 2.0, 3.0]"), ("[1, 2], 3", "[]"),
          ("[5, 5, 5, 5], 4", "[5.0]")]),
    spec("common_items", "Return the items present in both lists, once each, in the order of the first list.",
         "common_items should list each shared item once, in the order of the first list.",
         "def common_items(a, b):\n    seen = set(b)\n    out = []\n    for item in a:\n        if item in seen and item not in out:\n"
         "            out.append(item)\n    return out\n",
         "def common_items(a, b):\n    seen = set(b)\n    out = []\n    for item in a:\n        if item in seen:\n            out.append(item)\n    return out\n",
         [("[1, 2, 3], [2, 3, 4]", "[2, 3]"), ("[1, 2, 2, 3], [2, 3]", "[2, 3]"), ("[], [1]", "[]"), ('["a", "b"], ["c"]', "[]"),
          ("[3, 1, 2], [1, 2, 3]", "[3, 1, 2]")]),
    spec("to_binary", "Return the binary representation of a non-negative integer as a string.",
         "to_binary(0) should return '0'.",
         'def to_binary(n):\n    if n == 0:\n        return "0"\n    digits = []\n    while n > 0:\n        digits.append(str(n % 2))\n'
         '        n //= 2\n    return "".join(reversed(digits))\n',
         'def to_binary(n):\n    digits = []\n    while n > 0:\n        digits.append(str(n % 2))\n        n //= 2\n'
         '    return "".join(reversed(digits))\n',
         [("5", '"101"'), ("0", '"0"'), ("1", '"1"'), ("8", '"1000"'), ("255", '"11111111"')]),
    spec("percent", "Return part as a percentage of whole, rounded to one decimal (0.0 when whole is 0).",
         "percent(1, 3) should return 33.3, and percent(5, 0) should return 0.0.",
         "def percent(part, whole):\n    if whole == 0:\n        return 0.0\n    return round(part / whole * 100, 1)\n",
         "def percent(part, whole):\n    return round(part / whole * 100)\n",
         [("1, 3", "33.3"), ("1, 2", "50.0"), ("0, 5", "0.0"), ("5, 0", "0.0"), ("2, 3", "66.7")]),
    spec("is_sorted", "Return True if items are in non-decreasing order.",
         "is_sorted([1, 2, 2, 3]) should be True.",
         "def is_sorted(items):\n    return all(items[i] <= items[i + 1] for i in range(len(items) - 1))\n",
         "def is_sorted(items):\n    return all(items[i] < items[i + 1] for i in range(len(items) - 1))\n",
         [("[1, 2, 3]", "True"), ("[1, 2, 2, 3]", "True"), ("[3, 1]", "False"), ("[]", "True"), ("[2, 2]", "True"), ("[1]", "True")]),
    spec("strip_prefix", "Remove one copy of prefix from the start of text, if it is there.",
         "strip_prefix('aab', 'a') should return 'ab': only one copy of the prefix is removed.",
         "def strip_prefix(text, prefix):\n    if text.startswith(prefix):\n        return text[len(prefix):]\n    return text\n",
         "def strip_prefix(text, prefix):\n    return text.lstrip(prefix)\n",
         [('"prefix_name", "prefix_"', '"name"'), ('"nothing", "x_"', '"nothing"'), ('"aab", "a"', '"ab"'), ('"abc", ""', '"abc"'),
          ('"foo_foo", "foo_"', '"foo"')]),
    spec("range_sum", "Return the sum of the integers from a to b, both included.",
         "range_sum(1, 4) should return 10 (both ends are included).",
         "def range_sum(a, b):\n    return sum(range(a, b + 1))\n",
         "def range_sum(a, b):\n    return sum(range(a, b))\n",
         [("1, 4", "10"), ("3, 3", "3"), ("0, 0", "0"), ("-2, 2", "0"), ("5, 4", "0")]),
    spec("last_word", "Return the last word of text, or an empty string if there is none.",
         "last_word('hello world  ') should return 'world'.",
         'def last_word(text):\n    words = text.split()\n    return words[-1] if words else ""\n',
         'def last_word(text):\n    return text.split(" ")[-1]\n',
         [('"hello world"', '"world"'), ('"one"', '"one"'), ('""', '""'), ('"trailing space  "', '"space"'), ('"  lead and"', '"and"')]),
    spec("invert_dict", "Map each value of a dict to the list of keys that have it.",
         "invert_dict({'a': 1, 'b': 1}) should return {1: ['a', 'b']}; keys with equal values must all be kept.",
         "def invert_dict(d):\n    out = {}\n    for key, value in d.items():\n        out.setdefault(value, []).append(key)\n    return out\n",
         "def invert_dict(d):\n    out = {}\n    for key, value in d.items():\n        out[value] = [key]\n    return out\n",
         [('{"a": 1, "b": 2}', '{1: ["a"], 2: ["b"]}'), ('{"a": 1, "b": 1}', '{1: ["a", "b"]}'), ("{}", "{}"), ('{"x": "y"}', '{"y": ["x"]}'),
          ('{"a": 1, "b": 2, "c": 1}', '{1: ["a", "c"], 2: ["b"]}')]),
    spec("round_half_up", "Round a number to the nearest integer, with halves going away from zero.",
         "round_half_up(2.5) should return 3.",
         "def round_half_up(x):\n    return int(x + 0.5) if x >= 0 else -int(-x + 0.5)\n",
         "def round_half_up(x):\n    return round(x)\n",
         [("2.5", "3"), ("3.5", "4"), ("2.4", "2"), ("-2.5", "-3"), ("0.5", "1"), ("1.6", "2")]),
    spec("interleave", "Alternate the items of two lists, appending the leftover items of the longer one.",
         "interleave([1, 2, 3], [9]) should return [1, 9, 2, 3].",
         "def interleave(a, b):\n    out = []\n    for i in range(max(len(a), len(b))):\n        if i < len(a):\n            out.append(a[i])\n"
         "        if i < len(b):\n            out.append(b[i])\n    return out\n",
         "def interleave(a, b):\n    out = []\n    for i in range(min(len(a), len(b))):\n        out.append(a[i])\n        out.append(b[i])\n    return out\n",
         [("[1, 2], [3, 4]", "[1, 3, 2, 4]"), ("[1, 2, 3], [9]", "[1, 9, 2, 3]"), ("[], [1, 2]", "[1, 2]"), ("[1], []", "[1]"), ("[], []", "[]")]),
    spec("first_unique_char", "Return the first character that occurs exactly once in text, or None.",
         "first_unique_char('swiss') should return 'w'.",
         "def first_unique_char(text):\n    for ch in text:\n        if text.count(ch) == 1:\n            return ch\n    return None\n",
         "def first_unique_char(text):\n    for ch in reversed(text):\n        if text.count(ch) == 1:\n            return ch\n    return None\n",
         [('"swiss"', '"w"'), ('"aabb"', "None"), ('"abc"', '"a"'), ('""', "None"), ('"aabbc"', '"c"')]),
    spec("wrap_index", "Wrap an index around a sequence of length n, so that -1 is the last position.",
         "wrap_index(-4, 4) should return 0, not 4.",
         "def wrap_index(i, n):\n    return i % n\n",
         "def wrap_index(i, n):\n    return i % n if i >= 0 else n - (-i % n)\n",
         [("5, 4", "1"), ("-1, 4", "3"), ("-4, 4", "0"), ("0, 4", "0"), ("-5, 4", "3")]),
    spec("normalize_scores", "Scale values linearly so the smallest becomes 0.0 and the largest 1.0.",
         "normalize_scores([2, 4, 6]) should return [0.0, 0.5, 1.0].",
         "def normalize_scores(values):\n    lo, hi = min(values), max(values)\n    if hi == lo:\n        return [0.0 for _ in values]\n"
         "    return [(v - lo) / (hi - lo) for v in values]\n",
         "def normalize_scores(values):\n    lo, hi = min(values), max(values)\n    if hi == lo:\n        return [0.0 for _ in values]\n"
         "    return [(v - lo) / hi for v in values]\n",
         [("[2, 4, 6]", "[0.0, 0.5, 1.0]"), ("[0, 10]", "[0.0, 1.0]"), ("[5, 5]", "[0.0, 0.0]"), ("[1, 3]", "[0.0, 1.0]"), ("[-1, 0, 1]", "[0.0, 0.5, 1.0]")]),
    spec("parse_int_list", "Parse comma-separated integers, skipping blank entries.",
         "parse_int_list('1, 2,, 3') should return [1, 2, 3] and parse_int_list('') should return [].",
         'def parse_int_list(text):\n    return [int(part) for part in text.split(",") if part.strip()]\n',
         'def parse_int_list(text):\n    return [int(part) for part in text.split(",")]\n',
         [('"1,2,3"', "[1, 2, 3]"), ('"1, 2, 3"', "[1, 2, 3]"), ('"1,,2"', "[1, 2]"), ('""', "[]"), ('"7"', "[7]"), ('"4, ,5"', "[4, 5]")]),
    spec("is_balanced", "Return True if every bracket in text is closed by the right kind, in the right order.",
         "is_balanced('([)]') should be False: brackets must close in the right order.",
         'def is_balanced(text):\n    pairs = {")": "(", "]": "[", "}": "{"}\n    stack = []\n    for ch in text:\n        if ch in "([{":\n'
         "            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n"
         "    return not stack\n",
         'def is_balanced(text):\n    depth = 0\n    for ch in text:\n        if ch in "([{":\n            depth += 1\n        elif ch in ")]}":\n'
         "            depth -= 1\n            if depth < 0:\n                return False\n    return depth == 0\n",
         [('"([]{})"', "True"), ('"([)]"', "False"), ('""', "True"), ('"("', "False"), ('"a(b)c"', "True"), ('")("', "False")]),
    spec("compress", "Run-length encode text: each run of a character becomes the character and its length.",
         "compress('aaabcc') should return 'a3b1c2'.",
         'def compress(text):\n    if not text:\n        return ""\n    out = []\n    run, count = text[0], 1\n    for ch in text[1:]:\n'
         '        if ch == run:\n            count += 1\n        else:\n            out.append(f"{run}{count}")\n            run, count = ch, 1\n'
         '    out.append(f"{run}{count}")\n    return "".join(out)\n',
         'def compress(text):\n    if not text:\n        return ""\n    out = []\n    run, count = text[0], 1\n    for ch in text[1:]:\n'
         '        if ch == run:\n            count += 1\n        else:\n            out.append(f"{run}{count}")\n            run, count = ch, 1\n'
         '    return "".join(out)\n',
         [('"aaabcc"', '"a3b1c2"'), ('""', '""'), ('"a"', '"a1"'), ('"abc"', '"a1b1c1"'), ('"zzzz"', '"z4"')]),
]
BY_NAME = {s["name"]: s for s in SPECS}
HELPER_TESTS = 3  # tests per helper; the target's tests are all of its cases


def fn_name(s):
    return _large.function_name(s["correct"])


def members_of(k, order):
    """Nine helpers for the k-th target, and the target in the middle (the same pattern as make_bugfix_large)."""
    target = order[k]
    others = [t for t in order if t != target]
    helpers = list(dict.fromkeys(others[(k * 5 + j * 7) % len(others)] for j in range(9)))
    while len(helpers) < 9:
        helpers.append(next(t for t in others if t not in helpers))
    return target, helpers[:4] + [target] + helpers[4:]


def test_block(s, count):
    f = fn_name(s)
    lines = []
    for k, (args, want) in enumerate(s["cases"][:count]):
        what = repr(f"{f}({args})")
        lines.append("def test_%s_%d():\n    eq(%s(%s), %s, %s)\n" % (s["name"], k, f, args, want, what))
    return "\n\n".join(lines)


def module_source(order, k, buggy=True):
    target, members = members_of(k, order)
    parts = [f'"""Utility helpers for the {target} feature and its neighbours (generated fixture module).\n\nEach function is '
             'self-contained and documented; the tests in test_solution.py cover all of them."""\n']
    for name in members:
        s = BY_NAME[name]
        body = s["buggy"] if name == target and buggy else s["correct"]
        parts.append(_large.documented(name, body.strip() + "\n", s["summary"]))
    return "\n\n".join(p.strip("\n") + "\n" for p in parts), members


def tests_source(order, k):
    target, members = members_of(k, order)
    names = [fn_name(BY_NAME[m]) for m in members]
    blocks = [test_block(BY_NAME[m], None if m == target else HELPER_TESTS) for m in members]
    return (f"from solution import {', '.join(names)}\n\n\ndef eq(got, want, what):\n"
            "    assert got == want, f\"{what} returned {got!r}, expected {want!r}\"\n\n\n" + "\n\n".join(blocks) + "\n")


def build(out=OUT):
    order = [s["name"] for s in SPECS]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    (out / "run_tests.py").write_text(_large.RUNNER)
    manifest = {}
    for k, name in enumerate(order):
        module, _ = module_source(order, k, buggy=True)
        d = out / f"{name}_r3"
        d.mkdir()
        (d / "solution.py").write_text(module)
        (d / "test_solution.py").write_text(tests_source(order, k))
        manifest[f"{name}_r3"] = {"issue": BY_NAME[name]["issue"] + f" (the function is in solution.py, which has "
                                                                    f"{module.count(chr(10))} lines)",
                                  "function": fn_name(BY_NAME[name])}
    (out / "tasks.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def _run(out, project):
    done = subprocess.run([sys.executable, str(out / "run_tests.py"), str(project)], capture_output=True, text=True)
    return done.returncode, done.stdout


def check(out=OUT):
    """Every task fails as built (and only on the target's tests) and passes with the target's correct version."""
    order = [s["name"] for s in SPECS]
    rows = []
    for k, name in enumerate(order):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "p"
            shutil.copytree(out / f"{name}_r3", work)
            bad, text = _run(out, work)
            failed = sorted({ln.split("::")[1].split()[0] for ln in text.splitlines() if ln.startswith("test_solution.py::") and "FAILED" in ln})
            only_target = all(t.startswith(f"test_{name}_") for t in failed)
            module, _ = module_source(order, k, buggy=False)
            (work / "solution.py").write_text(module)
            good, _ = _run(out, work)
            lines = (out / f"{name}_r3" / "solution.py").read_text().count("\n")
            rows.append((name, lines, bad, good, len(failed)))
            assert bad == 1 and good == 0 and failed and only_target, (name, bad, good, failed)
    return rows


if __name__ == "__main__":
    build()
    for name, lines, bad, good, n_failed in check():
        print(f"{name}_r3: lines {lines}, buggy exit {bad}, fixed exit {good}, failing tests as built {n_failed}", flush=True)
