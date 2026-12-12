"""Build the round-19 fixture (`fixtures/mixed19/`): 24 mixed tasks from the Python standard library, deterministically.

Plan addendum T. Twelve modules (100 to 2,400 lines), two tasks per module on different target functions. Each task is the
real module as `solution.py` (the C accelerator imports of `bisect` and `statistics` are removed so the Python code runs) and a
`test_solution.py` of golden outputs recorded from the unmodified module. Task kinds: fix1 (one injected fault), fix2 (two, in
different functions), fix3 (three), implement (the body of one function replaced by `raise NotImplementedError`, its signature
and docstring kept). Faults are seeded text mutations (a comparison or arithmetic operator, an integer constant, and/or) chosen
among the mutants that the tests kill with one to three failing tests. Offline checks, no model call: the original passes every
test, every task fails at least one, and a fault is dropped if it hangs or breaks the syntax.

    python bench/optimizer_lab/fixtures/make_mixed19.py              # writes fixtures/mixed19/ and checks every task
    python bench/optimizer_lab/fixtures/make_mixed19.py --check      # only re-checks the committed fixture

The committed fixture is the record (the sources are those of CPython 3.13.18); the generator documents how it was made.
Public code under the PSF licence; no prompt, reply or path is written.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import importlib.util
import inspect
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "mixed19"
RUNNER = (HERE / "confirm3" / "run_tests.py")
SEED_BASE = 20264321
MAX_KILL = 3
CAND_SAMPLE = 60
HELPERS = '''def _raises(fn):
    try:
        fn()
    except Exception as exc:
        return type(exc).__name__
    return None


def _plain(x):
    import enum
    if isinstance(x, enum.Enum):
        return x.value
    if isinstance(x, tuple):
        return tuple(_plain(y) for y in x)
    if isinstance(x, list):
        return [_plain(y) for y in x]
    return x
'''
# (module, calls, helpers, tasks [(suffix, kind)], implement targets by suffix)
# The plan named graphlib as the eighth module. Before any run, the build showed that only two of its functions have a fault
# that the tests kill with one to three failures, fewer than the two different functions a fix2 task needs next to its fix1
# sibling, so ntpath (same slots: fix1 and fix2) replaces it. Logged in the plan clarification.
SPECS = {
    "colorsys": {
        "calls": ["m.rgb_to_yiq(0.2, 0.4, 0.4)", "m.rgb_to_yiq(1, 0, 0)", "m.yiq_to_rgb(0.5, 0.1, -0.1)", "m.yiq_to_rgb(0.9, 0.3, 0.2)",
                  "m.rgb_to_hls(0.2, 0.4, 0.4)", "m.rgb_to_hls(0.8, 0.1, 0.3)", "m.rgb_to_hls(0.5, 0.5, 0.5)", "m.rgb_to_hls(0.3, 0.9, 0.2)",
                  "m.hls_to_rgb(0.5, 0.4, 0.3)", "m.hls_to_rgb(0.1, 0.7, 0.9)", "m.hls_to_rgb(0.9, 0.2, 0.0)", "m.rgb_to_hsv(0.2, 0.4, 0.4)",
                  "m.rgb_to_hsv(0.9, 0.3, 0.1)", "m.rgb_to_hsv(0.0, 0.0, 0.0)", "m.hsv_to_rgb(0.5, 0.4, 0.9)", "m.hsv_to_rgb(0.05, 0.9, 0.8)",
                  "m.hsv_to_rgb(0.7, 0.2, 0.4)", "m.hsv_to_rgb(0.99, 0.5, 0.5)", "m.hsv_to_rgb(0.2, 0.6, 0.7)", "m.hsv_to_rgb(0.4, 0.3, 0.6)"],
        "tasks": [("a", "fix1"), ("b", "fix2")],
    },
    "bisect": {
        "calls": ["m.bisect_right([1, 2, 2, 3], 2)", "m.bisect_left([1, 2, 2, 3], 2)", "m.bisect_right([1, 2, 2, 3], 0)",
                  "m.bisect_left([1, 2, 2, 3], 4)", "m.bisect_right([1, 3, 5, 7, 9], 6, 1, 4)", "m.bisect_left([1, 3, 5, 7, 9], 5, 2)",
                  "m.bisect_right(['a', 'bb', 'ccc'], 2, key=len)", "m.bisect_left([(1, 'a'), (2, 'b')], 2, key=lambda t: t[0])",
                  "m.bisect_left([1, 2, 3, 4, 5], 3, 0, 2)", "m.bisect_right([1, 2, 3, 4, 5], 3, 3)",
                  "(lambda a: (m.insort_right(a, 3), a)[1])([1, 2, 4])",
                  "(lambda a: (m.insort_left(a, (3, 'x'), key=lambda t: t[0]), a)[1])([(1, 'a'), (3, 'b'), (5, 'c')])",
                  "(lambda a: (m.insort_right(a, (3, 'x'), key=lambda t: t[0]), a)[1])([(1, 'a'), (3, 'b'), (5, 'c')])",
                  "(lambda a: (m.insort_left(a, 0, 1, 2), a)[1])([5, 6, 7])", "_raises(lambda: m.bisect_left([1, 2], 1, -1))",
                  "m.bisect_right([], 5)", "m.bisect_left([1], 1)", "m.bisect([1, 2, 2], 2)", "m.bisect_right([1, 2, 3, 4, 5, 6], 4, 2, 5)",
                  "m.bisect_left([10, 20, 30], 25, key=lambda x: x)"],
        "tasks": [("a", "fix1"), ("b", "fix1")],
    },
    "fnmatch": {
        "calls": ["m.fnmatch('foo.txt', '*.txt')", "m.fnmatch('foo.txt', 'f?o.*')", "m.fnmatch('Foo.TXT', 'foo.txt')", "m.fnmatchcase('Foo', 'foo')",
                  "m.fnmatch('a1', 'a[0-9]')", "m.fnmatch('ab', 'a[!0-9]')", "m.fnmatch('a-', 'a[a-]')", "m.fnmatch('dir/file', 'dir/*')",
                  "m.filter(['a.py', 'b.txt', 'c.py'], '*.py')", "m.filter(['A.PY', 'b.py'], '*.py')", "m.translate('*.py')",
                  "m.translate('a?[x-z]b*')", "m.translate('[!abc]x')", "m.translate('[]x]')", "m.translate('a**b*c')", "m.translate('[a-c-e]')",
                  "m.fnmatchcase('a\\\\b', 'a\\\\b')", "m.fnmatch('x', '[')", "m.fnmatch('ab', '*b')", "m.fnmatch('', '*')", "m.fnmatch('abc', 'a*c*')"],
        "tasks": [("a", "fix1"), ("b", "fix2")],
    },
    "shlex": {
        "calls": ["m.split('a b  c')", "m.split('a \"b c\" d')", "m.split(\"a 'b c' d\")", "m.split('a\\\\ b c')", "m.split('x # comment', comments=True)",
                  "m.split('x # comment')", "m.split('a\"b c\"d')", "m.quote('abc')", "m.quote('a b')", "m.quote(\"it's\")", "m.quote('')",
                  "m.join(['a', 'b c', \"d'e\"])", "m.split('a \"b \\\\\" c\" d')", "m.split('a=1 b=\"2 3\"')",
                  "list(m.shlex('a;b c', punctuation_chars=True))", "list(m.shlex('a && b | c', punctuation_chars=True))",
                  "m.split(\"'a'\\\"b\\\"c\")", "m.split('a\\\\\\nb')", "m.split('ab # c\\nd', comments=True)",
                  "list(m.shlex('a \"b c\" d', posix=False))", "_raises(lambda: m.split('a \"x'))", "m.split('a\\tb\\nc')", "m.split('')",
                  "(lambda s: (s.push_token('x'), [s.get_token(), s.get_token(), s.get_token()])[1])(m.shlex('a b'))",
                  "(lambda s: (s.push_source('a b'), [s.get_token() for _ in range(3)])[1])(m.shlex('c d'))",
                  "(lambda s: (s.get_token(), s.get_token(), s.lineno)[2])(m.shlex('a\\nb\\nc'))",
                  "list(m.shlex('a,b;c', punctuation_chars=True))", "m.shlex('x', infile='f.txt').error_leader()",
                  "m.shlex('x').error_leader('g', 7)", "list(m.shlex('a>>b 2>&1', punctuation_chars=True))",
                  "(lambda s: [s.get_token(), s.get_token(), s.get_token()])(m.shlex('a \\'b c\\' d', posix=True))"],
        "tasks": [("a", "fix2"), ("b", "fix3")],
    },
    "textwrap": {
        "calls": ["m.wrap('The quick brown fox jumps over the lazy dog', 15)", "m.fill('hello world foo', 8)",
                  "m.wrap('word ' * 10, 12, initial_indent='> ', subsequent_indent='  ')", "m.shorten('Hello  world! This is long', 15)",
                  "m.shorten('Hello world', 5)", "m.shorten('Hello', 10)", "m.dedent('   a\\n     b\\n   c')", "m.dedent('\\n  x\\n\\n  y\\n')",
                  "m.dedent('\\ta\\n\\tb')", "m.dedent('  a\\n b\\n')", "m.indent('a\\nb\\n\\nc', '> ')", "m.indent('a\\n  \\nb', '+', lambda l: True)",
                  "m.wrap('supercalifragilisticexpialidocious word', 10)", "m.wrap('supercalifragilistic word', 10, break_long_words=False)",
                  "m.wrap('self-explanatory well-known ideas', 12)", "m.wrap('self-explanatory well-known ideas', 12, break_on_hyphens=False)",
                  "m.wrap('tab\\there  and  spaces', 20)", "m.wrap('a b c d e f g', 5, max_lines=2)", "m.fill('x y z', 3, expand_tabs=False)",
                  "m.wrap('foo.  bar. baz', 20, fix_sentence_endings=True)", "m.wrap('  lead', 20, drop_whitespace=False)", "m.wrap('', 10)",
                  "m.wrap('one\\ntwo three', 7, replace_whitespace=False)"],
        "tasks": [("a", "fix2"), ("b", "implement")],
        "implement": {"b": "TextWrapper._wrap_chunks"},
    },
    "fractions": {
        "calls": ["str(m.Fraction(3, 6))", "str(m.Fraction('1.25'))", "str(m.Fraction('-3/9'))", "str(m.Fraction(1.5))",
                  "str(m.Fraction(2, 3) + m.Fraction(1, 6))", "str(m.Fraction(2, 3) - m.Fraction(1, 6))", "str(m.Fraction(2, 3) * m.Fraction(3, 4))",
                  "str(m.Fraction(2, 3) / m.Fraction(4, 9))", "str(m.Fraction(7, 2) // m.Fraction(1, 3))", "str(m.Fraction(7, 2) % m.Fraction(1, 3))",
                  "str(m.Fraction(2, 3) ** 3)", "str(m.Fraction(2, 3) ** -2)", "m.Fraction(-7, 2).__floor__()", "m.Fraction(-7, 2).__ceil__()",
                  "round(m.Fraction(5, 2))", "str(round(m.Fraction(7, 3), 1))", "m.Fraction(3, 4) < m.Fraction(4, 5)", "m.Fraction(1, 2) == 0.5",
                  "hash(m.Fraction(3, 1)) == hash(3)", "str(m.Fraction(1.1).limit_denominator(10))", "str(m.Fraction(355, 113).limit_denominator(50))",
                  "str(m.Fraction(3141592, 1000000).limit_denominator(100))", "str(m.Fraction('1e-3'))", "m.Fraction(7, 3).as_integer_ratio()",
                  "format(m.Fraction(1, 3), '.4f')", "str(m.Fraction.from_float(0.75))", "m.Fraction(3, 4).is_integer()", "str(abs(m.Fraction(-3, 4)))",
                  "m.Fraction(-7, 3).__trunc__()", "str(m.Fraction(-5, 7).limit_denominator(3))", "str(m.Fraction(5, 7).limit_denominator(1))"],
        "tasks": [("a", "fix1"), ("b", "implement")],
        "implement": {"b": "Fraction.limit_denominator"},
    },
    "statistics": {
        "calls": ["m.mean([1, 2, 3, 4])", "m.mean([1.5, 2.5, 4])", "m.fmean([1, 2, 3.5])", "m.fmean([1, 2, 3], [1, 2, 3])", "m.geometric_mean([1, 2, 4, 8])",
                  "m.harmonic_mean([1, 2, 4])", "m.harmonic_mean([2, 2, 2], [1, 2, 3])", "m.median([3, 1, 2])", "m.median([4, 1, 3, 2])",
                  "m.median_low([4, 1, 3, 2])", "m.median_high([4, 1, 3, 2])", "m.median_grouped([1, 2, 2, 3, 4, 4, 4, 5])", "m.mode([1, 1, 2, 3])",
                  "m.multimode([1, 1, 2, 2, 3])", "m.pvariance([1, 2, 3, 4, 5])", "m.variance([1, 2, 3, 4, 5])", "m.pstdev([2, 4, 4, 4, 5, 5, 7, 9])",
                  "m.stdev([2, 4, 4, 4, 5, 5, 7, 9])", "m.quantiles([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])",
                  "m.quantiles([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], n=4, method='inclusive')", "m.quantiles(range(1, 12), n=5)",
                  "m.correlation([1, 2, 3, 4], [2, 4, 5, 9])", "m.covariance([1, 2, 3, 4], [2, 4, 5, 9])", "tuple(m.linear_regression([1, 2, 3, 4], [2, 4, 5, 9]))",
                  "m.NormalDist(10, 2).cdf(11)", "m.NormalDist(10, 2).pdf(11)", "m.NormalDist(10, 2).inv_cdf(0.8)",
                  "repr(m.NormalDist(1, 1) + m.NormalDist(2, 2))", "m.NormalDist.from_samples([1, 2, 3, 4]).stdev", "m.NormalDist(0, 1).overlap(m.NormalDist(1, 1))",
                  "_raises(lambda: m.mean([]))", "_raises(lambda: m.stdev([1]))"],
        "tasks": [("a", "fix2"), ("b", "fix3")],
    },
    "ntpath": {
        "calls": [r"m.join('a', 'b')", r"m.join('C:\\a', '\\b')", r"m.join('C:\\a', 'D:\\b')", r"m.join('a\\', 'b')", r"m.join('C:', 'a')",
                  r"m.join('C:\\a', 'C:b')", r"m.splitdrive('C:\\foo\\bar')", r"m.splitdrive('\\\\host\\share\\x')", r"m.splitdrive('foo')",
                  r"m.splitroot('C:\\foo')", r"m.splitroot('\\\\h\\s\\x')", r"m.splitroot('/foo')", r"m.splitroot('C:foo')",
                  r"m.split('C:\\a\\b')", r"m.split('C:\\a\\')", r"m.split('C:a')", r"m.splitext('a\\b.txt')", r"m.splitext('a.b\\c')",
                  r"m.splitext('.hidden')", r"m.splitext('a.tar.gz')", r"m.basename('C:\\a\\b.txt')", r"m.dirname('C:\\a\\b.txt')",
                  r"m.isabs('C:\\a')", r"m.isabs('a')", r"m.isabs('\\a')", r"m.isabs('//host/share/x')", r"m.normpath('a/./b/../c')",
                  r"m.normpath('C:\\a\\..\\..\\b')", "m.normpath('')", r"m.normpath('a//b')", r"m.normpath('C:/a/b/../c')",
                  r"m.normpath('..\\..\\a')", "m.normcase('A/B')", r"m.commonpath(['C:\\a\\b', 'C:\\a\\c'])", r"m.commonpath(['C:\\a', 'C:\\a\\b'])",
                  r"m.relpath('C:\\a\\b\\c', 'C:\\a')", r"m.relpath('C:\\a', 'C:\\a\\b\\c')", r"m.relpath('C:\\a', 'C:\\a')",
                  r"_raises(lambda: m.commonpath(['C:\\a', 'D:\\b']))", "_raises(lambda: m.commonpath([]))", "m.isreserved('CON')",
                  "m.isreserved('a.txt')", "m.isreserved('NUL.txt')", "m.isreserved('COM1')", r"m.ismount('\\\\h\\s\\')", r"m.ismount('C:\\')",
                  r"m.ismount('C:\\a')"],
        "tasks": [("a", "fix1"), ("b", "fix2")],
    },
    "calendar": {
        "calls": ["m.isleap(2000)", "m.isleap(1900)", "m.isleap(2024)", "m.leapdays(1900, 2025)", "m.leapdays(2001, 2005)", "m.weekday(2024, 2, 29)",
                  "m.weekday(2000, 1, 1)", "m.monthrange(2024, 2)", "m.monthrange(2023, 12)", "m.monthrange(2021, 2)", "m.timegm((2024, 2, 29, 12, 30, 15))",
                  "m.timegm((1970, 1, 1, 0, 0, 0))", "list(m.Calendar(0).itermonthdays(2024, 2))", "list(m.Calendar(6).itermonthdays(2023, 10))",
                  "list(m.Calendar(0).itermonthdays2(2024, 3))[:10]", "m.Calendar(6).monthdayscalendar(2023, 10)",
                  "m.Calendar(0).monthdatescalendar(2024, 2)[0][0].isoformat()", "list(m.Calendar(2).iterweekdays())",
                  "m.Calendar(0).yeardayscalendar(2024, 3)[0][1]", "list(m.Calendar(3).itermonthdays3(2024, 2))[:5]",
                  "list(m.Calendar(0).itermonthdays4(2024, 2))[:4]", "m.Calendar(0).monthdays2calendar(2025, 1)[0]", "m.monthcalendar(2024, 2)[0]",
                  "m.TextCalendar(6).formatmonth(2024, 2, w=2, l=1)", "_raises(lambda: m.monthrange(2024, 13))", "m.weekday(1969, 7, 20)",
                  "m.weekday(10000, 1, 1)", "m.leapdays(2000, 2000)", "m.monthrange(2000, 2)", "m.monthrange(1900, 2)"],
        "tasks": [("a", "fix1"), ("b", "fix3")],
    },
    "difflib": {
        "calls": ["round(m.SequenceMatcher(None, 'abcd', 'bcde').ratio(), 6)", "[tuple(b) for b in m.SequenceMatcher(None, 'abcd', 'bcde').get_matching_blocks()]",
                  "m.SequenceMatcher(None, 'qabxcd', 'abycdf').get_opcodes()", "round(m.SequenceMatcher(lambda c: c == ' ', 'a b c', 'abc').ratio(), 6)",
                  "tuple(m.SequenceMatcher(None, 'abxcd', 'xcdab').find_longest_match(0, 5, 0, 5))", "m.get_close_matches('appel', ['ape', 'apple', 'peach', 'puppy'])",
                  "m.get_close_matches('wheel', ['wheeler', 'wheat', 'wheel'], n=2, cutoff=0.5)", "m.get_close_matches('zzz', ['abc', 'def'])",
                  "list(m.unified_diff(['a\\n', 'b\\n', 'c\\n'], ['a\\n', 'x\\n', 'c\\n'], 'f1', 'f2'))",
                  "list(m.context_diff(['a\\n', 'b\\n', 'c\\n'], ['a\\n', 'x\\n', 'c\\n'], 'f1', 'f2'))",
                  "list(m.ndiff(['one\\n', 'two\\n'], ['ore\\n', 'tree\\n']))", "''.join(m.restore(m.ndiff(['one\\n', 'two\\n'], ['ore\\n', 'tree\\n']), 1))",
                  "m.IS_LINE_JUNK('  \\n')", "m.IS_CHARACTER_JUNK(' ')", "round(m.SequenceMatcher(None, 'abc', 'abd').quick_ratio(), 6)",
                  "list(m.Differ().compare(['a\\n'], ['b\\n']))",
                  "round(m.SequenceMatcher(None, 'private Thread currentThread;', 'private volatile Thread currentThread;').ratio(), 6)",
                  "m.SequenceMatcher(None, [1, 2, 3], [1, 3, 4]).get_opcodes()",
                  "list(m.SequenceMatcher(None, list('abcdefghij'), list('abcXefgYij')).get_grouped_opcodes(1))",
                  "list(m.unified_diff(['a\\n', 'b\\n', 'c\\n', 'd\\n'], ['a\\n', 'b\\n', 'X\\n', 'd\\n'], n=0))",
                  "round(m.SequenceMatcher(None, 'a' * 250 + 'b', 'a' * 250 + 'c').ratio(), 6)", "m.get_close_matches('word', ['wor', 'words', 'wood', 'ward'], n=3)"],
        "tasks": [("a", "fix2"), ("b", "implement")],
        "implement": {"b": "get_close_matches"},
    },
    "ipaddress": {
        "calls": ["str(m.ip_address('192.168.1.1') + 5)", "int(m.ip_address('10.0.0.1'))", "m.ip_address('2001:db8::1').exploded", "str(m.ip_address('::ffff:1.2.3.4'))",
                  "str(m.ip_network('192.168.1.0/24').broadcast_address)", "m.ip_network('192.168.1.0/24').num_addresses", "str(m.ip_network('192.168.1.0/24').netmask)",
                  "str(m.ip_network('192.168.1.0/24').hostmask)", "[str(x) for x in m.ip_network('192.168.0.0/30').hosts()]",
                  "[str(x) for x in m.ip_network('192.168.0.0/24').subnets(prefixlen_diff=2)]", "str(m.ip_network('192.168.1.0/24').supernet())",
                  "[str(x) for x in m.collapse_addresses([m.ip_network('10.0.0.0/25'), m.ip_network('10.0.0.128/25'), m.ip_network('10.0.1.0/24')])]",
                  "[str(x) for x in m.summarize_address_range(m.ip_address('192.0.2.0'), m.ip_address('192.0.2.130'))]",
                  "[str(x) for x in m.summarize_address_range(m.ip_address('10.0.0.5'), m.ip_address('10.0.0.5'))]",
                  "[str(x) for x in m.summarize_address_range(m.ip_address('10.0.0.1'), m.ip_address('10.0.1.6'))]",
                  "[str(x) for x in m.summarize_address_range(m.ip_address('2001:db8::1'), m.ip_address('2001:db8::8'))]",
                  "_raises(lambda: list(m.summarize_address_range(m.ip_address('10.0.0.9'), m.ip_address('10.0.0.1'))))",
                  "[str(x) for x in m.ip_network('10.0.0.0/24').address_exclude(m.ip_network('10.0.0.64/26'))]", "m.ip_address('10.1.2.3').is_private",
                  "m.ip_address('8.8.8.8').is_global", "m.ip_address('127.0.0.1').is_loopback", "m.ip_address('224.0.0.1').is_multicast",
                  "m.ip_address('169.254.1.1').is_link_local", "str(m.ip_interface('192.168.1.5/24').network)", "m.ip_interface('192.168.1.5/24').with_netmask",
                  "m.ip_network('10.0.0.0/8').overlaps(m.ip_network('10.1.0.0/16'))", "m.ip_address('192.168.1.1').reverse_pointer",
                  "_raises(lambda: m.ip_address('256.1.1.1'))", "_raises(lambda: m.ip_network('10.0.0.1/24'))", "str(m.ip_network('10.0.0.1/24', strict=False))",
                  "str(m.ip_network('2001:db8::/32').broadcast_address)", "str(m.ip_address('2001:0db8:0000:0000:0000:0000:0000:0001'))",
                  "m.ip_network('2001:db8::/126').num_addresses", "[str(x) for x in m.ip_network('2001:db8::/126').hosts()]", "m.ip_address('::1').is_loopback",
                  "str(m.ip_address(3232235777))", "m.ip_address('1.2.3.4').packed", "m.IPv4Network('192.168.0.0/16').prefixlen",
                  "m.ip_network('10.0.0.0/24') < m.ip_network('10.0.1.0/24')"],
        "tasks": [("a", "fix2"), ("b", "implement")],
        "implement": {"b": "summarize_address_range"},
    },
    "string": {
        "calls": ["m.capwords('hello  wORLD foo')", "m.capwords('a-b c', '-')", "m.Template('$who likes ${what}ing').substitute(who='tim', what='kay')",
                  "m.Template('$$ cost $x').substitute(x=3)", "_raises(lambda: m.Template('$x').substitute())", "m.Template('$x and $y').safe_substitute(x=1)",
                  "m.Template('$x').safe_substitute({'x': 'a'}, x='b')", "m.Template('${a}b $c_d').get_identifiers()", "m.Template('$a $1').is_valid()",
                  "m.Template('$ a').safe_substitute()", "m.Formatter().format('{0} and {name}', 'x', name='y')",
                  "m.Formatter().format('{a.b}', a=type('o', (), {'b': 5}))", "m.Formatter().format('{0[1]}', ['p', 'q'])", "m.Formatter().format('{!r:>6}', 'ab')",
                  "list(m.Formatter().parse('a{b!r:>3}c{d}'))", "m.Formatter().vformat('{a}{b}', (), {'a': 1, 'b': 2})", "_raises(lambda: m.Formatter().format('{0}{}', 1))",
                  "m.Formatter().format('{}{}', 'a', 'b')", "m.Formatter().format('{{}} {x}', x=1)", "m.Template('$x-$y').substitute(x=1, y=2)",
                  "m.hexdigits", "m.Template('${x}y').substitute(x='q')", "m.Template('$x').substitute({'x': 7})"],
        "tasks": [("a", "fix1"), ("b", "fix3")],
    },
}

# first-line fault seeds (task -> seed), fixed here so the fixture is reproducible
NUM_FAULTS = {"fix1": 1, "fix2": 2, "fix3": 3, "implement": 0}

OPS = {
    ast.Lt: (rb"(?<![<>=!])<(?![<=])", b"<="), ast.LtE: (rb"<=", b"<"), ast.Gt: (rb"(?<![<>=!-])>(?![>=])", b">="),
    ast.GtE: (rb">=", b">"), ast.Eq: (rb"==", b"!="), ast.NotEq: (rb"!=", b"=="),
}
BIN = {ast.Add: (rb"(?<![+])\+(?![+=])", b"-"), ast.Sub: (rb"(?<![-])-(?![-=])", b"+"), ast.FloorDiv: (rb"//", b"%"),
       ast.Mod: (rb"%", b"//"), ast.Mult: (rb"(?<!\*)\*(?!\*)", b"//")}
BOOL = {ast.And: (rb"\band\b", b"or"), ast.Or: (rb"\bor\b", b"and")}


def load_source(module: str) -> bytes:
    mod = importlib.import_module(module)
    text = Path(inspect.getsourcefile(mod)).read_text(encoding="utf-8")
    if module == "bisect":
        text = re.sub(r"# Overwrite above definitions with a fast C implementation\ntry:\n    from _bisect import \*\nexcept ImportError:\n    pass\n", "", text)
    if module == "statistics":
        text = text.replace("# If available, use C implementation\ntry:\n    from _statistics import _normal_dist_inv_cdf\nexcept ImportError:\n    pass\n", "")
    assert "_bisect import" not in text and "from _statistics import" not in text
    return text.encode("utf-8")


def starts(src: bytes) -> list[int]:
    out, pos = [0], 0
    for line in src.split(b"\n"):
        pos += len(line) + 1
        out.append(pos)
    return out


def candidates(src: bytes) -> list[dict]:
    """Text mutants: dicts of start, end, new, func (qualified name), label."""
    tree = ast.parse(src)
    offs = starts(src)

    def at(line: int, col: int) -> int:
        return offs[line - 1] + col

    out: list[dict] = []

    def segment(a, b):
        return at(a.end_lineno, a.end_col_offset), at(b.lineno, b.col_offset)

    def add(lo, hi, rx, new, func, label):
        seg = src[lo:hi]
        hits = list(re.finditer(rx, seg))
        if len(hits) == 1 and b"#" not in seg:
            h = hits[0]
            out.append({"start": lo + h.start(), "end": lo + h.end(), "new": new, "func": func, "label": label})

    def walk(node, stack):
        func = ".".join(stack) if stack else None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stack = stack + [node.name]
            func = ".".join(stack) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else func
        if func and any(isinstance(node, t) for t in (ast.Compare, ast.BinOp, ast.BoolOp, ast.Constant)):
            if isinstance(node, ast.Compare):
                for i, op in enumerate(node.ops):
                    if type(op) in OPS:
                        left = node.left if i == 0 else node.comparators[i - 1]
                        lo, hi = segment(left, node.comparators[i])
                        add(lo, hi, OPS[type(op)][0], OPS[type(op)][1], func, "comparison")
            elif isinstance(node, ast.BinOp) and type(node.op) in BIN:
                lo, hi = segment(node.left, node.right)
                add(lo, hi, BIN[type(node.op)][0], BIN[type(node.op)][1], func, "arithmetic")
            elif isinstance(node, ast.BoolOp) and type(node.op) in BOOL:
                for a, b in zip(node.values, node.values[1:]):
                    lo, hi = segment(a, b)
                    add(lo, hi, BOOL[type(node.op)][0], BOOL[type(node.op)][1], func, "boolean")
            elif isinstance(node, ast.Constant) and type(node.value) is int:
                lo, hi = at(node.lineno, node.col_offset), at(node.end_lineno, node.end_col_offset)
                if re.fullmatch(rb"\d+", src[lo:hi]):
                    v = node.value
                    out.append({"start": lo, "end": hi, "new": str(v + 1 if (v < 2 or lo % 2) else v - 1).encode(), "func": func, "label": "constant"})
        for child in ast.iter_child_nodes(node):
            walk(child, stack)

    walk(tree, [])
    return out


def apply(src: bytes, edits: list[dict]) -> bytes:
    for e in sorted(edits, key=lambda e: -e["start"]):
        src = src[:e["start"]] + e["new"] + src[e["end"]:]
    return src


def stub(src: bytes, qualname: str) -> bytes:
    """Replace the body of a function (after its docstring) by `raise NotImplementedError`."""
    tree = ast.parse(src)
    lines = src.decode("utf-8").split("\n")
    parts = qualname.split(".")
    scope, target = tree, None
    for part in parts:
        target = next(n for n in ast.walk(scope) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
        scope = target
    body = target.body
    first = body[1] if isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) else body[0]
    new = lines[:first.lineno - 1] + [" " * first.col_offset + "raise NotImplementedError"] + lines[target.end_lineno:]
    return "\n".join(new).encode("utf-8")


def tests_text(module: str, spec: dict, goldens: list) -> str:
    head = f"import solution as m\n\n\ndef eq(got, want, what):\n    assert got == want, f\"{{what}} returned {{got!r}}, expected {{want!r}}\"\n\n\n{HELPERS}\n"
    if spec.get("helpers"):
        head += "\n" + spec["helpers"] + "\n"
    body = []
    for i, (expr, gold) in enumerate(zip(spec["calls"], goldens)):
        body.append(f"def test_{module}_{i:02d}():\n    eq(_plain({expr}), {gold!r}, {expr!r})\n")
    return head + "\n\n" + "\n\n".join(body)


def compute_goldens(module: str, spec: dict, src: bytes) -> list:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "solution.py"
        p.write_bytes(src)
        ns = {"__name__": "gold"}
        sp = importlib.util.spec_from_file_location("solution", p)
        mod = importlib.util.module_from_spec(sp)
        sys.modules["solution"] = mod
        sp.loader.exec_module(mod)
        ns["m"] = mod
        exec(HELPERS + (spec.get("helpers") or ""), ns)
        out = []
        for expr in spec["calls"]:
            val = ns["_plain"](eval(expr, ns))
            try:
                literal = ast.literal_eval(repr(val)) == val
            except (ValueError, SyntaxError):
                literal = False
            assert literal, (module, expr, val)          # a golden must be a plain literal that compares equal after repr
            out.append(val)
        del sys.modules["solution"]
        return out


def run_dir(d: Path, timeout: int = 8) -> tuple[int, int] | None:
    """(failed, passed) of the tests in directory d, None on timeout or crash."""
    try:
        done = subprocess.run([sys.executable, str(RUNNER), str(d)], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    last = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""
    if "collected 0 items" in done.stdout or "error" in last:
        return None
    failed = re.search(r"(\d+) failed", last)
    passed = re.search(r"(\d+) passed", last)
    return (int(failed.group(1)) if failed else 0, int(passed.group(1)) if passed else 0)


def trial(src: bytes, test_text: str) -> tuple[int, int] | None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "solution.py").write_bytes(src)
        (d / "test_solution.py").write_text(test_text)
        try:
            ast.parse(src)
        except SyntaxError:
            return None
        return run_dir(d)


def pick_faults(src: bytes, test_text: str, n: int, seed: int, avoid_funcs: set, avoid_starts: set) -> list[dict]:
    """n faults in n different functions, each killed alone by one to three tests. Functions and positions already used by the
    module's other task are avoided where the module allows it (small modules have few functions: then only positions differ)."""
    rng = random.Random(seed)
    cands = [c for c in candidates(src) if c["start"] not in avoid_starts]
    rng.shuffle(cands)
    chosen: list[dict] = []
    preferred = [c for c in cands if c["func"] not in avoid_funcs]
    fallback = [c for c in cands if c["func"] in avoid_funcs]
    sample = preferred + fallback
    pos = 0
    with cf.ThreadPoolExecutor(4) as ex:
        while pos < len(sample) and len(chosen) < n:
            chunk = sample[pos:pos + CAND_SAMPLE]
            pos += CAND_SAMPLE
            for c, res in zip(chunk, ex.map(lambda c: trial(apply(src, [c]), test_text), chunk)):
                if res is None or not 1 <= res[0] <= MAX_KILL:
                    continue
                if any(c["func"] == x["func"] for x in chosen):
                    continue
                chosen.append(c | {"killed": res[0]})
                if len(chosen) == n:
                    break
    if len(chosen) < n:
        raise RuntimeError(f"only {len(chosen)} of {n} faults found")
    return chosen


def build(out: Path) -> dict:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy(RUNNER, out / "run_tests.py")
    tasks, manifest = {}, {}
    task_seed = SEED_BASE
    for module, spec in SPECS.items():
        src = load_source(module)
        lines = src.count(b"\n") + 1
        goldens = compute_goldens(module, spec, src)
        test_text = tests_text(module, spec, goldens)
        ok = trial(src, test_text)
        assert ok and ok[0] == 0 and ok[1] == len(goldens) and len(goldens) >= 8, (module, ok)
        used: set = set()
        used_starts: set = set()
        for suffix, kind in spec["tasks"]:
            name = f"{module}_{suffix}"
            task_seed += 1
            if kind == "implement":
                target = spec["implement"][suffix]
                mutated = stub(src, target)
                res = trial(mutated, test_text)
                assert res and res[0] >= 2, (name, res)
                info = [{"function": target, "kind": "removed body"}]
                issue = (f"The body of {target} in solution.py (the {module} module, {lines} lines) was removed and now raises "
                         f"NotImplementedError. Implement it as its docstring describes.")
            else:
                n = NUM_FAULTS[kind]
                faults = pick_faults(src, test_text, n, task_seed, used, used_starts)
                mutated = apply(src, faults)
                res = trial(mutated, test_text)
                assert res and res[0] >= 1, (name, res)
                used |= {f["func"] for f in faults}
                used_starts |= {f["start"] for f in faults}
                info = [{"function": f["func"], "kind": f["label"], "tests_killed_alone": f["killed"]} for f in faults]
                issue = f"The {module} module (solution.py, {lines} lines) returns wrong results for some inputs, and tests fail."
            d = out / name
            d.mkdir()
            (d / "solution.py").write_bytes(mutated)
            (d / "test_solution.py").write_text(test_text)
            tasks[name] = {"issue": issue, "function": module, "kind": "implement" if kind == "implement" else "fix", "variant": kind}
            manifest[name] = {"module": module, "variant": kind, "lines": lines, "tests": len(goldens), "failing_at_start": res[0],
                              "changes": info}
    (out / "tasks.json").write_text(json.dumps(tasks, indent=1) + "\n")
    (out / "manifest.json").write_text(json.dumps({"python": sys.version.split()[0], "seed_base": SEED_BASE, "tasks": manifest}, indent=1) + "\n")
    return manifest


def check(out: Path) -> dict:
    """Offline validity of the committed fixture: every task fails at least one test; nothing hangs."""
    manifest = json.loads((out / "manifest.json").read_text())["tasks"]
    res = {}
    for name in sorted(manifest):
        r = run_dir(out / name)
        res[name] = r
        assert r is not None and r[0] >= 1, (name, r)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    if not a.check:
        build(out)
    res = check(out)
    print({k: v for k, v in res.items()})


if __name__ == "__main__":
    main()
