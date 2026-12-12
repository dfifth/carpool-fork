import solution as m


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


def _raises(fn):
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



def test_difflib_00():
    eq(_plain(round(m.SequenceMatcher(None, 'abcd', 'bcde').ratio(), 6)), 0.75, "round(m.SequenceMatcher(None, 'abcd', 'bcde').ratio(), 6)")


def test_difflib_01():
    eq(_plain([tuple(b) for b in m.SequenceMatcher(None, 'abcd', 'bcde').get_matching_blocks()]), [(1, 0, 3), (4, 4, 0)], "[tuple(b) for b in m.SequenceMatcher(None, 'abcd', 'bcde').get_matching_blocks()]")


def test_difflib_02():
    eq(_plain(m.SequenceMatcher(None, 'qabxcd', 'abycdf').get_opcodes()), [('delete', 0, 1, 0, 0), ('equal', 1, 3, 0, 2), ('replace', 3, 4, 2, 3), ('equal', 4, 6, 3, 5), ('insert', 6, 6, 5, 6)], "m.SequenceMatcher(None, 'qabxcd', 'abycdf').get_opcodes()")


def test_difflib_03():
    eq(_plain(round(m.SequenceMatcher(lambda c: c == ' ', 'a b c', 'abc').ratio(), 6)), 0.75, "round(m.SequenceMatcher(lambda c: c == ' ', 'a b c', 'abc').ratio(), 6)")


def test_difflib_04():
    eq(_plain(tuple(m.SequenceMatcher(None, 'abxcd', 'xcdab').find_longest_match(0, 5, 0, 5))), (2, 0, 3), "tuple(m.SequenceMatcher(None, 'abxcd', 'xcdab').find_longest_match(0, 5, 0, 5))")


def test_difflib_05():
    eq(_plain(m.get_close_matches('appel', ['ape', 'apple', 'peach', 'puppy'])), ['apple', 'ape'], "m.get_close_matches('appel', ['ape', 'apple', 'peach', 'puppy'])")


def test_difflib_06():
    eq(_plain(m.get_close_matches('wheel', ['wheeler', 'wheat', 'wheel'], n=2, cutoff=0.5)), ['wheel', 'wheeler'], "m.get_close_matches('wheel', ['wheeler', 'wheat', 'wheel'], n=2, cutoff=0.5)")


def test_difflib_07():
    eq(_plain(m.get_close_matches('zzz', ['abc', 'def'])), [], "m.get_close_matches('zzz', ['abc', 'def'])")


def test_difflib_08():
    eq(_plain(list(m.unified_diff(['a\n', 'b\n', 'c\n'], ['a\n', 'x\n', 'c\n'], 'f1', 'f2'))), ['--- f1\n', '+++ f2\n', '@@ -1,3 +1,3 @@\n', ' a\n', '-b\n', '+x\n', ' c\n'], "list(m.unified_diff(['a\\n', 'b\\n', 'c\\n'], ['a\\n', 'x\\n', 'c\\n'], 'f1', 'f2'))")


def test_difflib_09():
    eq(_plain(list(m.context_diff(['a\n', 'b\n', 'c\n'], ['a\n', 'x\n', 'c\n'], 'f1', 'f2'))), ['*** f1\n', '--- f2\n', '***************\n', '*** 1,3 ****\n', '  a\n', '! b\n', '  c\n', '--- 1,3 ----\n', '  a\n', '! x\n', '  c\n'], "list(m.context_diff(['a\\n', 'b\\n', 'c\\n'], ['a\\n', 'x\\n', 'c\\n'], 'f1', 'f2'))")


def test_difflib_10():
    eq(_plain(list(m.ndiff(['one\n', 'two\n'], ['ore\n', 'tree\n']))), ['- one\n', '?  ^\n', '+ ore\n', '?  ^\n', '- two\n', '+ tree\n'], "list(m.ndiff(['one\\n', 'two\\n'], ['ore\\n', 'tree\\n']))")


def test_difflib_11():
    eq(_plain(''.join(m.restore(m.ndiff(['one\n', 'two\n'], ['ore\n', 'tree\n']), 1))), 'one\ntwo\n', "''.join(m.restore(m.ndiff(['one\\n', 'two\\n'], ['ore\\n', 'tree\\n']), 1))")


def test_difflib_12():
    eq(_plain(m.IS_LINE_JUNK('  \n')), True, "m.IS_LINE_JUNK('  \\n')")


def test_difflib_13():
    eq(_plain(m.IS_CHARACTER_JUNK(' ')), True, "m.IS_CHARACTER_JUNK(' ')")


def test_difflib_14():
    eq(_plain(round(m.SequenceMatcher(None, 'abc', 'abd').quick_ratio(), 6)), 0.666667, "round(m.SequenceMatcher(None, 'abc', 'abd').quick_ratio(), 6)")


def test_difflib_15():
    eq(_plain(list(m.Differ().compare(['a\n'], ['b\n']))), ['- a\n', '+ b\n'], "list(m.Differ().compare(['a\\n'], ['b\\n']))")


def test_difflib_16():
    eq(_plain(round(m.SequenceMatcher(None, 'private Thread currentThread;', 'private volatile Thread currentThread;').ratio(), 6)), 0.865672, "round(m.SequenceMatcher(None, 'private Thread currentThread;', 'private volatile Thread currentThread;').ratio(), 6)")


def test_difflib_17():
    eq(_plain(m.SequenceMatcher(None, [1, 2, 3], [1, 3, 4]).get_opcodes()), [('equal', 0, 1, 0, 1), ('delete', 1, 2, 1, 1), ('equal', 2, 3, 1, 2), ('insert', 3, 3, 2, 3)], 'm.SequenceMatcher(None, [1, 2, 3], [1, 3, 4]).get_opcodes()')


def test_difflib_18():
    eq(_plain(list(m.SequenceMatcher(None, list('abcdefghij'), list('abcXefgYij')).get_grouped_opcodes(1))), [[('equal', 2, 3, 2, 3), ('replace', 3, 4, 3, 4), ('equal', 4, 5, 4, 5)], [('equal', 6, 7, 6, 7), ('replace', 7, 8, 7, 8), ('equal', 8, 9, 8, 9)]], "list(m.SequenceMatcher(None, list('abcdefghij'), list('abcXefgYij')).get_grouped_opcodes(1))")


def test_difflib_19():
    eq(_plain(list(m.unified_diff(['a\n', 'b\n', 'c\n', 'd\n'], ['a\n', 'b\n', 'X\n', 'd\n'], n=0))), ['--- \n', '+++ \n', '@@ -3 +3 @@\n', '-c\n', '+X\n'], "list(m.unified_diff(['a\\n', 'b\\n', 'c\\n', 'd\\n'], ['a\\n', 'b\\n', 'X\\n', 'd\\n'], n=0))")


def test_difflib_20():
    eq(_plain(round(m.SequenceMatcher(None, 'a' * 250 + 'b', 'a' * 250 + 'c').ratio(), 6)), 0.996016, "round(m.SequenceMatcher(None, 'a' * 250 + 'b', 'a' * 250 + 'c').ratio(), 6)")


def test_difflib_21():
    eq(_plain(m.get_close_matches('word', ['wor', 'words', 'wood', 'ward'], n=3)), ['words', 'wor', 'wood'], "m.get_close_matches('word', ['wor', 'words', 'wood', 'ward'], n=3)")
