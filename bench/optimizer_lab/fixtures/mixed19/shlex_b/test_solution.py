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



def test_shlex_00():
    eq(_plain(m.split('a b  c')), ['a', 'b', 'c'], "m.split('a b  c')")


def test_shlex_01():
    eq(_plain(m.split('a "b c" d')), ['a', 'b c', 'd'], 'm.split(\'a "b c" d\')')


def test_shlex_02():
    eq(_plain(m.split("a 'b c' d")), ['a', 'b c', 'd'], 'm.split("a \'b c\' d")')


def test_shlex_03():
    eq(_plain(m.split('a\\ b c')), ['a b', 'c'], "m.split('a\\\\ b c')")


def test_shlex_04():
    eq(_plain(m.split('x # comment', comments=True)), ['x'], "m.split('x # comment', comments=True)")


def test_shlex_05():
    eq(_plain(m.split('x # comment')), ['x', '#', 'comment'], "m.split('x # comment')")


def test_shlex_06():
    eq(_plain(m.split('a"b c"d')), ['ab cd'], 'm.split(\'a"b c"d\')')


def test_shlex_07():
    eq(_plain(m.quote('abc')), 'abc', "m.quote('abc')")


def test_shlex_08():
    eq(_plain(m.quote('a b')), "'a b'", "m.quote('a b')")


def test_shlex_09():
    eq(_plain(m.quote("it's")), '\'it\'"\'"\'s\'', 'm.quote("it\'s")')


def test_shlex_10():
    eq(_plain(m.quote('')), "''", "m.quote('')")


def test_shlex_11():
    eq(_plain(m.join(['a', 'b c', "d'e"])), 'a \'b c\' \'d\'"\'"\'e\'', 'm.join([\'a\', \'b c\', "d\'e"])')


def test_shlex_12():
    eq(_plain(m.split('a "b \\" c" d')), ['a', 'b " c', 'd'], 'm.split(\'a "b \\\\" c" d\')')


def test_shlex_13():
    eq(_plain(m.split('a=1 b="2 3"')), ['a=1', 'b=2 3'], 'm.split(\'a=1 b="2 3"\')')


def test_shlex_14():
    eq(_plain(list(m.shlex('a;b c', punctuation_chars=True))), ['a', ';', 'b', 'c'], "list(m.shlex('a;b c', punctuation_chars=True))")


def test_shlex_15():
    eq(_plain(list(m.shlex('a && b | c', punctuation_chars=True))), ['a', '&&', 'b', '|', 'c'], "list(m.shlex('a && b | c', punctuation_chars=True))")


def test_shlex_16():
    eq(_plain(m.split("'a'\"b\"c")), ['abc'], 'm.split("\'a\'\\"b\\"c")')


def test_shlex_17():
    eq(_plain(m.split('a\\\nb')), ['a\nb'], "m.split('a\\\\\\nb')")


def test_shlex_18():
    eq(_plain(m.split('ab # c\nd', comments=True)), ['ab', 'd'], "m.split('ab # c\\nd', comments=True)")


def test_shlex_19():
    eq(_plain(list(m.shlex('a "b c" d', posix=False))), ['a', '"b c"', 'd'], 'list(m.shlex(\'a "b c" d\', posix=False))')


def test_shlex_20():
    eq(_plain(_raises(lambda: m.split('a "x'))), 'ValueError', '_raises(lambda: m.split(\'a "x\'))')


def test_shlex_21():
    eq(_plain(m.split('a\tb\nc')), ['a', 'b', 'c'], "m.split('a\\tb\\nc')")


def test_shlex_22():
    eq(_plain(m.split('')), [], "m.split('')")


def test_shlex_23():
    eq(_plain((lambda s: (s.push_token('x'), [s.get_token(), s.get_token(), s.get_token()])[1])(m.shlex('a b'))), ['x', 'a', 'b'], "(lambda s: (s.push_token('x'), [s.get_token(), s.get_token(), s.get_token()])[1])(m.shlex('a b'))")


def test_shlex_24():
    eq(_plain((lambda s: (s.push_source('a b'), [s.get_token() for _ in range(3)])[1])(m.shlex('c d'))), ['a', 'b', 'c'], "(lambda s: (s.push_source('a b'), [s.get_token() for _ in range(3)])[1])(m.shlex('c d'))")


def test_shlex_25():
    eq(_plain((lambda s: (s.get_token(), s.get_token(), s.lineno)[2])(m.shlex('a\nb\nc'))), 3, "(lambda s: (s.get_token(), s.get_token(), s.lineno)[2])(m.shlex('a\\nb\\nc'))")


def test_shlex_26():
    eq(_plain(list(m.shlex('a,b;c', punctuation_chars=True))), ['a', ',', 'b', ';', 'c'], "list(m.shlex('a,b;c', punctuation_chars=True))")


def test_shlex_27():
    eq(_plain(m.shlex('x', infile='f.txt').error_leader()), '"f.txt", line 1: ', "m.shlex('x', infile='f.txt').error_leader()")


def test_shlex_28():
    eq(_plain(m.shlex('x').error_leader('g', 7)), '"g", line 7: ', "m.shlex('x').error_leader('g', 7)")


def test_shlex_29():
    eq(_plain(list(m.shlex('a>>b 2>&1', punctuation_chars=True))), ['a', '>>', 'b', '2', '>&', '1'], "list(m.shlex('a>>b 2>&1', punctuation_chars=True))")


def test_shlex_30():
    eq(_plain((lambda s: [s.get_token(), s.get_token(), s.get_token()])(m.shlex('a \'b c\' d', posix=True))), ['a', 'b c', 'd'], "(lambda s: [s.get_token(), s.get_token(), s.get_token()])(m.shlex('a \\'b c\\' d', posix=True))")
