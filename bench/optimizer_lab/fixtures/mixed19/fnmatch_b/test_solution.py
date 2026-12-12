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



def test_fnmatch_00():
    eq(_plain(m.fnmatch('foo.txt', '*.txt')), True, "m.fnmatch('foo.txt', '*.txt')")


def test_fnmatch_01():
    eq(_plain(m.fnmatch('foo.txt', 'f?o.*')), True, "m.fnmatch('foo.txt', 'f?o.*')")


def test_fnmatch_02():
    eq(_plain(m.fnmatch('Foo.TXT', 'foo.txt')), False, "m.fnmatch('Foo.TXT', 'foo.txt')")


def test_fnmatch_03():
    eq(_plain(m.fnmatchcase('Foo', 'foo')), False, "m.fnmatchcase('Foo', 'foo')")


def test_fnmatch_04():
    eq(_plain(m.fnmatch('a1', 'a[0-9]')), True, "m.fnmatch('a1', 'a[0-9]')")


def test_fnmatch_05():
    eq(_plain(m.fnmatch('ab', 'a[!0-9]')), True, "m.fnmatch('ab', 'a[!0-9]')")


def test_fnmatch_06():
    eq(_plain(m.fnmatch('a-', 'a[a-]')), True, "m.fnmatch('a-', 'a[a-]')")


def test_fnmatch_07():
    eq(_plain(m.fnmatch('dir/file', 'dir/*')), True, "m.fnmatch('dir/file', 'dir/*')")


def test_fnmatch_08():
    eq(_plain(m.filter(['a.py', 'b.txt', 'c.py'], '*.py')), ['a.py', 'c.py'], "m.filter(['a.py', 'b.txt', 'c.py'], '*.py')")


def test_fnmatch_09():
    eq(_plain(m.filter(['A.PY', 'b.py'], '*.py')), ['b.py'], "m.filter(['A.PY', 'b.py'], '*.py')")


def test_fnmatch_10():
    eq(_plain(m.translate('*.py')), '(?s:.*\\.py)\\Z', "m.translate('*.py')")


def test_fnmatch_11():
    eq(_plain(m.translate('a?[x-z]b*')), '(?s:a.[x-z]b.*)\\Z', "m.translate('a?[x-z]b*')")


def test_fnmatch_12():
    eq(_plain(m.translate('[!abc]x')), '(?s:[^abc]x)\\Z', "m.translate('[!abc]x')")


def test_fnmatch_13():
    eq(_plain(m.translate('[]x]')), '(?s:[]x])\\Z', "m.translate('[]x]')")


def test_fnmatch_14():
    eq(_plain(m.translate('a**b*c')), '(?s:a(?>.*?b).*c)\\Z', "m.translate('a**b*c')")


def test_fnmatch_15():
    eq(_plain(m.translate('[a-c-e]')), '(?s:[a-c\\-e])\\Z', "m.translate('[a-c-e]')")


def test_fnmatch_16():
    eq(_plain(m.fnmatchcase('a\\b', 'a\\b')), True, "m.fnmatchcase('a\\\\b', 'a\\\\b')")


def test_fnmatch_17():
    eq(_plain(m.fnmatch('x', '[')), False, "m.fnmatch('x', '[')")


def test_fnmatch_18():
    eq(_plain(m.fnmatch('ab', '*b')), True, "m.fnmatch('ab', '*b')")


def test_fnmatch_19():
    eq(_plain(m.fnmatch('', '*')), True, "m.fnmatch('', '*')")


def test_fnmatch_20():
    eq(_plain(m.fnmatch('abc', 'a*c*')), True, "m.fnmatch('abc', 'a*c*')")
