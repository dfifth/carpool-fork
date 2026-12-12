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



def test_string_00():
    eq(_plain(m.capwords('hello  wORLD foo')), 'Hello World Foo', "m.capwords('hello  wORLD foo')")


def test_string_01():
    eq(_plain(m.capwords('a-b c', '-')), 'A-B c', "m.capwords('a-b c', '-')")


def test_string_02():
    eq(_plain(m.Template('$who likes ${what}ing').substitute(who='tim', what='kay')), 'tim likes kaying', "m.Template('$who likes ${what}ing').substitute(who='tim', what='kay')")


def test_string_03():
    eq(_plain(m.Template('$$ cost $x').substitute(x=3)), '$ cost 3', "m.Template('$$ cost $x').substitute(x=3)")


def test_string_04():
    eq(_plain(_raises(lambda: m.Template('$x').substitute())), 'KeyError', "_raises(lambda: m.Template('$x').substitute())")


def test_string_05():
    eq(_plain(m.Template('$x and $y').safe_substitute(x=1)), '1 and $y', "m.Template('$x and $y').safe_substitute(x=1)")


def test_string_06():
    eq(_plain(m.Template('$x').safe_substitute({'x': 'a'}, x='b')), 'b', "m.Template('$x').safe_substitute({'x': 'a'}, x='b')")


def test_string_07():
    eq(_plain(m.Template('${a}b $c_d').get_identifiers()), ['a', 'c_d'], "m.Template('${a}b $c_d').get_identifiers()")


def test_string_08():
    eq(_plain(m.Template('$a $1').is_valid()), False, "m.Template('$a $1').is_valid()")


def test_string_09():
    eq(_plain(m.Template('$ a').safe_substitute()), '$ a', "m.Template('$ a').safe_substitute()")


def test_string_10():
    eq(_plain(m.Formatter().format('{0} and {name}', 'x', name='y')), 'x and y', "m.Formatter().format('{0} and {name}', 'x', name='y')")


def test_string_11():
    eq(_plain(m.Formatter().format('{a.b}', a=type('o', (), {'b': 5}))), '5', "m.Formatter().format('{a.b}', a=type('o', (), {'b': 5}))")


def test_string_12():
    eq(_plain(m.Formatter().format('{0[1]}', ['p', 'q'])), 'q', "m.Formatter().format('{0[1]}', ['p', 'q'])")


def test_string_13():
    eq(_plain(m.Formatter().format('{!r:>6}', 'ab')), "  'ab'", "m.Formatter().format('{!r:>6}', 'ab')")


def test_string_14():
    eq(_plain(list(m.Formatter().parse('a{b!r:>3}c{d}'))), [('a', 'b', '>3', 'r'), ('c', 'd', '', None)], "list(m.Formatter().parse('a{b!r:>3}c{d}'))")


def test_string_15():
    eq(_plain(m.Formatter().vformat('{a}{b}', (), {'a': 1, 'b': 2})), '12', "m.Formatter().vformat('{a}{b}', (), {'a': 1, 'b': 2})")


def test_string_16():
    eq(_plain(_raises(lambda: m.Formatter().format('{0}{}', 1))), 'ValueError', "_raises(lambda: m.Formatter().format('{0}{}', 1))")


def test_string_17():
    eq(_plain(m.Formatter().format('{}{}', 'a', 'b')), 'ab', "m.Formatter().format('{}{}', 'a', 'b')")


def test_string_18():
    eq(_plain(m.Formatter().format('{{}} {x}', x=1)), '{} 1', "m.Formatter().format('{{}} {x}', x=1)")


def test_string_19():
    eq(_plain(m.Template('$x-$y').substitute(x=1, y=2)), '1-2', "m.Template('$x-$y').substitute(x=1, y=2)")


def test_string_20():
    eq(_plain(m.hexdigits), '0123456789abcdefABCDEF', 'm.hexdigits')


def test_string_21():
    eq(_plain(m.Template('${x}y').substitute(x='q')), 'qy', "m.Template('${x}y').substitute(x='q')")


def test_string_22():
    eq(_plain(m.Template('$x').substitute({'x': 7})), '7', "m.Template('$x').substitute({'x': 7})")
