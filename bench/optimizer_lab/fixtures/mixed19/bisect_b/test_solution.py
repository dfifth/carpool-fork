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



def test_bisect_00():
    eq(_plain(m.bisect_right([1, 2, 2, 3], 2)), 3, 'm.bisect_right([1, 2, 2, 3], 2)')


def test_bisect_01():
    eq(_plain(m.bisect_left([1, 2, 2, 3], 2)), 1, 'm.bisect_left([1, 2, 2, 3], 2)')


def test_bisect_02():
    eq(_plain(m.bisect_right([1, 2, 2, 3], 0)), 0, 'm.bisect_right([1, 2, 2, 3], 0)')


def test_bisect_03():
    eq(_plain(m.bisect_left([1, 2, 2, 3], 4)), 4, 'm.bisect_left([1, 2, 2, 3], 4)')


def test_bisect_04():
    eq(_plain(m.bisect_right([1, 3, 5, 7, 9], 6, 1, 4)), 3, 'm.bisect_right([1, 3, 5, 7, 9], 6, 1, 4)')


def test_bisect_05():
    eq(_plain(m.bisect_left([1, 3, 5, 7, 9], 5, 2)), 2, 'm.bisect_left([1, 3, 5, 7, 9], 5, 2)')


def test_bisect_06():
    eq(_plain(m.bisect_right(['a', 'bb', 'ccc'], 2, key=len)), 2, "m.bisect_right(['a', 'bb', 'ccc'], 2, key=len)")


def test_bisect_07():
    eq(_plain(m.bisect_left([(1, 'a'), (2, 'b')], 2, key=lambda t: t[0])), 1, "m.bisect_left([(1, 'a'), (2, 'b')], 2, key=lambda t: t[0])")


def test_bisect_08():
    eq(_plain(m.bisect_left([1, 2, 3, 4, 5], 3, 0, 2)), 2, 'm.bisect_left([1, 2, 3, 4, 5], 3, 0, 2)')


def test_bisect_09():
    eq(_plain(m.bisect_right([1, 2, 3, 4, 5], 3, 3)), 3, 'm.bisect_right([1, 2, 3, 4, 5], 3, 3)')


def test_bisect_10():
    eq(_plain((lambda a: (m.insort_right(a, 3), a)[1])([1, 2, 4])), [1, 2, 3, 4], '(lambda a: (m.insort_right(a, 3), a)[1])([1, 2, 4])')


def test_bisect_11():
    eq(_plain((lambda a: (m.insort_left(a, (3, 'x'), key=lambda t: t[0]), a)[1])([(1, 'a'), (3, 'b'), (5, 'c')])), [(1, 'a'), (3, 'x'), (3, 'b'), (5, 'c')], "(lambda a: (m.insort_left(a, (3, 'x'), key=lambda t: t[0]), a)[1])([(1, 'a'), (3, 'b'), (5, 'c')])")


def test_bisect_12():
    eq(_plain((lambda a: (m.insort_right(a, (3, 'x'), key=lambda t: t[0]), a)[1])([(1, 'a'), (3, 'b'), (5, 'c')])), [(1, 'a'), (3, 'b'), (3, 'x'), (5, 'c')], "(lambda a: (m.insort_right(a, (3, 'x'), key=lambda t: t[0]), a)[1])([(1, 'a'), (3, 'b'), (5, 'c')])")


def test_bisect_13():
    eq(_plain((lambda a: (m.insort_left(a, 0, 1, 2), a)[1])([5, 6, 7])), [5, 0, 6, 7], '(lambda a: (m.insort_left(a, 0, 1, 2), a)[1])([5, 6, 7])')


def test_bisect_14():
    eq(_plain(_raises(lambda: m.bisect_left([1, 2], 1, -1))), 'ValueError', '_raises(lambda: m.bisect_left([1, 2], 1, -1))')


def test_bisect_15():
    eq(_plain(m.bisect_right([], 5)), 0, 'm.bisect_right([], 5)')


def test_bisect_16():
    eq(_plain(m.bisect_left([1], 1)), 0, 'm.bisect_left([1], 1)')


def test_bisect_17():
    eq(_plain(m.bisect([1, 2, 2], 2)), 3, 'm.bisect([1, 2, 2], 2)')


def test_bisect_18():
    eq(_plain(m.bisect_right([1, 2, 3, 4, 5, 6], 4, 2, 5)), 4, 'm.bisect_right([1, 2, 3, 4, 5, 6], 4, 2, 5)')


def test_bisect_19():
    eq(_plain(m.bisect_left([10, 20, 30], 25, key=lambda x: x)), 2, 'm.bisect_left([10, 20, 30], 25, key=lambda x: x)')
