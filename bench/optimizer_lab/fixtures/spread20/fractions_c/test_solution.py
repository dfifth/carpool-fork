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



def test_fractions_00():
    eq(_plain(str(m.Fraction(3, 6))), '1/2', 'str(m.Fraction(3, 6))')


def test_fractions_01():
    eq(_plain(str(m.Fraction('1.25'))), '5/4', "str(m.Fraction('1.25'))")


def test_fractions_02():
    eq(_plain(str(m.Fraction('-3/9'))), '-1/3', "str(m.Fraction('-3/9'))")


def test_fractions_03():
    eq(_plain(str(m.Fraction(1.5))), '3/2', 'str(m.Fraction(1.5))')


def test_fractions_04():
    eq(_plain(str(m.Fraction(2, 3) + m.Fraction(1, 6))), '5/6', 'str(m.Fraction(2, 3) + m.Fraction(1, 6))')


def test_fractions_05():
    eq(_plain(str(m.Fraction(2, 3) - m.Fraction(1, 6))), '1/2', 'str(m.Fraction(2, 3) - m.Fraction(1, 6))')


def test_fractions_06():
    eq(_plain(str(m.Fraction(2, 3) * m.Fraction(3, 4))), '1/2', 'str(m.Fraction(2, 3) * m.Fraction(3, 4))')


def test_fractions_07():
    eq(_plain(str(m.Fraction(2, 3) / m.Fraction(4, 9))), '3/2', 'str(m.Fraction(2, 3) / m.Fraction(4, 9))')


def test_fractions_08():
    eq(_plain(str(m.Fraction(7, 2) // m.Fraction(1, 3))), '10', 'str(m.Fraction(7, 2) // m.Fraction(1, 3))')


def test_fractions_09():
    eq(_plain(str(m.Fraction(7, 2) % m.Fraction(1, 3))), '1/6', 'str(m.Fraction(7, 2) % m.Fraction(1, 3))')


def test_fractions_10():
    eq(_plain(str(m.Fraction(2, 3) ** 3)), '8/27', 'str(m.Fraction(2, 3) ** 3)')


def test_fractions_11():
    eq(_plain(str(m.Fraction(2, 3) ** -2)), '9/4', 'str(m.Fraction(2, 3) ** -2)')


def test_fractions_12():
    eq(_plain(m.Fraction(-7, 2).__floor__()), -4, 'm.Fraction(-7, 2).__floor__()')


def test_fractions_13():
    eq(_plain(m.Fraction(-7, 2).__ceil__()), -3, 'm.Fraction(-7, 2).__ceil__()')


def test_fractions_14():
    eq(_plain(round(m.Fraction(5, 2))), 2, 'round(m.Fraction(5, 2))')


def test_fractions_15():
    eq(_plain(str(round(m.Fraction(7, 3), 1))), '23/10', 'str(round(m.Fraction(7, 3), 1))')


def test_fractions_16():
    eq(_plain(m.Fraction(3, 4) < m.Fraction(4, 5)), True, 'm.Fraction(3, 4) < m.Fraction(4, 5)')


def test_fractions_17():
    eq(_plain(m.Fraction(1, 2) == 0.5), True, 'm.Fraction(1, 2) == 0.5')


def test_fractions_18():
    eq(_plain(hash(m.Fraction(3, 1)) == hash(3)), True, 'hash(m.Fraction(3, 1)) == hash(3)')


def test_fractions_19():
    eq(_plain(str(m.Fraction(1.1).limit_denominator(10))), '11/10', 'str(m.Fraction(1.1).limit_denominator(10))')


def test_fractions_20():
    eq(_plain(str(m.Fraction(355, 113).limit_denominator(50))), '22/7', 'str(m.Fraction(355, 113).limit_denominator(50))')


def test_fractions_21():
    eq(_plain(str(m.Fraction(3141592, 1000000).limit_denominator(100))), '311/99', 'str(m.Fraction(3141592, 1000000).limit_denominator(100))')


def test_fractions_22():
    eq(_plain(str(m.Fraction('1e-3'))), '1/1000', "str(m.Fraction('1e-3'))")


def test_fractions_23():
    eq(_plain(m.Fraction(7, 3).as_integer_ratio()), (7, 3), 'm.Fraction(7, 3).as_integer_ratio()')


def test_fractions_24():
    eq(_plain(format(m.Fraction(1, 3), '.4f')), '0.3333', "format(m.Fraction(1, 3), '.4f')")


def test_fractions_25():
    eq(_plain(str(m.Fraction.from_float(0.75))), '3/4', 'str(m.Fraction.from_float(0.75))')


def test_fractions_26():
    eq(_plain(m.Fraction(3, 4).is_integer()), False, 'm.Fraction(3, 4).is_integer()')


def test_fractions_27():
    eq(_plain(str(abs(m.Fraction(-3, 4)))), '3/4', 'str(abs(m.Fraction(-3, 4)))')


def test_fractions_28():
    eq(_plain(m.Fraction(-7, 3).__trunc__()), -2, 'm.Fraction(-7, 3).__trunc__()')


def test_fractions_29():
    eq(_plain(str(m.Fraction(-5, 7).limit_denominator(3))), '-2/3', 'str(m.Fraction(-5, 7).limit_denominator(3))')


def test_fractions_30():
    eq(_plain(str(m.Fraction(5, 7).limit_denominator(1))), '1', 'str(m.Fraction(5, 7).limit_denominator(1))')
