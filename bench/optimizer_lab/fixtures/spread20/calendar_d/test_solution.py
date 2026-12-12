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



def test_calendar_00():
    eq(_plain(m.isleap(2000)), True, 'm.isleap(2000)')


def test_calendar_01():
    eq(_plain(m.isleap(1900)), False, 'm.isleap(1900)')


def test_calendar_02():
    eq(_plain(m.isleap(2024)), True, 'm.isleap(2024)')


def test_calendar_03():
    eq(_plain(m.leapdays(1900, 2025)), 31, 'm.leapdays(1900, 2025)')


def test_calendar_04():
    eq(_plain(m.leapdays(2001, 2005)), 1, 'm.leapdays(2001, 2005)')


def test_calendar_05():
    eq(_plain(m.weekday(2024, 2, 29)), 3, 'm.weekday(2024, 2, 29)')


def test_calendar_06():
    eq(_plain(m.weekday(2000, 1, 1)), 5, 'm.weekday(2000, 1, 1)')


def test_calendar_07():
    eq(_plain(m.monthrange(2024, 2)), (3, 29), 'm.monthrange(2024, 2)')


def test_calendar_08():
    eq(_plain(m.monthrange(2023, 12)), (4, 31), 'm.monthrange(2023, 12)')


def test_calendar_09():
    eq(_plain(m.monthrange(2021, 2)), (0, 28), 'm.monthrange(2021, 2)')


def test_calendar_10():
    eq(_plain(m.timegm((2024, 2, 29, 12, 30, 15))), 1709209815, 'm.timegm((2024, 2, 29, 12, 30, 15))')


def test_calendar_11():
    eq(_plain(m.timegm((1970, 1, 1, 0, 0, 0))), 0, 'm.timegm((1970, 1, 1, 0, 0, 0))')


def test_calendar_12():
    eq(_plain(list(m.Calendar(0).itermonthdays(2024, 2))), [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 0, 0, 0], 'list(m.Calendar(0).itermonthdays(2024, 2))')


def test_calendar_13():
    eq(_plain(list(m.Calendar(6).itermonthdays(2023, 10))), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0, 0, 0, 0], 'list(m.Calendar(6).itermonthdays(2023, 10))')


def test_calendar_14():
    eq(_plain(list(m.Calendar(0).itermonthdays2(2024, 3))[:10]), [(0, 0), (0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6), (4, 0), (5, 1), (6, 2)], 'list(m.Calendar(0).itermonthdays2(2024, 3))[:10]')


def test_calendar_15():
    eq(_plain(m.Calendar(6).monthdayscalendar(2023, 10)), [[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14], [15, 16, 17, 18, 19, 20, 21], [22, 23, 24, 25, 26, 27, 28], [29, 30, 31, 0, 0, 0, 0]], 'm.Calendar(6).monthdayscalendar(2023, 10)')


def test_calendar_16():
    eq(_plain(m.Calendar(0).monthdatescalendar(2024, 2)[0][0].isoformat()), '2024-01-29', 'm.Calendar(0).monthdatescalendar(2024, 2)[0][0].isoformat()')


def test_calendar_17():
    eq(_plain(list(m.Calendar(2).iterweekdays())), [2, 3, 4, 5, 6, 0, 1], 'list(m.Calendar(2).iterweekdays())')


def test_calendar_18():
    eq(_plain(m.Calendar(0).yeardayscalendar(2024, 3)[0][1]), [[0, 0, 0, 1, 2, 3, 4], [5, 6, 7, 8, 9, 10, 11], [12, 13, 14, 15, 16, 17, 18], [19, 20, 21, 22, 23, 24, 25], [26, 27, 28, 29, 0, 0, 0]], 'm.Calendar(0).yeardayscalendar(2024, 3)[0][1]')


def test_calendar_19():
    eq(_plain(list(m.Calendar(3).itermonthdays3(2024, 2))[:5]), [(2024, 2, 1), (2024, 2, 2), (2024, 2, 3), (2024, 2, 4), (2024, 2, 5)], 'list(m.Calendar(3).itermonthdays3(2024, 2))[:5]')


def test_calendar_20():
    eq(_plain(list(m.Calendar(0).itermonthdays4(2024, 2))[:4]), [(2024, 1, 29, 0), (2024, 1, 30, 1), (2024, 1, 31, 2), (2024, 2, 1, 3)], 'list(m.Calendar(0).itermonthdays4(2024, 2))[:4]')


def test_calendar_21():
    eq(_plain(m.Calendar(0).monthdays2calendar(2025, 1)[0]), [(0, 0), (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)], 'm.Calendar(0).monthdays2calendar(2025, 1)[0]')


def test_calendar_22():
    eq(_plain(m.monthcalendar(2024, 2)[0]), [0, 0, 0, 1, 2, 3, 4], 'm.monthcalendar(2024, 2)[0]')


def test_calendar_23():
    eq(_plain(m.TextCalendar(6).formatmonth(2024, 2, w=2, l=1)), '   February 2024\nSu Mo Tu We Th Fr Sa\n             1  2  3\n 4  5  6  7  8  9 10\n11 12 13 14 15 16 17\n18 19 20 21 22 23 24\n25 26 27 28 29\n', 'm.TextCalendar(6).formatmonth(2024, 2, w=2, l=1)')


def test_calendar_24():
    eq(_plain(_raises(lambda: m.monthrange(2024, 13))), 'IllegalMonthError', '_raises(lambda: m.monthrange(2024, 13))')


def test_calendar_25():
    eq(_plain(m.weekday(1969, 7, 20)), 6, 'm.weekday(1969, 7, 20)')


def test_calendar_26():
    eq(_plain(m.weekday(10000, 1, 1)), 5, 'm.weekday(10000, 1, 1)')


def test_calendar_27():
    eq(_plain(m.leapdays(2000, 2000)), 0, 'm.leapdays(2000, 2000)')


def test_calendar_28():
    eq(_plain(m.monthrange(2000, 2)), (1, 29), 'm.monthrange(2000, 2)')


def test_calendar_29():
    eq(_plain(m.monthrange(1900, 2)), (3, 28), 'm.monthrange(1900, 2)')
