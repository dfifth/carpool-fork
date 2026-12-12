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



def test_colorsys_00():
    eq(_plain(m.rgb_to_yiq(0.2, 0.4, 0.4)), (0.33999999999999997, -0.11979999999999999, -0.04259999999999996), 'm.rgb_to_yiq(0.2, 0.4, 0.4)')


def test_colorsys_01():
    eq(_plain(m.rgb_to_yiq(1, 0, 0)), (0.3, 0.599, 0.21299999999999997), 'm.rgb_to_yiq(1, 0, 0)')


def test_colorsys_02():
    eq(_plain(m.yiq_to_rgb(0.5, 0.1, -0.1)), (0.5323325635103926, 0.5360903432888402, 0.2182448036951501), 'm.yiq_to_rgb(0.5, 0.1, -0.1)')


def test_colorsys_03():
    eq(_plain(m.yiq_to_rgb(0.9, 0.3, 0.2)), (1.0, 0.6904254902728304, 0.9092378752886837), 'm.yiq_to_rgb(0.9, 0.3, 0.2)')


def test_colorsys_04():
    eq(_plain(m.rgb_to_hls(0.2, 0.4, 0.4)), (0.5, 0.30000000000000004, 0.3333333333333333), 'm.rgb_to_hls(0.2, 0.4, 0.4)')


def test_colorsys_05():
    eq(_plain(m.rgb_to_hls(0.8, 0.1, 0.3)), (0.9523809523809523, 0.45, 0.7777777777777778), 'm.rgb_to_hls(0.8, 0.1, 0.3)')


def test_colorsys_06():
    eq(_plain(m.rgb_to_hls(0.5, 0.5, 0.5)), (0.0, 0.5, 0.0), 'm.rgb_to_hls(0.5, 0.5, 0.5)')


def test_colorsys_07():
    eq(_plain(m.rgb_to_hls(0.3, 0.9, 0.2)), (0.30952380952380953, 0.55, 0.7777777777777776), 'm.rgb_to_hls(0.3, 0.9, 0.2)')


def test_colorsys_08():
    eq(_plain(m.hls_to_rgb(0.5, 0.4, 0.3)), (0.28, 0.52, 0.52), 'm.hls_to_rgb(0.5, 0.4, 0.3)')


def test_colorsys_09():
    eq(_plain(m.hls_to_rgb(0.1, 0.7, 0.9)), (0.9700000000000001, 0.754, 0.4299999999999998), 'm.hls_to_rgb(0.1, 0.7, 0.9)')


def test_colorsys_10():
    eq(_plain(m.hls_to_rgb(0.9, 0.2, 0.0)), (0.2, 0.2, 0.2), 'm.hls_to_rgb(0.9, 0.2, 0.0)')


def test_colorsys_11():
    eq(_plain(m.rgb_to_hsv(0.2, 0.4, 0.4)), (0.5, 0.5, 0.4), 'm.rgb_to_hsv(0.2, 0.4, 0.4)')


def test_colorsys_12():
    eq(_plain(m.rgb_to_hsv(0.9, 0.3, 0.1)), (0.04166666666666665, 0.888888888888889, 0.9), 'm.rgb_to_hsv(0.9, 0.3, 0.1)')


def test_colorsys_13():
    eq(_plain(m.rgb_to_hsv(0.0, 0.0, 0.0)), (0.0, 0.0, 0.0), 'm.rgb_to_hsv(0.0, 0.0, 0.0)')


def test_colorsys_14():
    eq(_plain(m.hsv_to_rgb(0.5, 0.4, 0.9)), (0.54, 0.9, 0.9), 'm.hsv_to_rgb(0.5, 0.4, 0.9)')


def test_colorsys_15():
    eq(_plain(m.hsv_to_rgb(0.05, 0.9, 0.8)), (0.8, 0.296, 0.07999999999999999), 'm.hsv_to_rgb(0.05, 0.9, 0.8)')


def test_colorsys_16():
    eq(_plain(m.hsv_to_rgb(0.7, 0.2, 0.4)), (0.33599999999999997, 0.32000000000000006, 0.4), 'm.hsv_to_rgb(0.7, 0.2, 0.4)')


def test_colorsys_17():
    eq(_plain(m.hsv_to_rgb(0.99, 0.5, 0.5)), (0.5, 0.25, 0.2650000000000001), 'm.hsv_to_rgb(0.99, 0.5, 0.5)')


def test_colorsys_18():
    eq(_plain(m.hsv_to_rgb(0.2, 0.6, 0.7)), (0.6159999999999999, 0.7, 0.27999999999999997), 'm.hsv_to_rgb(0.2, 0.6, 0.7)')


def test_colorsys_19():
    eq(_plain(m.hsv_to_rgb(0.4, 0.3, 0.6)), (0.42, 0.6, 0.492), 'm.hsv_to_rgb(0.4, 0.3, 0.6)')
