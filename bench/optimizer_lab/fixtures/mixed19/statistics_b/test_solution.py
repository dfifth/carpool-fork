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



def test_statistics_00():
    eq(_plain(m.mean([1, 2, 3, 4])), 2.5, 'm.mean([1, 2, 3, 4])')


def test_statistics_01():
    eq(_plain(m.mean([1.5, 2.5, 4])), 2.6666666666666665, 'm.mean([1.5, 2.5, 4])')


def test_statistics_02():
    eq(_plain(m.fmean([1, 2, 3.5])), 2.1666666666666665, 'm.fmean([1, 2, 3.5])')


def test_statistics_03():
    eq(_plain(m.fmean([1, 2, 3], [1, 2, 3])), 2.3333333333333335, 'm.fmean([1, 2, 3], [1, 2, 3])')


def test_statistics_04():
    eq(_plain(m.geometric_mean([1, 2, 4, 8])), 2.82842712474619, 'm.geometric_mean([1, 2, 4, 8])')


def test_statistics_05():
    eq(_plain(m.harmonic_mean([1, 2, 4])), 1.7142857142857142, 'm.harmonic_mean([1, 2, 4])')


def test_statistics_06():
    eq(_plain(m.harmonic_mean([2, 2, 2], [1, 2, 3])), 2.0, 'm.harmonic_mean([2, 2, 2], [1, 2, 3])')


def test_statistics_07():
    eq(_plain(m.median([3, 1, 2])), 2, 'm.median([3, 1, 2])')


def test_statistics_08():
    eq(_plain(m.median([4, 1, 3, 2])), 2.5, 'm.median([4, 1, 3, 2])')


def test_statistics_09():
    eq(_plain(m.median_low([4, 1, 3, 2])), 2, 'm.median_low([4, 1, 3, 2])')


def test_statistics_10():
    eq(_plain(m.median_high([4, 1, 3, 2])), 3, 'm.median_high([4, 1, 3, 2])')


def test_statistics_11():
    eq(_plain(m.median_grouped([1, 2, 2, 3, 4, 4, 4, 5])), 3.5, 'm.median_grouped([1, 2, 2, 3, 4, 4, 4, 5])')


def test_statistics_12():
    eq(_plain(m.mode([1, 1, 2, 3])), 1, 'm.mode([1, 1, 2, 3])')


def test_statistics_13():
    eq(_plain(m.multimode([1, 1, 2, 2, 3])), [1, 2], 'm.multimode([1, 1, 2, 2, 3])')


def test_statistics_14():
    eq(_plain(m.pvariance([1, 2, 3, 4, 5])), 2, 'm.pvariance([1, 2, 3, 4, 5])')


def test_statistics_15():
    eq(_plain(m.variance([1, 2, 3, 4, 5])), 2.5, 'm.variance([1, 2, 3, 4, 5])')


def test_statistics_16():
    eq(_plain(m.pstdev([2, 4, 4, 4, 5, 5, 7, 9])), 2.0, 'm.pstdev([2, 4, 4, 4, 5, 5, 7, 9])')


def test_statistics_17():
    eq(_plain(m.stdev([2, 4, 4, 4, 5, 5, 7, 9])), 2.138089935299395, 'm.stdev([2, 4, 4, 4, 5, 5, 7, 9])')


def test_statistics_18():
    eq(_plain(m.quantiles([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])), [2.75, 5.5, 8.25], 'm.quantiles([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])')


def test_statistics_19():
    eq(_plain(m.quantiles([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], n=4, method='inclusive')), [3.25, 5.5, 7.75], "m.quantiles([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], n=4, method='inclusive')")


def test_statistics_20():
    eq(_plain(m.quantiles(range(1, 12), n=5)), [2.4, 4.8, 7.2, 9.6], 'm.quantiles(range(1, 12), n=5)')


def test_statistics_21():
    eq(_plain(m.correlation([1, 2, 3, 4], [2, 4, 5, 9])), 0.9647638212377322, 'm.correlation([1, 2, 3, 4], [2, 4, 5, 9])')


def test_statistics_22():
    eq(_plain(m.covariance([1, 2, 3, 4], [2, 4, 5, 9])), 3.6666666666666665, 'm.covariance([1, 2, 3, 4], [2, 4, 5, 9])')


def test_statistics_23():
    eq(_plain(tuple(m.linear_regression([1, 2, 3, 4], [2, 4, 5, 9]))), (2.2, -0.5), 'tuple(m.linear_regression([1, 2, 3, 4], [2, 4, 5, 9]))')


def test_statistics_24():
    eq(_plain(m.NormalDist(10, 2).cdf(11)), 0.6914624612740131, 'm.NormalDist(10, 2).cdf(11)')


def test_statistics_25():
    eq(_plain(m.NormalDist(10, 2).pdf(11)), 0.17603266338214976, 'm.NormalDist(10, 2).pdf(11)')


def test_statistics_26():
    eq(_plain(m.NormalDist(10, 2).inv_cdf(0.8)), 11.68324246714583, 'm.NormalDist(10, 2).inv_cdf(0.8)')


def test_statistics_27():
    eq(_plain(repr(m.NormalDist(1, 1) + m.NormalDist(2, 2))), 'NormalDist(mu=3.0, sigma=2.23606797749979)', 'repr(m.NormalDist(1, 1) + m.NormalDist(2, 2))')


def test_statistics_28():
    eq(_plain(m.NormalDist.from_samples([1, 2, 3, 4]).stdev), 1.2909944487358056, 'm.NormalDist.from_samples([1, 2, 3, 4]).stdev')


def test_statistics_29():
    eq(_plain(m.NormalDist(0, 1).overlap(m.NormalDist(1, 1))), 0.6170750774519738, 'm.NormalDist(0, 1).overlap(m.NormalDist(1, 1))')


def test_statistics_30():
    eq(_plain(_raises(lambda: m.mean([]))), 'StatisticsError', '_raises(lambda: m.mean([]))')


def test_statistics_31():
    eq(_plain(_raises(lambda: m.stdev([1]))), 'StatisticsError', '_raises(lambda: m.stdev([1]))')
