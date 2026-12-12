from solution import lcm, moving_average, last_word, parse_int_list, compress, digit_sum, strip_prefix, wrap_index, most_common, percent


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


def test_lcm_0():
    eq(lcm(4, 6), 12, 'lcm(4, 6)')


def test_lcm_1():
    eq(lcm(0, 5), 0, 'lcm(0, 5)')


def test_lcm_2():
    eq(lcm(0, 0), 0, 'lcm(0, 0)')


def test_moving_average_0():
    eq(moving_average([1, 2, 3, 4], 2), [1.5, 2.5, 3.5], 'moving_average([1, 2, 3, 4], 2)')


def test_moving_average_1():
    eq(moving_average([2, 4, 6], 3), [4.0], 'moving_average([2, 4, 6], 3)')


def test_moving_average_2():
    eq(moving_average([1, 2, 3], 1), [1.0, 2.0, 3.0], 'moving_average([1, 2, 3], 1)')


def test_last_word_0():
    eq(last_word("hello world"), "world", 'last_word("hello world")')


def test_last_word_1():
    eq(last_word("one"), "one", 'last_word("one")')


def test_last_word_2():
    eq(last_word(""), "", 'last_word("")')


def test_parse_int_list_0():
    eq(parse_int_list("1,2,3"), [1, 2, 3], 'parse_int_list("1,2,3")')


def test_parse_int_list_1():
    eq(parse_int_list("1, 2, 3"), [1, 2, 3], 'parse_int_list("1, 2, 3")')


def test_parse_int_list_2():
    eq(parse_int_list("1,,2"), [1, 2], 'parse_int_list("1,,2")')


def test_compress_0():
    eq(compress("aaabcc"), "a3b1c2", 'compress("aaabcc")')


def test_compress_1():
    eq(compress(""), "", 'compress("")')


def test_compress_2():
    eq(compress("a"), "a1", 'compress("a")')


def test_compress_3():
    eq(compress("abc"), "a1b1c1", 'compress("abc")')


def test_compress_4():
    eq(compress("zzzz"), "z4", 'compress("zzzz")')


def test_digit_sum_0():
    eq(digit_sum(123), 6, 'digit_sum(123)')


def test_digit_sum_1():
    eq(digit_sum(0), 0, 'digit_sum(0)')


def test_digit_sum_2():
    eq(digit_sum(-123), 6, 'digit_sum(-123)')


def test_strip_prefix_0():
    eq(strip_prefix("prefix_name", "prefix_"), "name", 'strip_prefix("prefix_name", "prefix_")')


def test_strip_prefix_1():
    eq(strip_prefix("nothing", "x_"), "nothing", 'strip_prefix("nothing", "x_")')


def test_strip_prefix_2():
    eq(strip_prefix("aab", "a"), "ab", 'strip_prefix("aab", "a")')


def test_wrap_index_0():
    eq(wrap_index(5, 4), 1, 'wrap_index(5, 4)')


def test_wrap_index_1():
    eq(wrap_index(-1, 4), 3, 'wrap_index(-1, 4)')


def test_wrap_index_2():
    eq(wrap_index(-4, 4), 0, 'wrap_index(-4, 4)')


def test_most_common_0():
    eq(most_common([1, 2, 2, 3]), 2, 'most_common([1, 2, 2, 3])')


def test_most_common_1():
    eq(most_common([1, 2, 2, 1]), 1, 'most_common([1, 2, 2, 1])')


def test_most_common_2():
    eq(most_common(["x", "y", "z"]), "x", 'most_common(["x", "y", "z"])')


def test_percent_0():
    eq(percent(1, 3), 33.3, 'percent(1, 3)')


def test_percent_1():
    eq(percent(1, 2), 50.0, 'percent(1, 2)')


def test_percent_2():
    eq(percent(0, 5), 0.0, 'percent(0, 5)')

