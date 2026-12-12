from solution import snake_to_camel, percent, interleave, lcm, digit_sum, common_items, invert_dict, is_balanced, truncate, range_sum


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


def test_snake_to_camel_0():
    eq(snake_to_camel("make_it_so"), "makeItSo", 'snake_to_camel("make_it_so")')


def test_snake_to_camel_1():
    eq(snake_to_camel("word"), "word", 'snake_to_camel("word")')


def test_snake_to_camel_2():
    eq(snake_to_camel("a_b"), "aB", 'snake_to_camel("a_b")')


def test_percent_0():
    eq(percent(1, 3), 33.3, 'percent(1, 3)')


def test_percent_1():
    eq(percent(1, 2), 50.0, 'percent(1, 2)')


def test_percent_2():
    eq(percent(0, 5), 0.0, 'percent(0, 5)')


def test_interleave_0():
    eq(interleave([1, 2], [3, 4]), [1, 3, 2, 4], 'interleave([1, 2], [3, 4])')


def test_interleave_1():
    eq(interleave([1, 2, 3], [9]), [1, 9, 2, 3], 'interleave([1, 2, 3], [9])')


def test_interleave_2():
    eq(interleave([], [1, 2]), [1, 2], 'interleave([], [1, 2])')


def test_lcm_0():
    eq(lcm(4, 6), 12, 'lcm(4, 6)')


def test_lcm_1():
    eq(lcm(0, 5), 0, 'lcm(0, 5)')


def test_lcm_2():
    eq(lcm(0, 0), 0, 'lcm(0, 0)')


def test_digit_sum_0():
    eq(digit_sum(123), 6, 'digit_sum(123)')


def test_digit_sum_1():
    eq(digit_sum(0), 0, 'digit_sum(0)')


def test_digit_sum_2():
    eq(digit_sum(-123), 6, 'digit_sum(-123)')


def test_digit_sum_3():
    eq(digit_sum(999), 27, 'digit_sum(999)')


def test_digit_sum_4():
    eq(digit_sum(-5), 5, 'digit_sum(-5)')


def test_common_items_0():
    eq(common_items([1, 2, 3], [2, 3, 4]), [2, 3], 'common_items([1, 2, 3], [2, 3, 4])')


def test_common_items_1():
    eq(common_items([1, 2, 2, 3], [2, 3]), [2, 3], 'common_items([1, 2, 2, 3], [2, 3])')


def test_common_items_2():
    eq(common_items([], [1]), [], 'common_items([], [1])')


def test_invert_dict_0():
    eq(invert_dict({"a": 1, "b": 2}), {1: ["a"], 2: ["b"]}, 'invert_dict({"a": 1, "b": 2})')


def test_invert_dict_1():
    eq(invert_dict({"a": 1, "b": 1}), {1: ["a", "b"]}, 'invert_dict({"a": 1, "b": 1})')


def test_invert_dict_2():
    eq(invert_dict({}), {}, 'invert_dict({})')


def test_is_balanced_0():
    eq(is_balanced("([]{})"), True, 'is_balanced("([]{})")')


def test_is_balanced_1():
    eq(is_balanced("([)]"), False, 'is_balanced("([)]")')


def test_is_balanced_2():
    eq(is_balanced(""), True, 'is_balanced("")')


def test_truncate_0():
    eq(truncate("hello world", 8), "hello...", 'truncate("hello world", 8)')


def test_truncate_1():
    eq(truncate("hi", 8), "hi", 'truncate("hi", 8)')


def test_truncate_2():
    eq(truncate("exactly8", 8), "exactly8", 'truncate("exactly8", 8)')


def test_range_sum_0():
    eq(range_sum(1, 4), 10, 'range_sum(1, 4)')


def test_range_sum_1():
    eq(range_sum(3, 3), 3, 'range_sum(3, 3)')


def test_range_sum_2():
    eq(range_sum(0, 0), 0, 'range_sum(0, 0)')

