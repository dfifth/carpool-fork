from solution import invert_dict, is_balanced, digit_sum, range_sum, strip_prefix, normalize_scores, most_common, percent, first_unique_char, transpose


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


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


def test_digit_sum_0():
    eq(digit_sum(123), 6, 'digit_sum(123)')


def test_digit_sum_1():
    eq(digit_sum(0), 0, 'digit_sum(0)')


def test_digit_sum_2():
    eq(digit_sum(-123), 6, 'digit_sum(-123)')


def test_range_sum_0():
    eq(range_sum(1, 4), 10, 'range_sum(1, 4)')


def test_range_sum_1():
    eq(range_sum(3, 3), 3, 'range_sum(3, 3)')


def test_range_sum_2():
    eq(range_sum(0, 0), 0, 'range_sum(0, 0)')


def test_strip_prefix_0():
    eq(strip_prefix("prefix_name", "prefix_"), "name", 'strip_prefix("prefix_name", "prefix_")')


def test_strip_prefix_1():
    eq(strip_prefix("nothing", "x_"), "nothing", 'strip_prefix("nothing", "x_")')


def test_strip_prefix_2():
    eq(strip_prefix("aab", "a"), "ab", 'strip_prefix("aab", "a")')


def test_strip_prefix_3():
    eq(strip_prefix("abc", ""), "abc", 'strip_prefix("abc", "")')


def test_strip_prefix_4():
    eq(strip_prefix("foo_foo", "foo_"), "foo", 'strip_prefix("foo_foo", "foo_")')


def test_normalize_scores_0():
    eq(normalize_scores([2, 4, 6]), [0.0, 0.5, 1.0], 'normalize_scores([2, 4, 6])')


def test_normalize_scores_1():
    eq(normalize_scores([0, 10]), [0.0, 1.0], 'normalize_scores([0, 10])')


def test_normalize_scores_2():
    eq(normalize_scores([5, 5]), [0.0, 0.0], 'normalize_scores([5, 5])')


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


def test_first_unique_char_0():
    eq(first_unique_char("swiss"), "w", 'first_unique_char("swiss")')


def test_first_unique_char_1():
    eq(first_unique_char("aabb"), None, 'first_unique_char("aabb")')


def test_first_unique_char_2():
    eq(first_unique_char("abc"), "a", 'first_unique_char("abc")')


def test_transpose_0():
    eq(transpose([[1, 2], [3, 4]]), [[1, 3], [2, 4]], 'transpose([[1, 2], [3, 4]])')


def test_transpose_1():
    eq(transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]], 'transpose([[1, 2, 3], [4, 5, 6]])')


def test_transpose_2():
    eq(transpose([[1], [2], [3]]), [[1, 2, 3]], 'transpose([[1], [2], [3]])')

