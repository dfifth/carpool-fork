from solution import common_items, invert_dict, is_balanced, digit_sum, truncate, range_sum, normalize_scores, most_common, is_sorted, first_unique_char


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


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


def test_digit_sum_0():
    eq(digit_sum(123), 6, 'digit_sum(123)')


def test_digit_sum_1():
    eq(digit_sum(0), 0, 'digit_sum(0)')


def test_digit_sum_2():
    eq(digit_sum(-123), 6, 'digit_sum(-123)')


def test_truncate_0():
    eq(truncate("hello world", 8), "hello...", 'truncate("hello world", 8)')


def test_truncate_1():
    eq(truncate("hi", 8), "hi", 'truncate("hi", 8)')


def test_truncate_2():
    eq(truncate("exactly8", 8), "exactly8", 'truncate("exactly8", 8)')


def test_truncate_3():
    eq(truncate("abcdefghij", 6), "abc...", 'truncate("abcdefghij", 6)')


def test_truncate_4():
    eq(truncate("", 5), "", 'truncate("", 5)')


def test_range_sum_0():
    eq(range_sum(1, 4), 10, 'range_sum(1, 4)')


def test_range_sum_1():
    eq(range_sum(3, 3), 3, 'range_sum(3, 3)')


def test_range_sum_2():
    eq(range_sum(0, 0), 0, 'range_sum(0, 0)')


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


def test_is_sorted_0():
    eq(is_sorted([1, 2, 3]), True, 'is_sorted([1, 2, 3])')


def test_is_sorted_1():
    eq(is_sorted([1, 2, 2, 3]), True, 'is_sorted([1, 2, 2, 3])')


def test_is_sorted_2():
    eq(is_sorted([3, 1]), False, 'is_sorted([3, 1])')


def test_first_unique_char_0():
    eq(first_unique_char("swiss"), "w", 'first_unique_char("swiss")')


def test_first_unique_char_1():
    eq(first_unique_char("aabb"), None, 'first_unique_char("aabb")')


def test_first_unique_char_2():
    eq(first_unique_char("abc"), "a", 'first_unique_char("abc")')

