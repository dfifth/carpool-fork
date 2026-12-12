from solution import round_half_up, lcm, moving_average, last_word, interleave, is_balanced, digit_sum, strip_prefix, normalize_scores, most_common


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


def test_round_half_up_0():
    eq(round_half_up(2.5), 3, 'round_half_up(2.5)')


def test_round_half_up_1():
    eq(round_half_up(3.5), 4, 'round_half_up(3.5)')


def test_round_half_up_2():
    eq(round_half_up(2.4), 2, 'round_half_up(2.4)')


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


def test_interleave_0():
    eq(interleave([1, 2], [3, 4]), [1, 3, 2, 4], 'interleave([1, 2], [3, 4])')


def test_interleave_1():
    eq(interleave([1, 2, 3], [9]), [1, 9, 2, 3], 'interleave([1, 2, 3], [9])')


def test_interleave_2():
    eq(interleave([], [1, 2]), [1, 2], 'interleave([], [1, 2])')


def test_interleave_3():
    eq(interleave([1], []), [1], 'interleave([1], [])')


def test_interleave_4():
    eq(interleave([], []), [], 'interleave([], [])')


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


def test_strip_prefix_0():
    eq(strip_prefix("prefix_name", "prefix_"), "name", 'strip_prefix("prefix_name", "prefix_")')


def test_strip_prefix_1():
    eq(strip_prefix("nothing", "x_"), "nothing", 'strip_prefix("nothing", "x_")')


def test_strip_prefix_2():
    eq(strip_prefix("aab", "a"), "ab", 'strip_prefix("aab", "a")')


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

