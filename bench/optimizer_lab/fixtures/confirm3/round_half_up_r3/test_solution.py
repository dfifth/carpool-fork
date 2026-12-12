from solution import is_sorted, wrap_index, snake_to_camel, to_binary, round_half_up, interleave, lcm, moving_average, last_word, is_balanced


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


def test_is_sorted_0():
    eq(is_sorted([1, 2, 3]), True, 'is_sorted([1, 2, 3])')


def test_is_sorted_1():
    eq(is_sorted([1, 2, 2, 3]), True, 'is_sorted([1, 2, 2, 3])')


def test_is_sorted_2():
    eq(is_sorted([3, 1]), False, 'is_sorted([3, 1])')


def test_wrap_index_0():
    eq(wrap_index(5, 4), 1, 'wrap_index(5, 4)')


def test_wrap_index_1():
    eq(wrap_index(-1, 4), 3, 'wrap_index(-1, 4)')


def test_wrap_index_2():
    eq(wrap_index(-4, 4), 0, 'wrap_index(-4, 4)')


def test_snake_to_camel_0():
    eq(snake_to_camel("make_it_so"), "makeItSo", 'snake_to_camel("make_it_so")')


def test_snake_to_camel_1():
    eq(snake_to_camel("word"), "word", 'snake_to_camel("word")')


def test_snake_to_camel_2():
    eq(snake_to_camel("a_b"), "aB", 'snake_to_camel("a_b")')


def test_to_binary_0():
    eq(to_binary(5), "101", 'to_binary(5)')


def test_to_binary_1():
    eq(to_binary(0), "0", 'to_binary(0)')


def test_to_binary_2():
    eq(to_binary(1), "1", 'to_binary(1)')


def test_round_half_up_0():
    eq(round_half_up(2.5), 3, 'round_half_up(2.5)')


def test_round_half_up_1():
    eq(round_half_up(3.5), 4, 'round_half_up(3.5)')


def test_round_half_up_2():
    eq(round_half_up(2.4), 2, 'round_half_up(2.4)')


def test_round_half_up_3():
    eq(round_half_up(-2.5), -3, 'round_half_up(-2.5)')


def test_round_half_up_4():
    eq(round_half_up(0.5), 1, 'round_half_up(0.5)')


def test_round_half_up_5():
    eq(round_half_up(1.6), 2, 'round_half_up(1.6)')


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


def test_is_balanced_0():
    eq(is_balanced("([]{})"), True, 'is_balanced("([]{})")')


def test_is_balanced_1():
    eq(is_balanced("([)]"), False, 'is_balanced("([)]")')


def test_is_balanced_2():
    eq(is_balanced(""), True, 'is_balanced("")')

