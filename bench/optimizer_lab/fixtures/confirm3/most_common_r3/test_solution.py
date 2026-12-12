from solution import round_half_up, compress, moving_average, last_word, most_common, parse_int_list, digit_sum, strip_prefix, wrap_index, snake_to_camel


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


def test_round_half_up_0():
    eq(round_half_up(2.5), 3, 'round_half_up(2.5)')


def test_round_half_up_1():
    eq(round_half_up(3.5), 4, 'round_half_up(3.5)')


def test_round_half_up_2():
    eq(round_half_up(2.4), 2, 'round_half_up(2.4)')


def test_compress_0():
    eq(compress("aaabcc"), "a3b1c2", 'compress("aaabcc")')


def test_compress_1():
    eq(compress(""), "", 'compress("")')


def test_compress_2():
    eq(compress("a"), "a1", 'compress("a")')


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


def test_most_common_0():
    eq(most_common([1, 2, 2, 3]), 2, 'most_common([1, 2, 2, 3])')


def test_most_common_1():
    eq(most_common([1, 2, 2, 1]), 1, 'most_common([1, 2, 2, 1])')


def test_most_common_2():
    eq(most_common(["x", "y", "z"]), "x", 'most_common(["x", "y", "z"])')


def test_most_common_3():
    eq(most_common([]), None, 'most_common([])')


def test_most_common_4():
    eq(most_common([5]), 5, 'most_common([5])')


def test_most_common_5():
    eq(most_common(["b", "a", "b", "a"]), "b", 'most_common(["b", "a", "b", "a"])')


def test_parse_int_list_0():
    eq(parse_int_list("1,2,3"), [1, 2, 3], 'parse_int_list("1,2,3")')


def test_parse_int_list_1():
    eq(parse_int_list("1, 2, 3"), [1, 2, 3], 'parse_int_list("1, 2, 3")')


def test_parse_int_list_2():
    eq(parse_int_list("1,,2"), [1, 2], 'parse_int_list("1,,2")')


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


def test_snake_to_camel_0():
    eq(snake_to_camel("make_it_so"), "makeItSo", 'snake_to_camel("make_it_so")')


def test_snake_to_camel_1():
    eq(snake_to_camel("word"), "word", 'snake_to_camel("word")')


def test_snake_to_camel_2():
    eq(snake_to_camel("a_b"), "aB", 'snake_to_camel("a_b")')

