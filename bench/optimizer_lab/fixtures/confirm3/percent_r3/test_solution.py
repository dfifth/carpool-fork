from solution import is_anagram, strip_prefix, wrap_index, snake_to_camel, percent, to_binary, interleave, lcm, moving_average, invert_dict


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


def test_is_anagram_0():
    eq(is_anagram("listen", "silent"), True, 'is_anagram("listen", "silent")')


def test_is_anagram_1():
    eq(is_anagram("Listen", "Silent"), True, 'is_anagram("Listen", "Silent")')


def test_is_anagram_2():
    eq(is_anagram("dormitory", "dirty room"), True, 'is_anagram("dormitory", "dirty room")')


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


def test_percent_0():
    eq(percent(1, 3), 33.3, 'percent(1, 3)')


def test_percent_1():
    eq(percent(1, 2), 50.0, 'percent(1, 2)')


def test_percent_2():
    eq(percent(0, 5), 0.0, 'percent(0, 5)')


def test_percent_3():
    eq(percent(5, 0), 0.0, 'percent(5, 0)')


def test_percent_4():
    eq(percent(2, 3), 66.7, 'percent(2, 3)')


def test_to_binary_0():
    eq(to_binary(5), "101", 'to_binary(5)')


def test_to_binary_1():
    eq(to_binary(0), "0", 'to_binary(0)')


def test_to_binary_2():
    eq(to_binary(1), "1", 'to_binary(1)')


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


def test_invert_dict_0():
    eq(invert_dict({"a": 1, "b": 2}), {1: ["a"], 2: ["b"]}, 'invert_dict({"a": 1, "b": 2})')


def test_invert_dict_1():
    eq(invert_dict({"a": 1, "b": 1}), {1: ["a", "b"]}, 'invert_dict({"a": 1, "b": 1})')


def test_invert_dict_2():
    eq(invert_dict({}), {}, 'invert_dict({})')

