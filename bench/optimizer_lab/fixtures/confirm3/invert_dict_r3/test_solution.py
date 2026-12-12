from solution import truncate, range_sum, parse_int_list, is_anagram, invert_dict, is_sorted, wrap_index, snake_to_camel, to_binary, interleave


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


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


def test_parse_int_list_0():
    eq(parse_int_list("1,2,3"), [1, 2, 3], 'parse_int_list("1,2,3")')


def test_parse_int_list_1():
    eq(parse_int_list("1, 2, 3"), [1, 2, 3], 'parse_int_list("1, 2, 3")')


def test_parse_int_list_2():
    eq(parse_int_list("1,,2"), [1, 2], 'parse_int_list("1,,2")')


def test_is_anagram_0():
    eq(is_anagram("listen", "silent"), True, 'is_anagram("listen", "silent")')


def test_is_anagram_1():
    eq(is_anagram("Listen", "Silent"), True, 'is_anagram("Listen", "Silent")')


def test_is_anagram_2():
    eq(is_anagram("dormitory", "dirty room"), True, 'is_anagram("dormitory", "dirty room")')


def test_invert_dict_0():
    eq(invert_dict({"a": 1, "b": 2}), {1: ["a"], 2: ["b"]}, 'invert_dict({"a": 1, "b": 2})')


def test_invert_dict_1():
    eq(invert_dict({"a": 1, "b": 1}), {1: ["a", "b"]}, 'invert_dict({"a": 1, "b": 1})')


def test_invert_dict_2():
    eq(invert_dict({}), {}, 'invert_dict({})')


def test_invert_dict_3():
    eq(invert_dict({"x": "y"}), {"y": ["x"]}, 'invert_dict({"x": "y"})')


def test_invert_dict_4():
    eq(invert_dict({"a": 1, "b": 2, "c": 1}), {1: ["a", "c"], 2: ["b"]}, 'invert_dict({"a": 1, "b": 2, "c": 1})')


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


def test_interleave_0():
    eq(interleave([1, 2], [3, 4]), [1, 3, 2, 4], 'interleave([1, 2], [3, 4])')


def test_interleave_1():
    eq(interleave([1, 2, 3], [9]), [1, 9, 2, 3], 'interleave([1, 2, 3], [9])')


def test_interleave_2():
    eq(interleave([], [1, 2]), [1, 2], 'interleave([], [1, 2])')

