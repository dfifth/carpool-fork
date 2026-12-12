from solution import common_items, invert_dict, compress, truncate, normalize_scores, range_sum, parse_int_list, is_anagram, is_sorted, first_unique_char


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


def test_compress_0():
    eq(compress("aaabcc"), "a3b1c2", 'compress("aaabcc")')


def test_compress_1():
    eq(compress(""), "", 'compress("")')


def test_compress_2():
    eq(compress("a"), "a1", 'compress("a")')


def test_truncate_0():
    eq(truncate("hello world", 8), "hello...", 'truncate("hello world", 8)')


def test_truncate_1():
    eq(truncate("hi", 8), "hi", 'truncate("hi", 8)')


def test_truncate_2():
    eq(truncate("exactly8", 8), "exactly8", 'truncate("exactly8", 8)')


def test_normalize_scores_0():
    eq(normalize_scores([2, 4, 6]), [0.0, 0.5, 1.0], 'normalize_scores([2, 4, 6])')


def test_normalize_scores_1():
    eq(normalize_scores([0, 10]), [0.0, 1.0], 'normalize_scores([0, 10])')


def test_normalize_scores_2():
    eq(normalize_scores([5, 5]), [0.0, 0.0], 'normalize_scores([5, 5])')


def test_normalize_scores_3():
    eq(normalize_scores([1, 3]), [0.0, 1.0], 'normalize_scores([1, 3])')


def test_normalize_scores_4():
    eq(normalize_scores([-1, 0, 1]), [0.0, 0.5, 1.0], 'normalize_scores([-1, 0, 1])')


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

