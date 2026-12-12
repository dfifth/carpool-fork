from solution import transpose, common_items, round_half_up, compress, last_word, truncate, range_sum, parse_int_list, is_anagram, is_sorted


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


def test_transpose_0():
    eq(transpose([[1, 2], [3, 4]]), [[1, 3], [2, 4]], 'transpose([[1, 2], [3, 4]])')


def test_transpose_1():
    eq(transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]], 'transpose([[1, 2, 3], [4, 5, 6]])')


def test_transpose_2():
    eq(transpose([[1], [2], [3]]), [[1, 2, 3]], 'transpose([[1], [2], [3]])')


def test_common_items_0():
    eq(common_items([1, 2, 3], [2, 3, 4]), [2, 3], 'common_items([1, 2, 3], [2, 3, 4])')


def test_common_items_1():
    eq(common_items([1, 2, 2, 3], [2, 3]), [2, 3], 'common_items([1, 2, 2, 3], [2, 3])')


def test_common_items_2():
    eq(common_items([], [1]), [], 'common_items([], [1])')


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


def test_last_word_0():
    eq(last_word("hello world"), "world", 'last_word("hello world")')


def test_last_word_1():
    eq(last_word("one"), "one", 'last_word("one")')


def test_last_word_2():
    eq(last_word(""), "", 'last_word("")')


def test_last_word_3():
    eq(last_word("trailing space  "), "space", 'last_word("trailing space  ")')


def test_last_word_4():
    eq(last_word("  lead and"), "and", 'last_word("  lead and")')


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


def test_is_sorted_0():
    eq(is_sorted([1, 2, 3]), True, 'is_sorted([1, 2, 3])')


def test_is_sorted_1():
    eq(is_sorted([1, 2, 2, 3]), True, 'is_sorted([1, 2, 2, 3])')


def test_is_sorted_2():
    eq(is_sorted([3, 1]), False, 'is_sorted([3, 1])')

