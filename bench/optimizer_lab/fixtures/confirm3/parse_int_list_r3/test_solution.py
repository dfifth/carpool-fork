from solution import range_sum, normalize_scores, is_anagram, is_sorted, parse_int_list, first_unique_char, snake_to_camel, to_binary, round_half_up, lcm


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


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


def test_parse_int_list_0():
    eq(parse_int_list("1,2,3"), [1, 2, 3], 'parse_int_list("1,2,3")')


def test_parse_int_list_1():
    eq(parse_int_list("1, 2, 3"), [1, 2, 3], 'parse_int_list("1, 2, 3")')


def test_parse_int_list_2():
    eq(parse_int_list("1,,2"), [1, 2], 'parse_int_list("1,,2")')


def test_parse_int_list_3():
    eq(parse_int_list(""), [], 'parse_int_list("")')


def test_parse_int_list_4():
    eq(parse_int_list("7"), [7], 'parse_int_list("7")')


def test_parse_int_list_5():
    eq(parse_int_list("4, ,5"), [4, 5], 'parse_int_list("4, ,5")')


def test_first_unique_char_0():
    eq(first_unique_char("swiss"), "w", 'first_unique_char("swiss")')


def test_first_unique_char_1():
    eq(first_unique_char("aabb"), None, 'first_unique_char("aabb")')


def test_first_unique_char_2():
    eq(first_unique_char("abc"), "a", 'first_unique_char("abc")')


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


def test_lcm_0():
    eq(lcm(4, 6), 12, 'lcm(4, 6)')


def test_lcm_1():
    eq(lcm(0, 5), 0, 'lcm(0, 5)')


def test_lcm_2():
    eq(lcm(0, 0), 0, 'lcm(0, 0)')

