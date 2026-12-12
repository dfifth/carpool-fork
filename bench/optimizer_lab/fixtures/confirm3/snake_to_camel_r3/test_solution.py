from solution import is_sorted, first_unique_char, transpose, to_binary, snake_to_camel, round_half_up, compress, moving_average, last_word, parse_int_list


def eq(got, want, what):
    assert got == want, f"{what} returned {got!r}, expected {want!r}"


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


def test_transpose_0():
    eq(transpose([[1, 2], [3, 4]]), [[1, 3], [2, 4]], 'transpose([[1, 2], [3, 4]])')


def test_transpose_1():
    eq(transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]], 'transpose([[1, 2, 3], [4, 5, 6]])')


def test_transpose_2():
    eq(transpose([[1], [2], [3]]), [[1, 2, 3]], 'transpose([[1], [2], [3]])')


def test_to_binary_0():
    eq(to_binary(5), "101", 'to_binary(5)')


def test_to_binary_1():
    eq(to_binary(0), "0", 'to_binary(0)')


def test_to_binary_2():
    eq(to_binary(1), "1", 'to_binary(1)')


def test_snake_to_camel_0():
    eq(snake_to_camel("make_it_so"), "makeItSo", 'snake_to_camel("make_it_so")')


def test_snake_to_camel_1():
    eq(snake_to_camel("word"), "word", 'snake_to_camel("word")')


def test_snake_to_camel_2():
    eq(snake_to_camel("a_b"), "aB", 'snake_to_camel("a_b")')


def test_snake_to_camel_3():
    eq(snake_to_camel(""), "", 'snake_to_camel("")')


def test_snake_to_camel_4():
    eq(snake_to_camel("get_http_code"), "getHttpCode", 'snake_to_camel("get_http_code")')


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


def test_parse_int_list_0():
    eq(parse_int_list("1,2,3"), [1, 2, 3], 'parse_int_list("1,2,3")')


def test_parse_int_list_1():
    eq(parse_int_list("1, 2, 3"), [1, 2, 3], 'parse_int_list("1, 2, 3")')


def test_parse_int_list_2():
    eq(parse_int_list("1,,2"), [1, 2], 'parse_int_list("1,,2")')

