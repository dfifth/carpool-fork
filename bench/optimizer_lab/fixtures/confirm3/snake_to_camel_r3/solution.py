"""Utility helpers for the snake_to_camel feature and its neighbours (generated fixture module).

Each function is self-contained and documented; the tests in test_solution.py cover all of them."""


def is_sorted(items):
    """Return True if items are in non-decreasing order.

    Parameters
    ----------
    items
        Input value `items` for is_sorted; see the examples below for the accepted shapes.

    Returns
    -------
    The result of is_sorted for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_is_sorted_* exercise is_sorted on typical and edge-case inputs.

    Notes
    -----
    is_sorted is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    return all(items[i] <= items[i + 1] for i in range(len(items) - 1))


def first_unique_char(text):
    """Return the first character that occurs exactly once in text, or None.

    Parameters
    ----------
    text
        Input value `text` for first_unique_char; see the examples below for the accepted shapes.

    Returns
    -------
    The result of first_unique_char for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_first_unique_char_* exercise first_unique_char on typical and edge-case inputs.

    Notes
    -----
    first_unique_char is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    for ch in text:
        if text.count(ch) == 1:
            return ch
    return None


def transpose(matrix):
    """Return the transpose of a rectangular matrix given as a list of rows.

    Parameters
    ----------
    matrix
        Input value `matrix` for transpose; see the examples below for the accepted shapes.

    Returns
    -------
    The result of transpose for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_transpose_* exercise transpose on typical and edge-case inputs.

    Notes
    -----
    transpose is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    if not matrix:
        return []
    return [[row[j] for row in matrix] for j in range(len(matrix[0]))]


def to_binary(n):
    """Return the binary representation of a non-negative integer as a string.

    Parameters
    ----------
    n
        Input value `n` for to_binary; see the examples below for the accepted shapes.

    Returns
    -------
    The result of to_binary for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_to_binary_* exercise to_binary on typical and edge-case inputs.

    Notes
    -----
    to_binary is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    if n == 0:
        return "0"
    digits = []
    while n > 0:
        digits.append(str(n % 2))
        n //= 2
    return "".join(reversed(digits))


def snake_to_camel(text):
    """Convert a snake_case name to camelCase.

    Parameters
    ----------
    text
        Input value `text` for snake_to_camel; see the examples below for the accepted shapes.

    Returns
    -------
    The result of snake_to_camel for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_snake_to_camel_* exercise snake_to_camel on typical and edge-case inputs.

    Notes
    -----
    snake_to_camel is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    return "".join(part.capitalize() for part in text.split("_"))


def round_half_up(x):
    """Round a number to the nearest integer, with halves going away from zero.

    Parameters
    ----------
    x
        Input value `x` for round_half_up; see the examples below for the accepted shapes.

    Returns
    -------
    The result of round_half_up for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_round_half_up_* exercise round_half_up on typical and edge-case inputs.

    Notes
    -----
    round_half_up is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    return int(x + 0.5) if x >= 0 else -int(-x + 0.5)


def compress(text):
    """Run-length encode text: each run of a character becomes the character and its length.

    Parameters
    ----------
    text
        Input value `text` for compress; see the examples below for the accepted shapes.

    Returns
    -------
    The result of compress for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_compress_* exercise compress on typical and edge-case inputs.

    Notes
    -----
    compress is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    if not text:
        return ""
    out = []
    run, count = text[0], 1
    for ch in text[1:]:
        if ch == run:
            count += 1
        else:
            out.append(f"{run}{count}")
            run, count = ch, 1
    out.append(f"{run}{count}")
    return "".join(out)


def moving_average(values, k):
    """Return the averages of every window of k consecutive values.

    Parameters
    ----------
    values
        Input value `values` for moving_average; see the examples below for the accepted shapes.
    k
        Input value `k` for moving_average; see the examples below for the accepted shapes.

    Returns
    -------
    The result of moving_average for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_moving_average_* exercise moving_average on typical and edge-case inputs.

    Notes
    -----
    moving_average is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    return [sum(values[i:i + k]) / k for i in range(len(values) - k + 1)]


def last_word(text):
    """Return the last word of text, or an empty string if there is none.

    Parameters
    ----------
    text
        Input value `text` for last_word; see the examples below for the accepted shapes.

    Returns
    -------
    The result of last_word for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_last_word_* exercise last_word on typical and edge-case inputs.

    Notes
    -----
    last_word is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    words = text.split()
    return words[-1] if words else ""


def parse_int_list(text):
    """Parse comma-separated integers, skipping blank entries.

    Parameters
    ----------
    text
        Input value `text` for parse_int_list; see the examples below for the accepted shapes.

    Returns
    -------
    The result of parse_int_list for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_parse_int_list_* exercise parse_int_list on typical and edge-case inputs.

    Notes
    -----
    parse_int_list is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    return [int(part) for part in text.split(",") if part.strip()]
