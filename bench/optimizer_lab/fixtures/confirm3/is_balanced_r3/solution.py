"""Utility helpers for the is_balanced feature and its neighbours (generated fixture module).

Each function is self-contained and documented; the tests in test_solution.py cover all of them."""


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
    first, *rest = text.split("_")
    return first + "".join(part.capitalize() for part in rest)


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


def is_balanced(text):
    """Return True if every bracket in text is closed by the right kind, in the right order.

    Parameters
    ----------
    text
        Input value `text` for is_balanced; see the examples below for the accepted shapes.

    Returns
    -------
    The result of is_balanced for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_is_balanced_* exercise is_balanced on typical and edge-case inputs.

    Notes
    -----
    is_balanced is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    depth = 0
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def lcm(a, b):
    """Return the least common multiple of two integers (0 if either is 0).

    Parameters
    ----------
    a
        Input value `a` for lcm; see the examples below for the accepted shapes.
    b
        Input value `b` for lcm; see the examples below for the accepted shapes.

    Returns
    -------
    The result of lcm for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_lcm_* exercise lcm on typical and edge-case inputs.

    Notes
    -----
    lcm is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    if a == 0 or b == 0:
        return 0
    x, y = abs(a), abs(b)
    while y:
        x, y = y, x % y
    return abs(a * b) // x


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


def digit_sum(n):
    """Return the sum of the decimal digits of an integer, ignoring its sign.

    Parameters
    ----------
    n
        Input value `n` for digit_sum; see the examples below for the accepted shapes.

    Returns
    -------
    The result of digit_sum for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_digit_sum_* exercise digit_sum on typical and edge-case inputs.

    Notes
    -----
    digit_sum is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    return sum(int(ch) for ch in str(abs(n)))
