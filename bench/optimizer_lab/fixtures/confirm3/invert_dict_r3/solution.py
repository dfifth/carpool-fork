"""Utility helpers for the invert_dict feature and its neighbours (generated fixture module).

Each function is self-contained and documented; the tests in test_solution.py cover all of them."""


def truncate(text, n):
    """Shorten text to at most n characters, ending with '...' when it was cut.

    Parameters
    ----------
    text
        Input value `text` for truncate; see the examples below for the accepted shapes.
    n
        Input value `n` for truncate; see the examples below for the accepted shapes.

    Returns
    -------
    The result of truncate for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_truncate_* exercise truncate on typical and edge-case inputs.

    Notes
    -----
    truncate is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    if len(text) <= n:
        return text
    return text[: n - 3] + "..."


def range_sum(a, b):
    """Return the sum of the integers from a to b, both included.

    Parameters
    ----------
    a
        Input value `a` for range_sum; see the examples below for the accepted shapes.
    b
        Input value `b` for range_sum; see the examples below for the accepted shapes.

    Returns
    -------
    The result of range_sum for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_range_sum_* exercise range_sum on typical and edge-case inputs.

    Notes
    -----
    range_sum is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    return sum(range(a, b + 1))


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


def is_anagram(a, b):
    """Return True if two strings use the same letters, ignoring case and spaces.

    Parameters
    ----------
    a
        Input value `a` for is_anagram; see the examples below for the accepted shapes.
    b
        Input value `b` for is_anagram; see the examples below for the accepted shapes.

    Returns
    -------
    The result of is_anagram for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_is_anagram_* exercise is_anagram on typical and edge-case inputs.

    Notes
    -----
    is_anagram is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    def clean(text):
        return sorted(text.replace(" ", "").lower())
    return clean(a) == clean(b)


def invert_dict(d):
    """Map each value of a dict to the list of keys that have it.

    Parameters
    ----------
    d
        Input value `d` for invert_dict; see the examples below for the accepted shapes.

    Returns
    -------
    The result of invert_dict for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_invert_dict_* exercise invert_dict on typical and edge-case inputs.

    Notes
    -----
    invert_dict is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    out = {}
    for key, value in d.items():
        out[value] = [key]
    return out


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


def wrap_index(i, n):
    """Wrap an index around a sequence of length n, so that -1 is the last position.

    Parameters
    ----------
    i
        Input value `i` for wrap_index; see the examples below for the accepted shapes.
    n
        Input value `n` for wrap_index; see the examples below for the accepted shapes.

    Returns
    -------
    The result of wrap_index for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_wrap_index_* exercise wrap_index on typical and edge-case inputs.

    Notes
    -----
    wrap_index is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    return i % n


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


def interleave(a, b):
    """Alternate the items of two lists, appending the leftover items of the longer one.

    Parameters
    ----------
    a
        Input value `a` for interleave; see the examples below for the accepted shapes.
    b
        Input value `b` for interleave; see the examples below for the accepted shapes.

    Returns
    -------
    The result of interleave for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_interleave_* exercise interleave on typical and edge-case inputs.

    Notes
    -----
    interleave is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    out = []
    for i in range(max(len(a), len(b))):
        if i < len(a):
            out.append(a[i])
        if i < len(b):
            out.append(b[i])
    return out
