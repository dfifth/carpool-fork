"""Utility helpers for the is_anagram feature and its neighbours (generated fixture module).

Each function is self-contained and documented; the tests in test_solution.py cover all of them."""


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


def strip_prefix(text, prefix):
    """Remove one copy of prefix from the start of text, if it is there.

    Parameters
    ----------
    text
        Input value `text` for strip_prefix; see the examples below for the accepted shapes.
    prefix
        Input value `prefix` for strip_prefix; see the examples below for the accepted shapes.

    Returns
    -------
    The result of strip_prefix for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_strip_prefix_* exercise strip_prefix on typical and edge-case inputs.

    Notes
    -----
    strip_prefix is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    if text.startswith(prefix):
        return text[len(prefix):]
    return text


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
        return sorted(text.replace(" ", ""))
    return clean(a) == clean(b)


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


def percent(part, whole):
    """Return part as a percentage of whole, rounded to one decimal (0.0 when whole is 0).

    Parameters
    ----------
    part
        Input value `part` for percent; see the examples below for the accepted shapes.
    whole
        Input value `whole` for percent; see the examples below for the accepted shapes.

    Returns
    -------
    The result of percent for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_percent_* exercise percent on typical and edge-case inputs.

    Notes
    -----
    percent is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    if whole == 0:
        return 0.0
    return round(part / whole * 100, 1)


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


def common_items(a, b):
    """Return the items present in both lists, once each, in the order of the first list.

    Parameters
    ----------
    a
        Input value `a` for common_items; see the examples below for the accepted shapes.
    b
        Input value `b` for common_items; see the examples below for the accepted shapes.

    Returns
    -------
    The result of common_items for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_common_items_* exercise common_items on typical and edge-case inputs.

    Notes
    -----
    common_items is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    seen = set(b)
    out = []
    for item in a:
        if item in seen and item not in out:
            out.append(item)
    return out
