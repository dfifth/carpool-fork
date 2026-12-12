"""Utility helpers for the lcm feature and its neighbours (generated fixture module).

Each function is self-contained and documented; the tests in test_solution.py cover all of them."""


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
        out.setdefault(value, []).append(key)
    return out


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
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in text:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack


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
    x, y = abs(a), abs(b)
    while y:
        x, y = y, x % y
    return abs(a * b) // x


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


def normalize_scores(values):
    """Scale values linearly so the smallest becomes 0.0 and the largest 1.0.

    Parameters
    ----------
    values
        Input value `values` for normalize_scores; see the examples below for the accepted shapes.

    Returns
    -------
    The result of normalize_scores for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_normalize_scores_* exercise normalize_scores on typical and edge-case inputs.

    Notes
    -----
    normalize_scores is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    lo, hi = min(values), max(values)
    if hi == lo:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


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
