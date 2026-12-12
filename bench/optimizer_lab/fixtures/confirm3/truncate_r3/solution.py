"""Utility helpers for the truncate feature and its neighbours (generated fixture module).

Each function is self-contained and documented; the tests in test_solution.py cover all of them."""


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
    return text[:n] + "..."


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


def most_common(items):
    """Return the item that occurs most often; on a tie, the one that appears first.

    Parameters
    ----------
    items
        Input value `items` for most_common; see the examples below for the accepted shapes.

    Returns
    -------
    The result of most_common for the given input.

    Examples
    --------
    See test_solution.py: the tests named test_most_common_* exercise most_common on typical and edge-case inputs.

    Notes
    -----
    most_common is a small, dependency-free helper kept in this module for the utilities that call it.
    It must not mutate its inputs. Keep the behaviour stable: other helpers in this module rely on it.
    """
    counts = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    best = None
    for item in items:
        if best is None or counts[item] > counts[best]:
            best = item
    return best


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
