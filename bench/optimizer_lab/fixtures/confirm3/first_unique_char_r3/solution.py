"""Utility helpers for the first_unique_char feature and its neighbours (generated fixture module).

Each function is self-contained and documented; the tests in test_solution.py cover all of them."""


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
    for ch in reversed(text):
        if text.count(ch) == 1:
            return ch
    return None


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
