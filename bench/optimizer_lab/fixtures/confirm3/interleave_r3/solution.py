"""Utility helpers for the interleave feature and its neighbours (generated fixture module).

Each function is self-contained and documented; the tests in test_solution.py cover all of them."""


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
    for i in range(min(len(a), len(b))):
        out.append(a[i])
        out.append(b[i])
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
