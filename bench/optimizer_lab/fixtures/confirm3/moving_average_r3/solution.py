"""Utility helpers for the moving_average feature and its neighbours (generated fixture module).

Each function is self-contained and documented; the tests in test_solution.py cover all of them."""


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
    return [sum(values[i:i + k]) / k for i in range(len(values) - k)]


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
