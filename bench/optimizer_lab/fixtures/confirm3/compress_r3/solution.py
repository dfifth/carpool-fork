"""Utility helpers for the compress feature and its neighbours (generated fixture module).

Each function is self-contained and documented; the tests in test_solution.py cover all of them."""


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
    return "".join(out)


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
