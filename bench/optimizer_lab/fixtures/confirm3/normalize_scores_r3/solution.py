"""Utility helpers for the normalize_scores feature and its neighbours (generated fixture module).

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
    return [(v - lo) / hi for v in values]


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
