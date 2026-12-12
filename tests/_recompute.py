"""Compare a recomputed result with a stored one.

Keys, strings, integers and booleans must match exactly; floats must agree to a relative 1e-9. The stored results were
written on CPython 3.13 with numpy 2.5 and scipy 1.18, and other versions can differ in the last bits of a float.
"""
from __future__ import annotations

import math


def same(a, b, rel: float = 1e-9, path: str = "$") -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), (path, sorted(map(str, set(a) ^ set(b))))
        for k in a:
            same(a[k], b[k], rel, f"{path}.{k}")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), (path, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, rel, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert not isinstance(a, bool) and not isinstance(b, bool) and isinstance(a, (int, float)) and isinstance(b, (int, float)), (path, a, b)
        assert (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=rel, abs_tol=1e-12), (path, a, b)
    else:
        assert type(a) is type(b) and a == b, (path, a, b)
    return True
