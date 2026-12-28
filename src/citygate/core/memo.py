"""Reuse a slow, pure step's result when one process calls it again with equal inputs.

``citygate results`` runs the decision cycle six times, and most what-ifs do not change what the forecaster
or the recommender reads, so without this each of them would be fitted again for each run.
"""

from __future__ import annotations

import copy
import hashlib
import pickle
from collections.abc import Callable
from functools import wraps


def cache_by_content[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Cache ``function`` on the contents of its arguments, which may be data frames.

    Only for a function whose result depends on nothing but its arguments. Every caller gets its own
    copy, so changing a result cannot change what a later caller sees. ``cache_clear()`` forgets them all.
    """
    results: dict[bytes, R] = {}

    @wraps(function)
    def cached(*args: P.args, **kwargs: P.kwargs) -> R:
        key = hashlib.sha256(pickle.dumps((args, kwargs))).digest()
        if key not in results:
            results[key] = function(*args, **kwargs)
        return copy.deepcopy(results[key])

    cached.cache_clear = results.clear
    return cached
