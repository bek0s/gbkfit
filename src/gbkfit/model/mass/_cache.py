"""
The cache of the weights of disks (see _disk_gravity and _disk_forces):
one for all of them, bounded by the bytes that its entries hold, not by
their number.

The weights depend on the geometry of a disk only, and take seconds to
build, so they are kept for the next evaluation. A cache of a fixed
number of entries holds a few GB at worst, for the life of the process
(e.g. the server), since one entry of a thick disk can hold hundreds of
MB; this one holds at most _MAX_BYTES, and drops the entries used least
recently first. An entry larger than that is not kept.
"""

import dataclasses
import functools
import threading
from collections.abc import Callable
from typing import Any

import cachetools
import cachetools.keys
import numpy as np
import scipy.sparse


# The most bytes that the entries of the cache hold, together
_MAX_BYTES = 2 ** 30


def nbytes(value: Any) -> int:
    """
    Return the bytes of the arrays that a value holds: an array, a CSR
    array, bytes, or a dataclass or a tuple of those (others hold none).
    """
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, scipy.sparse.csr_array):
        return value.data.nbytes + value.indices.nbytes + value.indptr.nbytes
    if isinstance(value, bytes):
        return len(value)
    if dataclasses.is_dataclass(value):
        return sum(
            nbytes(getattr(value, field.name))
            for field in dataclasses.fields(value))
    if isinstance(value, tuple):
        return sum(nbytes(item) for item in value)
    return 0


_cache = cachetools.LRUCache(_MAX_BYTES, getsizeof=nbytes)
_lock = threading.Lock()


def cached[F: Callable[..., Any]](function: F) -> F:
    """
    Decorate a function of the geometry of a disk, of hashable
    arguments, to keep its results in the cache (by its module, its
    name and its arguments).
    """
    key = functools.partial(
        cachetools.keys.hashkey,
        f"{function.__module__}.{function.__qualname__}")
    return cachetools.cached(_cache, key=key, lock=_lock)(function)
