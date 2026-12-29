"""
The memory that a process no longer uses, given back: its allocators
keep what is freed, for the arrays to come.
"""

import contextlib
import ctypes
import sys


__all__ = [
    'return_memory'
]


def return_memory(card: int | None = None) -> None:
    """
    Give back the memory that this process keeps and nothing in it uses:
    that of a graphics card it has used, as CUDA numbers them, if given
    (which CuPy keeps, with that of its transfers), and its own (which
    glibc keeps, on Linux).
    """
    if card is not None:
        import cupy as cp  # pyright: ignore[reportMissingImports]
        with cp.cuda.Device(card):
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
    if sys.platform == 'linux':
        # (not in other C libraries, e.g. musl)
        with contextlib.suppress(AttributeError):
            ctypes.CDLL(None).malloc_trim(0)
