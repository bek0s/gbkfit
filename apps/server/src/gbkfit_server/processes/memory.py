"""
The memory that a process holds, and what it no longer uses of it given
back: its allocators keep what is freed, for the arrays to come.
"""

import contextlib
import ctypes
import os
import sys
from pathlib import Path


__all__ = [
    'memory_used',
    'return_memory'
]


def memory_used(card: int | None = None) -> int:
    """
    Return the bytes that this process holds, with those that nothing in
    it uses: of the machine (0 where that is not known, but on Linux),
    and of a graphics card, as CUDA numbers them, if given, those of
    CuPy.
    """
    used = 0
    if sys.platform == 'linux':
        pages = Path('/proc/self/statm').read_text(encoding='ascii').split()
        used = int(pages[1]) * os.sysconf('SC_PAGE_SIZE')
    if card is not None:
        import cupy as cp  # pyright: ignore[reportMissingImports]
        with cp.cuda.Device(card):
            used += cp.get_default_memory_pool().total_bytes()
    return used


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
