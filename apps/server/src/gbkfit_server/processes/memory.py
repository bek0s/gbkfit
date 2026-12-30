"""
The memory of a process. When an array is freed, the allocators keep the
memory for the next arrays. return_memory gives it back to the system.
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
    Return how many bytes this process holds, including memory that is
    kept but not used.

    Parameters
    ----------
    card : int, optional
        The number of a graphics card, as CUDA counts them. The memory
        that CuPy holds on this card is then added to that of the
        processor.

    Returns
    -------
    int
        The number of bytes. The memory of the processor is known only
        on Linux, and counts as 0 elsewhere.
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
    Give the memory that this process keeps but does not use back to the
    system. On the processor this works only on Linux with glibc.

    Parameters
    ----------
    card : int, optional
        The number of a graphics card that this process has used, as
        CUDA counts them. The memory that CuPy keeps on this card, and
        for transfers to it, is then given back too.
    """
    if card is not None:
        import cupy as cp  # pyright: ignore[reportMissingImports]
        with cp.cuda.Device(card):
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
    if sys.platform == 'linux':
        # Other C libraries, e.g. musl, do not have this function
        with contextlib.suppress(AttributeError):
            ctypes.CDLL(None).malloc_trim(0)
