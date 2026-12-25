"""
Limits on the threads of the BLAS libraries that numpy and scipy use.
"""

import contextlib
import functools
import threading
from collections.abc import Generator

import threadpoolctl


__all__ = [
    'blas_limit',
    'single_threaded_blas'
]


@functools.cache
def _blas_libraries() -> list[threadpoolctl.LibController]:
    """
    Return the BLAS libraries loaded (e.g. the OpenBLAS of numpy and
    that of scipy), found once: scanning the loaded libraries takes
    about 2 ms.
    """
    libraries = threadpoolctl.ThreadpoolController().select(user_api='blas')
    return libraries.lib_controllers


class _BlasLimits:
    """
    The contexts of blas_limit, one for all threads: the BLAS libraries
    use the fewest threads of the contexts that threads are in, never
    more than their own (e.g. of OMP_NUM_THREADS), and their own again
    once no thread is in one.
    """

    def __init__(self):
        self._lock = threading.Lock()
        # The limits of the contexts entered (one per entry), the limit
        # applied, and the own threads of each library, from before it
        self._limits: list[int] = []
        self._applied: int | None = None
        self._own: list[int] = []

    @contextlib.contextmanager
    def limit(self, threads: int) -> Generator[None]:
        """Return a context of BLAS on at most the given threads."""
        with self._lock:
            self._limits.append(threads)
            self._apply()
        try:
            yield
        finally:
            with self._lock:
                self._limits.remove(threads)
                self._apply()

    def _apply(self) -> None:
        """Apply the fewest threads of the contexts entered, if any."""
        fewest = min(self._limits, default=None)
        if fewest == self._applied:
            return
        libraries = _blas_libraries()
        if self._applied is None:
            self._own = [library.num_threads for library in libraries]
        for library, own in zip(libraries, self._own):
            library.set_num_threads(
                own if fewest is None else min(own, fewest))
        self._applied = fewest


_BLAS_LIMITS = _BlasLimits()


def blas_limit(threads: int) -> contextlib.AbstractContextManager:
    """
    Return a context in which the BLAS libraries use at most the given
    threads.

    The limit applies to the whole process while any thread is in the
    context, because evaluations can run in several threads at once.
    When threads are in several contexts at once, the smallest limit
    applies. It covers the BLAS libraries loaded when it is first used
    (numpy's and scipy's, which gbkfit loads at import). BLAS threads
    already spinning from an earlier call keep spinning until they stop
    (see single_threaded_blas).

    Parameters
    ----------
    threads : int
        The most threads, at least 1.

    Returns
    -------
    contextlib.AbstractContextManager
        The context; nested contexts, and contexts in several threads at
        once, are allowed.

    Raises
    ------
    ValueError
        If threads is less than 1.
    """
    if threads < 1:
        raise ValueError(f"threads must be at least 1; it is {threads}")
    return _BLAS_LIMITS.limit(threads)


def single_threaded_blas() -> contextlib.AbstractContextManager:
    """
    Return a context in which the BLAS libraries use one thread
    (see blas_limit).

    GBKFIT evaluates models with BLAS calls on small arrays (e.g. the
    gravity of disks) between the OpenMP kernels of its host driver. The
    threads of a multithreaded BLAS gain nothing there, and OpenBLAS
    keeps them spinning for about 0.1 s after each call, on the cores
    that the kernels need, which stalls the kernels. Their evaluations
    run in this context.

    Returns
    -------
    contextlib.AbstractContextManager
        The context; nested contexts, and contexts in several threads at
        once, are allowed.
    """
    return blas_limit(1)
