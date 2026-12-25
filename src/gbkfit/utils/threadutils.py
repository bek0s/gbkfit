"""
Limits on the threads of the BLAS libraries that numpy and scipy use,
and functions run in the threads of this process.
"""

import concurrent.futures
import contextlib
import functools
import os
import threading
from collections.abc import Callable, Generator, Sequence

import threadpoolctl


__all__ = [
    'blas_limit',
    'process_threads',
    'single_threaded_blas',
    'thread_map'
]


# The most threads of thread_map: with more, they wait for each other
# (for the memory and the interpreter lock), and are no faster
_MAX_MAP_THREADS = 8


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

    def own(self) -> list[int]:
        """Return the own threads of each library, unlimited."""
        with self._lock:
            if self._applied is not None:
                return self._own
            return [library.num_threads for library in _blas_libraries()]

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


def process_threads() -> int:
    """
    Return the threads that this process may compute with.

    They are those of its BLAS libraries, whatever the limits of
    blas_limit: as many as its cores, or fewer if OMP_NUM_THREADS or the
    worker that it is (e.g. of Dask) says so.

    Returns
    -------
    int
        The threads, at least 1.
    """
    return max(_BLAS_LIMITS.own(), default=os.process_cpu_count() or 1)


def thread_map[Item, Result](
        function: Callable[[Item], Result],
        items: Sequence[Item]
) -> list[Result]:
    """
    Return the results of a function at each item, computed in the
    threads of this process (see process_threads), at most 8.

    It is faster than a loop only if the function spends its time in
    code that releases the interpreter lock (e.g. numpy and scipy on
    large arrays).

    Parameters
    ----------
    function : callable
        The function of an item. Several threads call it at once.
    items : sequence
        The items.

    Returns
    -------
    list
        The results, in the order of the items.
    """
    threads = min(process_threads(), _MAX_MAP_THREADS)
    with concurrent.futures.ThreadPoolExecutor(
            threads, thread_name_prefix='gbkfit-map') as executor:
        return list(executor.map(function, items))
