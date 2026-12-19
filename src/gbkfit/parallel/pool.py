"""
The kinds of workers (see Workers), and their pools (see WorkerPool),
which evaluate functions of copies of an objective at the same time.
"""

import abc
import concurrent.futures
import contextlib
import threading
from collections.abc import Callable, Sequence
from typing import Self

from gbkfit.config import TypedParser, TypedSerializable
from gbkfit.control import StopControl, Stopped
from gbkfit.objective import Objective
from ._workers import POLL_INTERVAL, Drivers, Placement, Worker


__all__ = [
    'Placement',
    'WorkerPool',
    'Workers',
    'workers_parser'
]


class Workers(TypedSerializable, abc.ABC):
    """
    A kind of workers that evaluate an objective at the same time, each
    on a copy of it (see start and WorkerPool).

    In configurations (the section 'workers'), the placements of the
    workers (the option drivers of the kinds that have it) are drivers:
    names of those of the configuration (its section 'drivers'), or
    drivers.
    """

    def start(self, objective: Objective) -> WorkerPool:
        """
        Return workers of copies of an objective (see WorkerPool), which
        start on their first use.

        Parameters
        ----------
        objective : Objective
            The objective.

        Returns
        -------
        WorkerPool
            The workers.

        Raises
        ------
        ValueError
            If a placement names unknown galaxies or observations
            (see place_drivers).
        """
        return WorkerPool(objective, self)

    def check(self, objective: Objective) -> None:
        """
        Check the placements of the workers of an objective, as far as
        that needs no running job: by default, by making them
        (see placements).

        Raises
        ------
        ValueError
            If a placement names unknown galaxies or observations.
        """
        self.placements(objective)

    @abc.abstractmethod
    def placements(self, objective: Objective) -> list[Drivers]:
        """
        Return the drivers of the copy of each worker of an objective.

        Raises
        ------
        ValueError
            If a placement names unknown galaxies or observations, or
            the placements do not suit the job (see WorkersMPI).
        RuntimeError
            If the job of the workers is not running (see WorkersMPI).
        """

    @abc.abstractmethod
    def launch(
            self,
            objective: Objective,
            placements: Sequence[Drivers]
    ) -> list[Worker]:
        """
        Start a worker of a copy of an objective on each placement.
        """


class WorkerPool:
    """
    Workers of copies of an objective (see Workers.start), which
    evaluate functions of it at the same time (see map). Item i of a map
    goes to worker i mod N (of N), so that a run gives the same results
    each time (to the rounding of the sums that kernels make in
    parallel), also with workers on different devices.

    The placements are checked when it is made, as far as that needs no
    running job (see Workers.check); they are made, and the workers
    start, on first use (e.g. the first batch of a fit), so that workers
    that are not used (e.g. those of a configuration that is only
    evaluated or checked, also outside its MPI job) take no memory.

    Parameters
    ----------
    objective : Objective
        The objective.
    workers : Workers
        The kind of the workers.

    Raises
    ------
    ValueError
        If a placement names unknown galaxies or observations
        (see place_drivers).
    """

    def __init__(self, objective: Objective, workers: Workers):
        workers.check(objective)
        self._objective = objective
        self._workers = workers
        self._placements: list[Drivers] | None = None
        self._started: list[Worker] | None = None

    def objective(self) -> Objective:
        """Return the objective that the workers have copies of."""
        return self._objective

    def size(self) -> int:
        """
        Return the number of workers.

        Raises
        ------
        ValueError, RuntimeError
            As Workers.placements, which it makes on the first call.
        """
        return len(self._placed())

    def map[Item, Result](
            self,
            function: Callable[[Objective, Item], Result],
            items: Sequence[Item]
    ) -> list[Result]:
        """
        Return function(copy, item) for each item, in order: item i on
        worker i mod N, the workers at once. In workers of other
        processes, the function and the items are pickled.

        It returns once every worker has finished, also when a function
        raises an exception: then it raises that of the lowest-numbered
        worker that raised one.

        Parameters
        ----------
        function : Callable
            Of a copy of the objective and an item, its result.
        items : Sequence
            The items.

        Returns
        -------
        list of Result
            The result of each item, in order.

        Raises
        ------
        ValueError, RuntimeError
            As size, on the first use of the workers.
        """
        workers = self._start()
        futures = [
            worker.submit(function, items[k::len(workers)])
            for k, worker in enumerate(workers[:len(items)])]
        concurrent.futures.wait(futures)
        return _interleaved(_results(futures), len(items))

    def map_lazily[Item, Result](
            self,
            function: Callable[[Objective, Item, StopControl], Result],
            make: Callable[[int], Item],
            count: int,
            on_result: Callable[[int, Result], None] | None = None,
            control: StopControl | None = None
    ) -> list[Result]:
        """
        Return function(copy, make(i), control_k) for i < count, in
        order: item i is made when worker k = i mod N takes it, after
        item i - N, so that at most N items exist at once (e.g. the data
        of the refits of a bootstrap), and its result goes to on_result,
        if given, as it comes. Workers of threads run one item at a time
        (see WorkersThreads). make and on_result are called in threads
        of this process, one per worker.

        The function takes the control of its worker (control_k;
        see StopControl), which stops it (e.g. a refit of a bootstrap;
        see run_bootstrap) once the given control is stopped: then no
        item is made any more, and it raises Stopped once the workers
        have finished (the results that came went to on_result).

        When a function raises an exception (e.g. a bug of an item), or
        this thread does (e.g. KeyboardInterrupt), the workers are
        stopped in the same way, and it raises that exception once they
        have finished (of the lowest-numbered worker, if several raised
        one).

        Parameters
        ----------
        function : Callable
            Of a copy of the objective, an item and a control, its
            result.
        make : Callable
            Of the index of an item, the item.
        count : int
            The number of items.
        on_result : Callable, optional
            Of the index of an item and its result: what takes each
            result as it comes.
        control : StopControl, optional
            The control that stops the work.

        Returns
        -------
        list of Result
            The result of each item, in order.

        Raises
        ------
        Stopped
            If the control was stopped before every item finished.
        ValueError, RuntimeError
            As size, on the first use of the workers.
        """
        workers = self._start()
        n = len(workers)
        for worker in workers:
            worker.clear()
        # Set once a function or this thread raises: the workers take no
        # new items, and those running are stopped, so that the error
        # comes at once, not after the rest of the items
        failed = threading.Event()

        def stopped() -> bool:
            return control is not None and control.stopped()

        def run(k: int) -> list[Result]:
            results = []
            try:
                for i in range(k, count, n):
                    if failed.is_set():
                        break
                    if stopped():
                        raise Stopped("the work was asked to stop")
                    future = workers[k].submit_controlled(function, make(i))
                    while not concurrent.futures.wait(
                            [future], timeout=POLL_INTERVAL).done:
                        if failed.is_set() or stopped():
                            workers[k].interrupt()
                    result = future.result()
                    if on_result is not None:
                        on_result(i, result)
                    results.append(result)
            except BaseException:
                failed.set()
                raise
            return results
        with concurrent.futures.ThreadPoolExecutor(
                n, thread_name_prefix='gbkfit-feeder') as feeders:
            futures = [feeders.submit(run, k) for k in range(min(n, count))]
            try:
                concurrent.futures.wait(futures)
            except BaseException:
                failed.set()
                raise
        return _interleaved(_results(futures), count)

    def close(self) -> None:
        """
        Stop the workers, if started: every one, also when one fails to
        (then it raises its error).
        """
        workers, self._started = self._started or [], None
        with contextlib.ExitStack() as stack:
            # The stack closes them in the reverse of this order
            for worker in reversed(workers):
                stack.callback(worker.close)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _placed(self) -> list[Drivers]:
        """Return the placements, made on the first call."""
        if self._placements is None:
            self._placements = self._workers.placements(self._objective)
        return self._placements

    def _start(self) -> list[Worker]:
        """Return the workers, and start them on the first call."""
        if self._started is None:
            self._started = self._workers.launch(
                self._objective, self._placed())
        return self._started


def _results[Result](
        futures: Sequence[concurrent.futures.Future[Result]]
) -> list[Result]:
    """
    Return the results of the futures of the workers, or raise the error
    of the first that raised one other than Stopped (that of the workers
    that the error stopped), or else the first Stopped.
    """
    errors = [e for f in futures if (e := f.exception()) is not None]
    if errors:
        raise next(
            (e for e in errors if not isinstance(e, Stopped)), errors[0])
    return [future.result() for future in futures]


def _interleaved[Result](
        chunks: Sequence[Sequence[Result]],
        count: int
) -> list[Result]:
    """
    Return the results of count items dealt round robin to the workers
    (item i to worker i mod N), in order, from those of each worker.
    """
    return [chunks[i % len(chunks)][i // len(chunks)] for i in range(count)]


workers_parser = TypedParser(Workers, family='workers', family_title='Workers')
