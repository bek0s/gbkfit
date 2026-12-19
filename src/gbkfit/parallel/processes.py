"""
Workers in processes of this machine.
"""

import concurrent.futures
import multiprocessing
import signal
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import PositiveInt
import threadpoolctl

from gbkfit.config import check_options
from gbkfit.control import StopControl, StopFlag
from gbkfit.driver import Driver
from gbkfit.objective import Objective
from ._workers import (
    CopyParts, Drivers, LocalWorker, Worker, copy_parts, cores,
    dump_placements, objective_on, own_placement, placement_drivers)
from .pool import Placement, Workers


__all__ = [
    'WorkersProcesses'
]


# The copy of the objective of a worker process (or the error that
# made it fail), and the control of its flag: set as it starts
# (see _start_process)
_process_copy: Objective | Exception
_process_control: StopControl


class WorkersProcesses(Workers):
    """
    Workers in processes of this machine, each with its copy of the
    objective. There are a number of them on the drivers of the
    objective, or one on each of the given placements (e.g. one per
    GPU). Each process imports GBKFIT (spawned, see multiprocessing) and
    makes its copy of the objective, which goes to it pickled
    (see Objective): its data, once.

    Unlike threads (see WorkersThreads), processes evaluate at the same
    time the parts of the models that run in Python, and models on the
    host: then each has its share of the cores, as the kernels of the
    host driver use every core they are given.

    Parameters
    ----------
    count : int, optional
        The number of workers on the drivers of the objective.
    drivers : Sequence of Placement, optional
        The placement of the copy of each worker, in place of count; a
        placement can be listed more than once (e.g. two copies on one
        GPU).
    threads : int, optional
        The threads of the host of each worker (of the kernels of the
        host driver, and of BLAS); by default, the cores of the machine
        shared out among the workers.

    Raises
    ------
    ValueError
        If neither or both of count and drivers are given, or there are
        no placements.
    """

    # Configurations name the drivers of the placements, see Workers
    config_options = {'drivers': Sequence[str | Driver] | None}

    @staticmethod
    def type() -> str:
        return 'processes'

    @staticmethod
    def type_title() -> str:
        return 'Processes'

    def __init__(
            self,
            count: PositiveInt | None = None,
            drivers: Sequence[Placement] | None = None,
            threads: PositiveInt | None = None
    ):
        check_options(WorkersProcesses.__init__, locals())
        if (count is None) == (drivers is None):
            raise ValueError("give count or drivers (and not both)")
        if drivers is not None and not drivers:
            raise ValueError("drivers must give at least one placement")
        self._count = count
        self._drivers = None if drivers is None else tuple(drivers)
        self._threads = threads

    def dump(self) -> dict[str, Any]:
        info: dict[str, Any] = dict(count=self._count) \
            if self._drivers is None \
            else dict(drivers=dump_placements(self._drivers))
        if self._threads is not None:
            info['threads'] = self._threads
        return info

    def placements(self, objective: Objective) -> list[Drivers]:
        if self._drivers is None:
            return [own_placement(objective)] * self._count
        return [placement_drivers(objective, p) for p in self._drivers]

    def launch(
            self,
            objective: Objective,
            placements: Sequence[Drivers]
    ) -> list[Worker]:
        threads = self._threads or max(1, cores() // len(placements))
        return [
            _ProcessWorker(copy_parts(objective), placement, threads)
            for placement in placements]


class _ProcessWorker(LocalWorker):
    """A worker in a process of its own, of a copy of an objective."""

    def __init__(
            self,
            parts: CopyParts,
            placement: Drivers,
            threads: int
    ):
        context = multiprocessing.get_context('spawn')
        super().__init__(context.Event())
        self._executor = concurrent.futures.ProcessPoolExecutor(
            1, mp_context=context, initializer=_start_process,
            initargs=(parts, placement, threads, self._flag))

    def submit[Item, Result](
            self,
            function: Callable[[Objective, Item], Result],
            items: Sequence[Item]
    ) -> concurrent.futures.Future[list[Result]]:
        return self._executor.submit(_run_in_process, function, items)

    def submit_controlled[Item, Result](
            self,
            function: Callable[[Objective, Item, StopControl], Result],
            item: Item
    ) -> concurrent.futures.Future[Result]:
        return self._executor.submit(
            _run_controlled_in_process, function, item)

    def close(self) -> None:
        self._executor.shutdown()


def _start_process(
        parts: CopyParts,
        placement: Drivers,
        threads: int,
        flag: StopFlag
) -> None:
    """
    Make the copy of the objective of a worker process and the control
    of its flag, and give its host its threads (those of the libraries
    loaded by then, as the host driver loads its own).

    Its functions raise the error of a copy that fails (a failing
    initializer only breaks the pool, without a word of why), and the
    interrupts of the terminal (Ctrl-C, which reaches every process of
    its group) are left to the program, which stops the workers.
    """
    global _process_copy, _process_control
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        _process_copy = objective_on(parts, placement)
    except Exception as e:
        _process_copy = e
    _process_control = StopControl(flag)
    threadpoolctl.threadpool_limits(threads)


def _process_objective() -> Objective:
    """
    Return the copy of the objective of a worker process, or raise the
    error that made it fail.
    """
    if isinstance(_process_copy, Exception):
        raise _process_copy
    return _process_copy


def _run_in_process[Item, Result](
        function: Callable[[Objective, Item], Result],
        items: Sequence[Item]
) -> list[Result]:
    """
    Return function(copy, item) for each item, in a worker process.
    """
    copy = _process_objective()
    return [function(copy, item) for item in items]


def _run_controlled_in_process[Item, Result](
        function: Callable[[Objective, Item, StopControl], Result],
        item: Item
) -> Result:
    """Return function(copy, item, control), in a worker process."""
    return function(_process_objective(), item, _process_control)
