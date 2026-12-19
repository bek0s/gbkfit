"""
The parts of the kinds of workers that they share: workers, their flags
of stops, the copies of actors of clusters, and placements.
"""

import abc
import concurrent.futures
import math
import os
import threading
import time
import typing
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeAlias

import threadpoolctl

from gbkfit.control import StopControl, StopFlag
from gbkfit.driver import Driver, driver_parser
from gbkfit.objective import Likelihoods, Objective
from gbkfit.observation import GroupPlan, place_drivers
from gbkfit.params import ParamValues, Solve


# How often the feeders of the workers look whether to stop them, as
# they wait for their results (see WorkerPool.map_lazily), and flags
# kept elsewhere are asked (see PolledFlag), in seconds
POLL_INTERVAL = 0.2


# Where a worker evaluates its copy of an objective: a driver for all
# its work, or one with other drivers of some of its galaxies and
# observations, by label (e.g. (gpu0, {'hi': gpu1}): a copy split over
# two GPUs, for models too big for one; see place_drivers)
Placement: TypeAlias = Driver | tuple[Driver, Mapping[str, Driver]]

# The drivers of a copy: of each galaxy and of each observation
# (see place_drivers)
Drivers: TypeAlias = tuple[tuple[Driver, ...], tuple[Driver, ...]]


class Worker(abc.ABC):
    """
    A worker, which runs functions of its copy of an objective, and
    stops them when it is interrupted (see submit_controlled).
    """

    @abc.abstractmethod
    def submit[Item, Result](
            self,
            function: Callable[[Objective, Item], Result],
            items: Sequence[Item]
    ) -> concurrent.futures.Future[list[Result]]:
        """
        Return the future of the list of function(copy, item) of each
        item, in order.
        """

    @abc.abstractmethod
    def submit_controlled[Item, Result](
            self,
            function: Callable[[Objective, Item, StopControl], Result],
            item: Item
    ) -> concurrent.futures.Future[Result]:
        """
        Return the future of function(copy, item, control), with the
        control of its flag (see interrupt).
        """

    @abc.abstractmethod
    def interrupt(self) -> None:
        """
        Set the flag of the control of the function it runs: stop it
        (see submit_controlled).
        """

    @abc.abstractmethod
    def clear(self) -> None:
        """Clear the flag."""

    @abc.abstractmethod
    def close(self) -> None:
        """Stop the worker."""


class LocalWorker(Worker, abc.ABC):
    """A worker of this machine, whose flag is a shared event."""

    def __init__(self, flag: StopFlag):
        self._flag = flag

    def interrupt(self) -> None:
        self._flag.set()

    def clear(self) -> None:
        self._flag.clear()


class PolledFlag:
    """
    A stop flag kept elsewhere (e.g. by the first rank of an MPI job, or
    by the scheduler of a Dask cluster), asked at most every
    POLL_INTERVAL seconds (see StopFlag); once set, it stays set.
    """

    def __init__(self, ask: Callable[[], bool]):
        self._ask = ask
        self._set = False
        self._asked = -math.inf

    def set(self) -> None:
        """Ask the work to stop, here."""
        self._set = True

    def clear(self) -> None:
        """Take back the request to stop, here."""
        self._set = False

    def is_set(self) -> bool:
        """
        Return whether the work is asked to stop: here, or by the flag
        kept elsewhere, asked at most every POLL_INTERVAL seconds.
        """
        now = time.monotonic()
        if not self._set and now - self._asked >= POLL_INTERVAL:
            self._asked = now
            self._set = self._ask()
        return self._set


class CopyParts(typing.NamedTuple):
    """
    What a worker makes a copy of an objective of (see objective_on),
    sent to it pickled.

    Attributes
    ----------
    likelihoods : Likelihoods
        The likelihoods of the objective (see Objective.likelihoods),
        whose group the copy plans (the group and the likelihoods of its
        observations share it).
    solves : Mapping of str to Solve
        Its solves.
    reference : ParamValues or None
        The values of the parameters at which its plan lays out what it
        lays out once (see GroupPlan.reference; e.g. the grids of the
        planes behind lenses), if any.
    """
    likelihoods: Likelihoods
    solves: Mapping[str, Solve]
    reference: ParamValues | None


class ActorCopy:
    """
    The copy of an objective of a worker that is an actor of Ray or Dask
    (see WorkersRay and WorkersDask), which runs functions of it: those
    with a control, with a flag of its own (Ray), or the given one
    (Dask).
    """

    def __init__(
            self,
            parts: CopyParts,
            placement: Drivers,
            threads: int | None
    ):
        self._copy = objective_on(parts, placement)
        self._flag = threading.Event()
        if threads is not None:
            threadpoolctl.threadpool_limits(threads)

    def run[Item, Result](
            self,
            function: Callable[[Objective, Item], Result],
            items: Sequence[Item]
    ) -> list[Result]:
        """Return the results of a function of the copy at the items."""
        return [function(self._copy, item) for item in items]

    def run_controlled[Item, Result](
            self,
            function: Callable[[Objective, Item, StopControl], Result],
            item: Item,
            flag: StopFlag | None = None
    ) -> Result:
        """
        Return the result of a function of the copy at an item, with a
        control (see StopControl) of the flag of the copy
        (see interrupt), or of the given one.
        """
        control = StopControl(self._flag if flag is None else flag)
        return function(self._copy, item, control)

    def interrupt(self) -> None:
        """Ask the functions run with the flag of the copy to stop."""
        self._flag.set()

    def clear(self) -> None:
        """Take back the request to stop (see interrupt)."""
        self._flag.clear()


def copy_parts(objective: Objective) -> CopyParts:
    """Return what a worker makes a copy of an objective of."""
    return CopyParts(
        objective.likelihoods(), objective.solves(),
        objective.group_plan().reference())


def cores() -> int:
    """
    Return the cores that this process may run on (e.g. those of a job
    of a cluster), or those of the machine where that is not known.
    """
    return os.process_cpu_count() or 1


def objective_on(parts: CopyParts, placement: Drivers) -> Objective:
    """
    Return a copy of an objective on the drivers of a placement, of what
    it is made of (see CopyParts): what a worker makes of an objective.
    """
    likelihoods = parts.likelihoods
    return Objective(
        GroupPlan(likelihoods.group(), *placement, parts.reference),
        likelihoods, parts.solves)


def own_placement(objective: Objective) -> Drivers:
    """Return the drivers of an objective."""
    plan = objective.group_plan()
    return plan.galaxy_drivers(), plan.observation_drivers()


def placement_drivers(objective: Objective, placement: Placement) -> Drivers:
    """
    Return the drivers of a copy of an objective on a placement, or
    raise ValueError if it names unknown galaxies or observations.
    """
    driver, by_label = (placement, None) if isinstance(placement, Driver) \
        else placement
    return place_drivers(objective.group(), driver, by_label)


def dump_placements(placements: Sequence[Placement]) -> list[Any]:
    """
    Return the configurations of placements: those of their drivers
    (see Workers). Raise TypeError for placements of drivers by label,
    which configurations do not have.
    """
    if any(not isinstance(p, Driver) for p in placements):
        raise TypeError(
            "workers on placements of drivers by label cannot be dumped: "
            "configurations give one driver of each worker")
    return [driver_parser.dump(p) for p in placements]
