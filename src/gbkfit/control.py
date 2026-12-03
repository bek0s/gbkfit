"""
Stopping work as it runs: the caller holds a StopControl, and the work
checks it as it goes and raises Stopped at its next step after it is
asked to stop. Work in other processes stops the same way, with a flag
that the processes share.
"""

import threading
from typing import Protocol


__all__ = [
    'StopControl',
    'StopFlag',
    'Stopped'
]


class StopFlag(Protocol):
    """
    A flag of work that is asked to stop: e.g. a threading.Event, or a
    multiprocessing Event, which processes share (see StopControl).
    """

    def set(self) -> None:
        """Ask the work to stop."""

    def clear(self) -> None:
        """Take back the request to stop."""

    def is_set(self) -> bool:
        """Return whether the work is asked to stop."""


class StopControl:
    """
    The control of running work: stop asks it to stop at its next step,
    and the work ends with what it has. With its own flag, stop can be
    called from another thread or a signal handler; a flag of
    multiprocessing takes a lock that the interrupted thread may hold.

    Parameters
    ----------
    flag : StopFlag, optional
        Its flag: by default its own (a threading.Event); a flag that
        processes share stops the work in them.
    """

    def __init__(self, flag: StopFlag | None = None):
        self._stop = threading.Event() if flag is None else flag

    def stop(self) -> None:
        """Ask the work to stop."""
        self._stop.set()

    def stopped(self) -> bool:
        """Return whether the work was asked to stop."""
        return self._stop.is_set()


class Stopped(Exception):
    """
    Raised by work that was asked to stop (see StopControl). The code
    that runs it lets it through, or catches it to keep what the work
    has done so far.
    """
