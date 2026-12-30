"""
Work that the server repeats in the background, e.g. to follow the runs
(see Repeated).
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable


__all__ = [
    'Repeated'
]


_log = logging.getLogger(__name__)


class Repeated:
    """
    An action that is repeated while the block of this context manager
    runs. If the action fails, it is tried again. The error is logged
    only the first time, until the action succeeds again.

    Parameters
    ----------
    action : Callable
        The function that does the action.
    every : float
        The time from the end of an action to the start of the next (s).
    what : str
        A name of the action for the log, e.g. "following the runs".
    """

    def __init__(
            self, action: Callable[[], Awaitable[None]], every: float,
            what: str):
        self._action = action
        self._every = every
        self._what = what
        self._task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> None:
        self._task = asyncio.create_task(self._repeat())

    async def __aexit__(self, *_: object) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.wait({self._task})

    async def _repeat(self) -> None:
        """Repeat the action until the task is cancelled."""
        fails = False
        while True:
            try:
                await self._action()
            except Exception:  # noqa: BLE001
                if not fails:
                    _log.exception(
                        "%s failed; it is tried again", self._what)
                fails = True
            else:
                fails = False
            await asyncio.sleep(self._every)
