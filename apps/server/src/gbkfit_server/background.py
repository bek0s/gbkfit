"""
What the server does again and again beside the requests (e.g. follow
the runs), which goes on whatever happens.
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
    Something done again and again, in the block of this. An error of it
    is logged, once while it fails, and it is tried again.

    Parameters
    ----------
    action : Callable
        What is done each time.
    every : float
        The time between the end of one and the start of the next (s).
    what : str
        What it does, for the log (e.g. "following the runs").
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
        """Do it again and again, until cancelled."""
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
