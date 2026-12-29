"""
What the server does again and again beside the requests (e.g. follow
the runs), which goes on whatever happens.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable


__all__ = [
    'repeat'
]


_log = logging.getLogger(__name__)


async def repeat(
        action: Callable[[], Awaitable[None]], every: float, what: str
) -> None:
    """
    Do something again and again, until cancelled. An error of it is
    logged, once while it fails, and it is tried again.

    Parameters
    ----------
    action : Callable
        What is done each time.
    every : float
        The time between the end of one and the start of the next (s).
    what : str
        What it does, for the log (e.g. "following the runs").
    """
    fails = False
    while True:
        try:
            await action()
        except Exception:  # noqa: BLE001
            if not fails:
                _log.exception("%s failed; it is tried again", what)
            fails = True
        else:
            fails = False
        await asyncio.sleep(every)
