"""Functions that wait for the server."""

import asyncio

from gbkfit_server.errors import InUse


async def until(condition, timeout=60):
    """Wait until a condition holds."""
    for _ in range(int(timeout / 0.05)):
        if condition():
            return
        await asyncio.sleep(0.05)
    raise TimeoutError("the condition did not come to hold")


def is_idle(server, path='study'):
    """Return whether nothing is at work at a path (see Jobs.idle)."""
    try:
        with server.jobs.idle(path):
            return True
    except InUse:
        return False


def follow(server):
    """
    Return the events of a server from now on, and the task that listens
    for them. The list of the events grows as they come.
    """
    events = []

    async def listen():
        with server.events.subscribed() as published:
            async for event in published:
                events.append(event)

    return events, asyncio.create_task(listen())
