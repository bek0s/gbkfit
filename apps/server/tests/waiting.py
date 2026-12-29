"""Waiting for what the server does beside the tests."""

import asyncio


async def until(condition, timeout=60):
    """Wait until a condition holds."""
    for _ in range(int(timeout / 0.05)):
        if condition():
            return
        await asyncio.sleep(0.05)
    raise TimeoutError("the condition did not come to hold")


def follow(server):
    """
    Return the events of a server from now on (a list, as they come),
    and the task that listens to them.
    """
    events = []

    async def listen():
        with server.events.subscribed() as published:
            async for event in published:
                events.append(event)

    return events, asyncio.create_task(listen())
