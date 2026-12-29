"""Waiting for what the server does beside the tests."""

import asyncio
import time


async def ended(job, timeout=60):
    """Wait for a job to end."""
    for _ in range(int(timeout / 0.1)):
        if job.state not in ('queued', 'running'):
            return job
        await asyncio.sleep(0.1)
    raise TimeoutError(f"job {job.id} is still {job.state}")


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


def job_ended(client, job):
    """Return a job of a client of the API once it ends."""
    for _ in range(600):
        job = client.get(f"/api/v1/jobs/{job['id']}").json()
        if job['state'] not in ('queued', 'running'):
            return job
        time.sleep(0.1)
    raise AssertionError(f"the job {job['id']} does not end")
