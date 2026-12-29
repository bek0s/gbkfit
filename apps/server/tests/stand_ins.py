"""
Stand-ins for what is slow or cannot be told when to end: what renders,
in the process of the tests, and what runs the jobs, whose processes end
when a test says so.
"""

import asyncio
import io
import signal

from gbkfit_server.errors import NotFound
from gbkfit_server.processes import messages
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.workspace.workspace import Workspace


def said(message):
    """Return a message as the other side of a worker reads it."""
    return messages.read(io.BytesIO(b''.join(messages.encode(message))))


def render_context(workspace, driver):
    """The context of a render on a driver; its stages are not heard."""
    return RenderContext(workspace, driver, lambda stage: None)


class RendersHere:
    """
    What renders for a server (see Renderer) in the process of the
    tests, on its processor, one render at a time: the worker of a pool
    takes seconds to start.
    """

    def __init__(self, root):
        self._workspace = Workspace(root)
        self._one = asyncio.Lock()

    async def render(self, request, gone=None):
        """Render, with what is said to and by a worker of the pool."""
        def work():
            context = render_context(self._workspace, dict(type='host'))
            return said(said(request).render(context))
        async with self._one:
            return await asyncio.to_thread(work)

    def running(self):
        """No render is announced."""
        return []

    def cancel(self, id_):
        """No render can be cancelled."""
        raise NotFound(f"no render '{id_}'")

    async def release(self, unused):
        """Nothing is kept."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *error):
        """Nothing has to end."""


class HeldProcess:
    """A process of a task that ends when it is interrupted."""

    def __init__(self):
        self._ended = asyncio.Event()

    async def wait(self):
        await self._ended.wait()
        return 0

    def interrupt(self):
        self._ended.set()

    def output(self):
        return ''

    def result(self):
        return None


class KilledProcess(HeldProcess):
    """A process of a task that the system kills."""

    async def wait(self):
        return -signal.SIGKILL

    def output(self):
        return 'fitting'


class HeldExecutor:
    """An executor of one task at once, whose processes are held."""

    capacity = 1

    async def start(self, task, options, cwd):
        return HeldProcess()


class StartingExecutor(HeldExecutor):
    """An executor whose processes take a moment to start."""

    async def start(self, task, options, cwd):
        await asyncio.sleep(0.05)
        return await super().start(task, options, cwd)
