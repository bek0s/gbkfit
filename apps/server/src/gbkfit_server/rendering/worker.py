"""
The worker that renders: a process that does the renders of a workspace,
one at a time (see pool, and gbkfit_server.processes.worker):

    python -m gbkfit_server.rendering.worker WORKSPACE [MODULE...]

The worker first imports the given modules, which are the modules of the
renders. These imports take long, and the first render should not have
to wait for them.

A request is a RenderTask and the driver to use (see RenderContext). The
answer is a Rendered, which also has the keys of the models that the
worker keeps.
"""

import functools
import importlib
import logging
import sys

from gbkfit_server.processes.worker import WorkerChannel, WorkerProcess


__all__ = [
    'OncePerRender',
    'main',
    'start_worker'
]


async def start_worker(workspace: str, *modules: str) -> WorkerProcess:
    """
    Start a worker, and return it when it is ready for renders.

    Parameters
    ----------
    workspace : str
        The folder of the workspace.
    modules : str
        The names of the modules that the worker imports first.

    Raises
    ------
    WorkerEnded
        If the process ends before it is ready.
    """
    return await WorkerProcess.start(
        __name__, workspace, *modules, cwd=workspace)


class OncePerRender(logging.Filter):
    """
    A filter of log records that lets each message of a render through
    once. A galaxy is evaluated in strips of its field (see
    gbkfit_server.drawing.ideal.draw_strips), and the library would
    repeat its warnings for each of them.
    """

    def __init__(self) -> None:
        super().__init__()
        self._messages: set[str] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        """Return whether the message of a record is new."""
        message = record.getMessage()
        is_new = message not in self._messages
        self._messages.add(message)
        return is_new

    def start(self) -> None:
        """Start a render: all messages are new again."""
        self._messages.clear()


def main() -> None:
    """Run a worker with the arguments of the command line."""
    channel = WorkerChannel()
    from gbkfit.tasks import log_handler
    from gbkfit_server.workspace.workspace import Workspace

    from .context import RenderContext
    from .kept import KeptModels
    from .task import Rendered, RenderTask

    for module in sys.argv[2:]:
        importlib.import_module(module)
    log = logging.getLogger('gbkfit')
    log.setLevel(logging.INFO)
    handler, once = log_handler(), OncePerRender()
    handler.addFilter(once)
    log.addHandler(handler)
    workspace, models = Workspace(sys.argv[1]), KeptModels()

    def rendered[Result](
            task: RenderTask[Result], context: RenderContext
    ) -> Rendered[Result]:
        return Rendered(task.render(context), models.keys)

    for task, driver in channel.requests():
        once.start()
        with RenderContext(
                workspace, driver, channel.tell, models) as context:
            channel.answer(functools.partial(rendered, task, context))


if __name__ == '__main__':
    main()
