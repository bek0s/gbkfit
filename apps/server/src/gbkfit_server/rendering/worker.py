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
    log.addHandler(log_handler())
    workspace, models = Workspace(sys.argv[1]), KeptModels()

    def rendered[Result](
            task: RenderTask[Result], context: RenderContext
    ) -> Rendered[Result]:
        return Rendered(task.render(context), models.keys)

    for task, driver in channel.requests():
        with RenderContext(
                workspace, driver, channel.tell, models) as context:
            channel.answer(functools.partial(rendered, task, context))


if __name__ == '__main__':
    main()
