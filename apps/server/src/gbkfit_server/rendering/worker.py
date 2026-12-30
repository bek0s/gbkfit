"""
The worker of the renders (see pool): a process that does the renders of
a workspace, one at a time (see gbkfit_server.processes.worker):

    python -m gbkfit_server.rendering.worker WORKSPACE [MODULE...]

It imports the modules first, those of what it is to render: that takes
long, and the first render does not wait for it.

What it is asked is something to render (see RenderTask), and the
driver that it is on (see RenderContext); what it answers has the models
that it keeps for the next (see Rendered).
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
    Start a worker of a workspace (its folder), and return it once it
    has imported some modules and takes renders.

    Raises
    ------
    WorkerEnded
        If it ends before.
    """
    return await WorkerProcess.start(
        __name__, workspace, *modules, cwd=workspace)


def main() -> None:
    """
    Do the renders asked for, in the workspace of the command line, once
    the modules there are imported.
    """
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
