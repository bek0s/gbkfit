"""
The worker of the renders (see pool): a process that does the renders of
a workspace, one at a time (see gbkfit_server.processes.worker):

    python -m gbkfit_server.rendering.worker WORKSPACE

What it is asked is something to render (see RenderRequest), and the
configuration of the driver that it is on (see RenderContext); what it
answers has the models that it keeps for the next (see Rendered).
"""

import functools
import logging
import sys

from gbkfit_server.processes.worker import WorkerChannel


__all__ = [
    'main'
]


def main() -> None:
    """
    Do the renders asked for, in the workspace of the command line.
    """
    channel = WorkerChannel()
    from gbkfit.tasks import log_handler
    from gbkfit_server.workspace.workspace import Workspace

    from .context import RenderContext
    from .kept import KeptModels
    from .request import Rendered, RenderRequest

    log = logging.getLogger('gbkfit')
    log.setLevel(logging.INFO)
    log.addHandler(log_handler())
    workspace, models = Workspace(sys.argv[1]), KeptModels()

    def rendered[Result](
            request: RenderRequest[Result], context: RenderContext
    ) -> Rendered[Result]:
        return Rendered(request.render(context), models.keys)

    for request, driver in channel.requests():
        with RenderContext(
                workspace, driver, channel.tell, models) as context:
            channel.answer(functools.partial(rendered, request, context))


if __name__ == '__main__':
    main()
