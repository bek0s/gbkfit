"""
The worker of the renders (see pool): a process that does the renders of
a workspace, one at a time (see gbkfit_server.processes.worker):

    python -m gbkfit_server.rendering.worker WORKSPACE

What it is asked is something to render (see RenderRequest), and the
configuration of the driver that it is on (see RenderContext).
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

    log = logging.getLogger('gbkfit')
    log.setLevel(logging.INFO)
    log.addHandler(log_handler())
    workspace = Workspace(sys.argv[1])
    for request, driver in channel.requests():
        with RenderContext(workspace, driver, channel.tell) as context:
            channel.answer(functools.partial(request.render, context))


if __name__ == '__main__':
    main()
