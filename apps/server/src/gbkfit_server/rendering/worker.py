"""
The worker of the renders (see pool): a process that does the renders of
a workspace, one at a time (see gbkfit_server.processes.worker):

    python -m gbkfit_server.rendering.worker WORKSPACE

A request is the kind of a render, the arguments of its function (see
renders.KINDS), and the driver that it is on (see RenderContext.use).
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
    from .renders import KINDS

    log = logging.getLogger('gbkfit')
    log.setLevel(logging.INFO)
    log.addHandler(log_handler())
    context = RenderContext(Workspace(sys.argv[1]))
    for kind, args, driver in channel.requests():
        context.use(driver)
        channel.answer(functools.partial(
            KINDS[kind], context, **args, progress=channel.tell))
        context.release()


if __name__ == '__main__':
    main()
