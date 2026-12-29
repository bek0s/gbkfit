"""
The worker of the renders (see pool): a process that renders the
galaxies of a workspace (see renders) one request at a time, until its
input ends:

    python -m gbkfit_server.rendering.worker WORKSPACE

It writes frames to stdout (see frames): {type: ready} once the library
is imported; then, for each frame it reads from stdin, {type: render,
id, kind, args, driver} (kind: one of KINDS, args the keyword arguments
of its function, and driver what it renders on, see RenderContext.use),
{type: progress, id, stage} for each stage that the render reaches (e.g.
'evaluating'), and its answer (see answer), {type: result, id} with the
pickled result as data, or {type: error, id, error, message}, error the
name of its class of errors (see errors: 'Invalid', 'NotFound', or
'Failed' for any other, with its traceback). It gives back the memory of
a render once its answer is sent. Its log goes to stderr.

A render is stopped by ending the process: its native code cannot be
interrupted in place.
"""

import logging
import os
import sys
from collections.abc import Mapping
from typing import Any

from gbkfit_server.processes import frames


__all__ = [
    'main'
]


def main() -> None:
    """
    Render the requests of stdin, in the workspace of the command line.
    """
    # stdout carries the frames: everything else written to it (e.g. by
    # imports, as the models are imported here) goes to stderr
    out = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)
    from gbkfit.tasks import log_handler
    from gbkfit_server.workspace.workspace import Workspace

    from .context import RenderContext
    from .renders import answer

    log = logging.getLogger('gbkfit')
    log.setLevel(logging.INFO)
    log.addHandler(log_handler())
    context = RenderContext(Workspace(sys.argv[1]))

    def send(header: dict[str, Any], data: bytes = b'') -> None:
        frames.write(out, frames.encode(header, data))

    def render(request: Mapping[str, Any]) -> None:
        id_ = dict(id=request['id'])
        header, data = answer(context, request, lambda stage: send(
            id_ | dict(type='progress', stage=stage)))
        send(id_ | header, data)
        context.release()

    send(dict(type='ready'))
    while (frame := frames.read(sys.stdin.buffer)) is not None:
        render(frame[0])


if __name__ == '__main__':
    main()
