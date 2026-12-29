"""
The worker of the renders (see render_pool): a process that renders the
galaxies of a workspace (see Renders) one request at a time, until its
input ends:

    python -m gbkfit_server.services.render_worker WORKSPACE

It writes frames to stdout (see frames): {type: ready} once the library
is imported; then, for each frame it reads from stdin, {type: render,
id, kind, args, driver} (kind: 'galaxy', 'volume', 'extra', 'cube',
'observed', 'setup_observed', 'setup_fluxes', 'setup_curves' or
'run_curves', the method of Renders, args its keyword arguments, and
driver what it renders on, see Renders.use), {type: progress, id, stage}
for each stage that the render reaches (e.g. 'evaluating'), and its
result, {type: result, id} with the pickled result as data, or {type:
error, id, error, message}, error the name of its class of errors
(see errors: 'Invalid', 'NotFound', or 'Failed' for any other). It gives
back the memory of a render once its result is sent. Its log goes to
stderr.

A render is stopped by ending the process: its native code cannot be
interrupted in place.
"""

import logging
import os
import pickle
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, BinaryIO

from gbkfit_server.services import frames
from gbkfit_server.services.errors import Invalid, NotFound

if TYPE_CHECKING:
    from gbkfit_server.services.renders import Renders


_log = logging.getLogger('gbkfit')


def main() -> None:
    """
    Render the requests of stdin, in the workspace of the command line.
    """
    # stdout carries the frames: everything else written to it (e.g. by
    # imports, as the library is imported here) goes to stderr
    out = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)
    from gbkfit.tasks import log_handler
    from gbkfit_server.services.renders import Renders
    from gbkfit_server.services.workspace import Workspace

    _log.setLevel(logging.INFO)
    _log.addHandler(log_handler())
    renders = Renders(Workspace(sys.argv[1]))
    frames.write(out, frames.encode(dict(type='ready')))
    while (frame := frames.read(sys.stdin.buffer)) is not None:
        header, _ = frame
        _render(renders, header, out)
        renders.release()


def _render(
        renders: 'Renders', request: Mapping[str, Any], out: BinaryIO
) -> None:
    """Render a request, and write its result, or its error."""
    id_ = request['id']

    def progress(stage: str) -> None:
        frames.write(out, frames.encode(
            dict(type='progress', id=id_, stage=stage)))

    renders.use(request['driver'])
    try:
        result = getattr(renders, request['kind'])(
            **request['args'], progress=progress)
    # Named by its class of errors, which the pool knows, not by its
    # own, e.g. of the galaxy without light of renders
    except (Invalid, NotFound) as e:
        frames.write(out, frames.encode(dict(
            type='error', id=id_,
            error='Invalid' if isinstance(e, Invalid) else 'NotFound',
            message=str(e))))
    # Any other error is a failure of the render, perhaps a bug: logged
    # with its traceback, and the worker goes on
    except Exception as e:
        _log.exception("the render %s failed", request['kind'])
        frames.write(out, frames.encode(dict(
            type='error', id=id_, error='Failed', message=str(e))))
    else:
        frames.write(out, frames.encode(
            dict(type='result', id=id_), pickle.dumps(result)))


if __name__ == '__main__':
    main()
