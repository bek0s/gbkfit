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
answer (see answer), {type: result, id} with the pickled result as data,
or {type: error, id, error, message}, error the name of its class of
errors (see errors: 'Invalid', 'NotFound', or 'Failed' for any other,
with its traceback). It gives back the memory of a render once its
answer is sent. Its log goes to stderr.

A render is stopped by ending the process: its native code cannot be
interrupted in place.
"""

import logging
import os
import pickle
import sys
import traceback
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from gbkfit.config import error_message
from gbkfit_server.services import frames
from gbkfit_server.services.errors import Invalid, NotFound


if TYPE_CHECKING:
    from gbkfit_server.services.renders import Renders


def main() -> None:
    """
    Render the requests of stdin, in the workspace of the command line.
    """
    # stdout carries the frames: everything else written to it (e.g. by
    # imports, as the models are imported here) goes to stderr
    out = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)
    from gbkfit.tasks import log_handler
    from gbkfit_server.services.renders import Renders
    from gbkfit_server.services.workspace import Workspace

    log = logging.getLogger('gbkfit')
    log.setLevel(logging.INFO)
    log.addHandler(log_handler())
    renders = Renders(Workspace(sys.argv[1]))

    def send(header: dict[str, Any], data: bytes = b'') -> None:
        frames.write(out, frames.encode(header, data))

    def render(request: Mapping[str, Any]) -> None:
        id_ = dict(id=request['id'])
        header, data = answer(renders, request, lambda stage: send(
            id_ | dict(type='progress', stage=stage)))
        send(id_ | header, data)
        renders.release()

    send(dict(type='ready'))
    while (frame := frames.read(sys.stdin.buffer)) is not None:
        render(frame[0])


def answer(
        renders: Renders, request: Mapping[str, Any],
        tell: Callable[[str], None]
) -> tuple[dict[str, Any], bytes]:
    """
    Render a request, telling the stages it reaches, and return the
    header and the data of its answer (see the module).
    """
    renders.use(request['driver'])
    try:
        result = getattr(renders, request['kind'])(
            **request['args'], progress=tell)
    # Named by its class of errors, which the pool knows, not by its
    # own, e.g. of the galaxy without light of renders
    except (Invalid, NotFound) as e:
        name = 'Invalid' if isinstance(e, Invalid) else 'NotFound'
        return dict(type='error', error=name, message=str(e)), b''
    # Any other error is a failure of the render, perhaps a mistake of
    # the code, and the worker goes on
    except Exception as e:  # noqa: BLE001
        return dict(
            type='error', error='Failed', message=error_message(e),
            traceback=traceback.format_exc()), b''
    return dict(type='result'), pickle.dumps(result)


if __name__ == '__main__':
    main()
