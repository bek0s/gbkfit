"""
gbkfit-server: serve the projects of a folder (see gbkfit_server).

    gbkfit-server [FOLDER] [--ip IP] [--port PORT] [--jobs N]
                  [--gpus LIST] [--open]

The server prints the link to connect with, which includes the token of
the clients. With --open, it also opens the link in the browser. By
default, it can be reached only from the same machine. A server on
another machine can be reached through an SSH tunnel:

    ssh -L 8765:localhost:8765 HOST
"""

import argparse
import contextlib
import errno
import logging
import os
import secrets
import socket
import sys
import threading
import webbrowser
from importlib.metadata import version

import uvicorn

from gbkfit_server.api import create_app
from gbkfit_server.server import Server
from gbkfit_server.tasks.executor import LocalExecutor


def _make_parser() -> argparse.ArgumentParser:
    """Return the parser of the command line."""
    parser = argparse.ArgumentParser(
        prog='gbkfit-server',
        description="Serve the projects of a folder of GBKFIT.")
    parser.add_argument(
        '-v', '--version', action='version', version=version('gbkfit-server'))
    parser.add_argument(
        'folder', nargs='?', default='.',
        help="the folder of the projects, or of one; default: the current "
             "one")
    parser.add_argument(
        '--ip', default='127.0.0.1',
        help="the address to listen on; default: 127.0.0.1 (this machine)")
    parser.add_argument(
        '--port', type=int, default=8765, help="the port; default: 8765")
    parser.add_argument(
        '--jobs', type=int,
        help="the number of fits that run at once; default: 1, or as many "
             "as the GPUs given")
    parser.add_argument(
        '--gpus', type=lambda text: text.split(','), metavar='LIST',
        help="the GPUs to use (e.g. 0,1); default: all. Each fit says on "
             "which it runs")
    parser.add_argument(
        '--token',
        help="the token of the clients; default: $GBKFIT_SERVER_TOKEN, or "
             "a new random one")
    parser.add_argument(
        '--open', action='store_true',
        help="open the link in the browser (e.g. the Studio)")
    return parser


def main() -> None:
    """Serve a folder until Ctrl-C."""
    parser = _make_parser()
    args = parser.parse_args()
    if args.jobs is not None and args.jobs < 1:
        parser.error("argument --jobs: must be at least 1")
    if not 0 <= args.port <= 65535:
        parser.error("argument --port: must be from 0 to 65535")
    if args.gpus is not None:
        # The processes that the server starts, for fits and renders,
        # inherit the variable
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(args.gpus)
    try:
        server = Server(
            args.folder, LocalExecutor(args.jobs or len(args.gpus or [0])))
    except NotADirectoryError as e:
        parser.error(str(e))
    try:
        listener = _listen(args.ip, args.port)
    except OSError as e:
        parser.error(
            f"port {args.port} is in use: give another one with --port"
            if e.errno == errno.EADDRINUSE else
            f"cannot listen on {args.ip}, port {args.port}: {e}")
    token = args.token or os.environ.get('GBKFIT_SERVER_TOKEN') \
        or secrets.token_urlsafe(32)
    logging.basicConfig(level=logging.INFO, format='{message}', style='{')
    host = f'[{args.ip}]' if listener.family == socket.AF_INET6 else args.ip
    port = listener.getsockname()[1]
    link = f"http://{host}:{port}/?token={token}"
    print(
        f"gbkfit-server {version('gbkfit-server')}: serving "
        f"{server.workspace.root}\n    {link}", file=sys.stderr, flush=True)
    if args.open:
        # The socket listens already, so that the page waits until the
        # server answers. The call is in a thread, because with some
        # browsers it returns only when the browser is closed.
        threading.Thread(
            target=webbrowser.open, args=[link], daemon=True).start()
    app = uvicorn.Config(create_app(server, token), log_level='warning')
    with contextlib.suppress(KeyboardInterrupt):
        _WebServer(app, server).run([listener])


class _WebServer(uvicorn.Server):
    """A web server that ends the long answers before it stops."""

    def __init__(self, config: uvicorn.Config, server: Server):
        super().__init__(config)
        self._server = server

    async def shutdown(
            self, sockets: list[socket.socket] | None = None) -> None:
        self._server.end_answers()
        await super().shutdown(sockets)


def _listen(ip: str, port: int) -> socket.socket:
    """
    Return a socket that listens on a port of an address. The port 0
    stands for any free port.

    Raises
    ------
    OSError
        If this is not possible, e.g. because the port is in use.
    """
    family = socket.AF_INET6 if ':' in ip else socket.AF_INET
    return socket.create_server((ip, port), family=family)
