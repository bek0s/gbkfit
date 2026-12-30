"""The command gbkfit-server: its start, its end, and its errors."""

import concurrent.futures
import json
import re
import signal
import socket
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

import pytest

from gbkfit_server.main import main

from slow_galaxy import SLOW, SLOW_VALUES


@pytest.fixture(params=['127.0.0.1'])
def serving(root, request):
    """
    The process of the command, which serves the workspace, and a
    function that opens a path of the API.
    """
    # Port 0 lets the system choose a free port
    command = [
        sys.executable, '-m', 'gbkfit_server', root, '--ip', request.param,
        '--port', '0']
    with subprocess.Popen(command, stderr=subprocess.PIPE, text=True) as server:
        try:
            assert root in server.stderr.readline()
            link = re.fullmatch(
                r'(http://\S+:\d+)/(\?token=\S+)',
                server.stderr.readline().strip())
            assert urllib.parse.urlsplit(link[1]).hostname == request.param

            def opened(path, body=None):
                """
                Return the response. The server already listens, so the
                request waits until the server answers.
                """
                return urllib.request.urlopen(urllib.request.Request(
                    f'{link[1]}/api/v1{path}{link[2]}',
                    None if body is None else json.dumps(body).encode(),
                    {'Content-Type': 'application/json'}), timeout=60)
            yield server, opened
        finally:
            server.kill()


@pytest.mark.parametrize('serving', ['127.0.0.1', '::1'], indirect=True)
def test_it_serves_at_the_link_it_prints_until_stopped(serving):
    server, opened = serving
    with opened('/projects') as response:
        [project] = json.load(response)
        assert project['path'] == 'study'
    # The server also stops while a client follows its events
    with opened('/events') as events:
        assert events.readline().startswith(b'data: {"type":"snapshot"')
        server.send_signal(signal.SIGINT)
        assert server.wait(timeout=20) == 0


def test_it_stops_without_waiting_for_a_render(serving):
    server, opened = serving
    with concurrent.futures.ThreadPoolExecutor(1) as clients, \
            opened('/events') as events:
        render = clients.submit(opened, '/renders/galaxy-maps', dict(
            project='study', content=SLOW, values=SLOW_VALUES))
        # Wait until the render has begun
        while b'"stage":"evaluating"' not in events.readline():
            pass
        server.send_signal(signal.SIGINT)
        assert server.wait(timeout=20) == 0
        with pytest.raises(urllib.error.HTTPError) as refused:
            render.result()
        assert refused.value.code == 409


@pytest.mark.parametrize('port, message', [
    (None, r"port \d+ is in use: give another one with --port"),
    (65536, r"argument --port: must be from 0 to 65535")])
def test_a_port_that_it_cannot_use_is_an_error(
        root, monkeypatch, capsys, port, message):
    opened = []
    monkeypatch.setattr('webbrowser.open', opened.append)
    with socket.create_server(('127.0.0.1', 0)) as taken:
        port = port or taken.getsockname()[1]
        monkeypatch.setattr(
            sys, 'argv', ['gbkfit-server', root, '--open', '--port', str(port)])
        with pytest.raises(SystemExit):
            main()
    assert re.search(message, capsys.readouterr().err)
    assert not opened
