"""
Tests for the command gbkfit-server: how it starts, or why it cannot.
"""

import json
import re
import signal
import socket
import subprocess
import sys
import urllib.request

import pytest

from gbkfit_server.main import main


def test_it_serves_at_the_link_it_prints_until_stopped(root):
    # At any port that is free (0)
    command = [sys.executable, '-m', 'gbkfit_server', root, '--port', '0']
    with subprocess.Popen(command, stderr=subprocess.PIPE, text=True) as server:
        try:
            assert root in server.stderr.readline()
            link = re.fullmatch(
                r'(http://127.0.0.1:\d+)/(\?token=\S+)',
                server.stderr.readline().strip())
            # The server listens already: the request waits for it
            with urllib.request.urlopen(
                    f'{link[1]}/api/v1/projects{link[2]}', timeout=60) \
                    as response:
                [project] = json.load(response)
                assert project['path'] == 'study'
            # It stops also while a page follows its events
            with urllib.request.urlopen(
                    f'{link[1]}/api/v1/events{link[2]}', timeout=60) \
                    as events:
                assert events.readline().startswith(
                    b'data: {"type":"snapshot"')
                server.send_signal(signal.SIGINT)
                assert server.wait(timeout=20) == 0
        finally:
            server.kill()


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
