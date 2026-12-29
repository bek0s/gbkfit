"""
Shared fixtures: a workspace with a project of a small model (an image
of a disk), whose setup names its pieces, with one free parameter; a
client of its server, which renders in the process of the tests; and,
for every test, a folder of the user of its own (not ~/.gbkfit).
"""

import asyncio

import pytest
import ruamel.yaml
from fastapi.testclient import TestClient

import gbkfit.project
from gbkfit_server.api import create_app
from gbkfit_server.services import frames
from gbkfit_server.services.errors import NotFound
from gbkfit_server.services.executors import LocalExecutor
from gbkfit_server.services.render_pool import result_of
from gbkfit_server.services.render_worker import answer
from gbkfit_server.services.renders import Renders
from gbkfit_server.services.server import Server
from gbkfit_server.services.workspace import Workspace


yaml = ruamel.yaml.YAML(typ='safe')

PIECES = {
    'galaxies/disk.yaml': dict(components=[dict(
        type='continuum_thin_disk', loose=False, tilted=False,
        rnodes=list(range(8)), rptraits=dict(type='exponential'))]),
    'observations/image.yaml': dict(
        type='pixel_brightness', size=[16, 12], instrument=None),
    'params/disk.yaml': dict(properties=dict(
        xpos=0, ypos=0, posa=30, incl=dict(value=45, min=0, max=90),
        rpt_a=1, rpt_s=3)),
    'setups/disk.yaml': dict(
        driver=dict(type='host'), galaxies=['disk'], observations='image',
        params=['disk'])}


class RendersHere:
    """
    What renders for a server (see Renderer) in the process of the
    tests, on its processor, one render at a time: the worker of a pool
    takes seconds to start.
    """

    def __init__(self, root):
        self._renders = Renders(Workspace(root))
        self._one = asyncio.Lock()

    async def render(self, kind, args, what, gone=None):
        """Render, asked and answered as a worker of the pool is."""
        request, _ = frames.decode(frames.encode(dict(
            kind=kind, args=dict(args), driver=dict(type='host'))))
        async with self._one:
            answered = await asyncio.to_thread(
                answer, self._renders, request, lambda stage: None)
        return result_of(*answered)

    def running(self):
        """No render is announced."""
        return []

    def cancel(self, id_):
        """No render can be cancelled."""
        raise NotFound(f"no render '{id_}'")

    async def release(self, unused):
        """Nothing is kept."""

    async def close(self):
        """Nothing has to end."""


@pytest.fixture(autouse=True)
def user_home(tmp_path_factory, monkeypatch):
    """The folder of GBKFIT of the user (see GBKFIT_HOME), empty."""
    folder = tmp_path_factory.mktemp('user') / '.gbkfit'
    monkeypatch.setenv('GBKFIT_HOME', str(folder))
    return folder


@pytest.fixture
def root(tmp_path):
    """The folder of a workspace, with the project 'study'."""
    gbkfit.project.create(str(tmp_path / 'study'))
    for path, piece in PIECES.items():
        (tmp_path / 'study' / path).parent.mkdir(exist_ok=True)
        yaml.dump(piece, tmp_path / 'study' / path)
    return str(tmp_path)


@pytest.fixture
def setup():
    """The setup of the project, relative to the workspace."""
    return 'study/setups/disk.yaml'


@pytest.fixture
def server(root):
    """A server of the workspace, which renders in the process."""
    return Server(root, LocalExecutor(), renders=RendersHere(root))


@pytest.fixture
def token():
    """The token that the API of the server needs."""
    return 'secret'


@pytest.fixture
def client(server, token):
    """A client of the server, with its token."""
    with TestClient(
            create_app(server, token, {}),
            headers=dict(authorization=f'Bearer {token}')) as client:
        yield client
