"""
Shared fixtures. The workspace has the project 'study' with a small
model: an image of a disk. The setup of the project refers to its pieces
by name and has one free parameter. The server renders in the process of
the tests. Every test has its own empty folder in place of ~/.gbkfit.
"""

import pytest
import ruamel.yaml
from fastapi.testclient import TestClient

import gbkfit.project
from gbkfit_server.api import create_app
from gbkfit_server.limits import ServerLimits
from gbkfit_server.server import Server
from gbkfit_server.tasks.executor import LocalExecutor

from builders import make_fittable
from pictures import Pictures
from stand_ins import RendersHere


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


@pytest.fixture(autouse=True)
def user_home(tmp_path_factory, monkeypatch):
    """The empty folder that GBKFIT_HOME points to."""
    folder = tmp_path_factory.mktemp('user') / '.gbkfit'
    monkeypatch.setenv('GBKFIT_HOME', str(folder))
    return folder


@pytest.fixture
def root(tmp_path):
    """The folder of a workspace with the project 'study'."""
    gbkfit.project.create(str(tmp_path / 'study'))
    for path, piece in PIECES.items():
        (tmp_path / 'study' / path).parent.mkdir(exist_ok=True)
        yaml.dump(piece, tmp_path / 'study' / path)
    return str(tmp_path)


@pytest.fixture
def setup():
    """
    The path of the setup of the project, relative to the workspace.
    """
    return 'study/setups/disk.yaml'


@pytest.fixture
def fittable(root):
    """Give the setup of the project what a fit needs."""
    make_fittable(root)


@pytest.fixture
def limits():
    """The limits of the server."""
    return ServerLimits()


@pytest.fixture
def server(root, limits):
    """A server of the workspace that renders in this process."""
    return Server(
        root, LocalExecutor(), renders=RendersHere(root), limits=limits)


@pytest.fixture
def pictures(root):
    """
    The pictures that the server makes of the files of the project.
    """
    return Pictures(root)


@pytest.fixture
def token():
    """The token for requests to the server."""
    return 'secret'


@pytest.fixture
def client(server, token):
    """A client that sends the token of the server."""
    with TestClient(
            create_app(server, token, {}),
            headers=dict(authorization=f'Bearer {token}')) as client:
        yield client
