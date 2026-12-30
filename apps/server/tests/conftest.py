"""
Shared fixtures: a workspace with a project of a small model (an image
of a disk), whose setup names its pieces, with one free parameter; a
client of its server, which renders in the process of the tests; and,
for every test, a folder of the user of its own (not ~/.gbkfit).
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
def fittable(root):
    """The setup of the project has what it needs to be fitted."""
    make_fittable(root)


@pytest.fixture
def limits():
    """The limits of the server."""
    return ServerLimits()


@pytest.fixture
def server(root, limits):
    """A server of the workspace, which renders in the process."""
    return Server(
        root, LocalExecutor(), renders=RendersHere(root), limits=limits)


@pytest.fixture
def pictures(root):
    """What the server shows of the files and models of the project."""
    return Pictures(root)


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
