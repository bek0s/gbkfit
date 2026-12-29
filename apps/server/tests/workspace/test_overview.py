"""What a project says of its pieces and runs."""

import datetime
import pathlib

import pytest

from gbkfit_server.runs.executor import LocalExecutor
from gbkfit_server.server import Server
from gbkfit_server.workspace.overview import project_overview


def test_a_project_says_its_notes_types_and_times(root):
    server = Server(root, LocalExecutor())
    study = pathlib.Path(root, 'study')
    project = project_overview(server.workspace, 'study')
    assert not project.notes
    assert project.types['observations'] == {'image': 'pixel_brightness'}
    assert 'setups' not in project.types
    image = pathlib.Path(study, 'observations/image.yaml')
    assert datetime.datetime.fromisoformat(
        project.modified['observations']['image']).timestamp() \
        == pytest.approx(image.stat().st_mtime)
    pathlib.Path(study, 'README.md').write_text('', encoding='utf-8')
    assert project_overview(server.workspace, 'study').notes
