"""What a project says of its pieces and runs."""

import datetime
import pathlib

import pytest

import gbkfit.outputs
from gbkfit_server.runs.executor import LocalExecutor
from gbkfit_server.server import Server
from gbkfit_server.workspace.overview import project_overview
from gbkfit_server.workspace.project_runs import describe_run
from gbkfit_server.workspace.run_folders import set_paused


def test_the_status_of_a_paused_run_is_paused_everywhere(root):
    path = pathlib.Path(root, 'study/runs/disk/1')
    writer = gbkfit.outputs.create(str(path), 'fit')
    writer.write('setup.json', 'setup', dict(file='setups/disk.yaml'))
    writer.close('interrupted')
    server = Server(root, LocalExecutor())

    def statuses():
        [fitted] = server.comparisons.fitted('study')
        return {
            describe_run(server.workspace, 'study/runs/disk/1')['status'],
            project_overview(server.workspace, 'study').latest['disk'],
            fitted.status}

    assert statuses() == {'interrupted'}
    set_paused(str(path), True)
    assert statuses() == {'paused'}


def test_a_project_says_its_notes_types_times_and_latest_runs(root):
    server = Server(root, LocalExecutor())
    study = pathlib.Path(root, 'study')
    # A folder of runs that is not a number is not a run of the setup
    for run, status in [
            ('1', 'complete'), ('2', 'failed'), ('old', 'complete')]:
        gbkfit.outputs.create(
            str(pathlib.Path(study, 'runs/disk', run)), 'fit').close(status)
    project = project_overview(server.workspace, 'study')
    assert not project.notes
    assert project.types['observations'] == {'image': 'pixel_brightness'}
    assert 'setups' not in project.types
    image = pathlib.Path(study, 'observations/image.yaml')
    assert datetime.datetime.fromisoformat(
        project.modified['observations']['image']).timestamp() \
        == pytest.approx(image.stat().st_mtime)
    assert project.latest == {'disk': 'failed'}
    pathlib.Path(study, 'README.md').write_text('', encoding='utf-8')
    assert project_overview(server.workspace, 'study').notes
