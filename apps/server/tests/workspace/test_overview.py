"""What a project says of its pieces and runs."""

import datetime
import pathlib

import pytest

from gbkfit_server.runs.executor import LocalExecutor
from gbkfit_server.server import Server
from gbkfit_server.workspace.overview import Overviews
from gbkfit_server.workspace.workspace import Workspace

from builders import yaml


def test_a_project_says_its_notes_types_and_times(root):
    server = Server(root, LocalExecutor())
    study = pathlib.Path(root, 'study')
    project = server.overviews.read('study')
    assert not project.notes
    assert project.types['observations'] == {'image': 'pixel_brightness'}
    assert 'setups' not in project.types
    image = pathlib.Path(study, 'observations/image.yaml')
    assert datetime.datetime.fromisoformat(
        project.modified['observations']['image']).timestamp() \
        == pytest.approx(image.stat().st_mtime)
    pathlib.Path(study, 'README.md').write_text('', encoding='utf-8')
    assert server.overviews.read('study').notes


def test_a_project_is_read_as_its_files_are_now(root):
    # Each file is read once, and again as it is written
    study = pathlib.Path(root, 'study')
    overviews = Overviews(Workspace(root))

    def seen():
        project = overviews.read('study')
        return (
            [(link['source']['name'], link['target']['name'])
             for link in project.links if link['target']['folder'] == 'psfs'],
            project.types.get('observations'), project.pairs)

    def write(path, **options):
        yaml.dump(options, study / path)

    assert seen() == ([], {'image': 'pixel_brightness'}, [])
    write('observations/image.yaml', instrument=dict(psf='seeing'))
    write('observations/cube.json', type='pixel_spectra')
    write('setups/disk.yaml', observations=['image'], datasets=['map'])
    pair = dict(setup='disk', observation='image', dataset='map')
    assert seen() == ([('image', 'seeing')], {'cube': 'pixel_spectra'}, [pair])
    assert seen() == ([('image', 'seeing')], {'cube': 'pixel_spectra'}, [pair])
    # One that cannot be read names nothing, and one deleted neither
    (study / 'observations/image.yaml').write_text('instrument: {')
    (study / 'setups/disk.yaml').unlink()
    assert seen() == ([], {'cube': 'pixel_spectra'}, [])
