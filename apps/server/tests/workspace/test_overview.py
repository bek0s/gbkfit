"""
The overview of a project: its pieces, their links, and its revision.
"""

import pathlib

import pytest

from gbkfit_server.server import Server
from gbkfit_server.tasks.executor import LocalExecutor
from gbkfit_server.workspace.overview import Overviews
from gbkfit_server.workspace.workspace import Workspace

from builders import write_run, yaml


def test_a_project_says_its_notes_types_and_times(root):
    server = Server(root, LocalExecutor())
    study = pathlib.Path(root, 'study')
    project = server.overviews.read('study')
    assert not project.has_notes
    pieces = {(piece.folder, piece.name): piece for piece in project.pieces}
    image = pieces['observations', 'image']
    assert image.type == 'pixel_brightness'
    assert pieces['setups', 'disk'].type is None
    assert image.modified.timestamp() == pytest.approx(
        pathlib.Path(root, image.file).stat().st_mtime)
    pathlib.Path(study, 'README.md').write_text('', encoding='utf-8')
    assert server.overviews.read('study').has_notes


def test_a_project_is_read_as_its_files_are_now(root):
    # Each file is read once, and again after it has changed
    study = pathlib.Path(root, 'study')
    overviews = Overviews(Workspace(root))

    def seen():
        project = overviews.read('study')
        return (
            [(link.source.name, link.target.name)
             for link in project.links if link.target.folder == 'psfs'],
            {piece.name: piece.type for piece in project.pieces
             if piece.folder == 'observations'},
            [(pair.setup, pair.observation, pair.dataset)
             for pair in project.pairs])

    def write(path, **options):
        yaml.dump(options, study / path)

    assert seen() == ([], {'image': 'pixel_brightness'}, [])
    write('observations/image.yaml', instrument=dict(psf='seeing'))
    write('observations/cube.json', type='pixel_spectra')
    write('setups/disk.yaml', observations=['image'], datasets=['map'])
    now = (
        [('image', 'seeing')], {'cube': 'pixel_spectra', 'image': None},
        [('disk', 'image', 'map')])
    assert seen() == now
    assert seen() == now
    # A piece that cannot be read has no links, and neither has a
    # deleted one
    (study / 'observations/image.yaml').write_text('instrument: {')
    (study / 'setups/disk.yaml').unlink()
    assert seen() == ([], {'cube': 'pixel_spectra', 'image': None}, [])


def test_the_revision_of_a_project_changes_with_its_files(root):
    study = pathlib.Path(root, 'study')
    overviews = Overviews(Workspace(root))
    seen = {overviews.read('study').revision}
    assert overviews.read('study').revision in seen
    for path in ('psfs/beam.yaml', 'data/night/1.fits', 'README.md'):
        (study / path).parent.mkdir(exist_ok=True)
        (study / path).write_text('type: gauss')
        assert (now := overviews.read('study').revision) not in seen, path
        seen.add(now)
    # Files that are still being written and runs do not change the
    # revision
    (study / 'data/.2.fits.tmp').write_text('')
    write_run(root, 'disk/1')
    assert overviews.read('study').revision in seen


def test_the_revision_of_its_data_changes_with_them_alone(root):
    study = pathlib.Path(root, 'study')
    overviews = Overviews(Workspace(root))
    before = overviews.read('study').data_revision
    (study / 'psfs/beam.yaml').write_text('type: gauss')
    assert overviews.read('study').data_revision == before
    (study / 'data').mkdir(exist_ok=True)
    (study / 'data/cube.fits').write_text('SIMPLE')
    assert overviews.read('study').data_revision != before
