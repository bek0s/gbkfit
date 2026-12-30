"""
The workspace: its projects, and how their files are read and written.
"""

import asyncio
import concurrent.futures
import io
import os
import pathlib
import shutil

import numpy as np
import pytest
from astropy.io import fits

import gbkfit.outputs
import gbkfit.project
from gbkfit_server.errors import Invalid, NotFound, Unavailable
from gbkfit_server.preferences import PreferenceValues
from gbkfit_server.server import Server
from gbkfit_server.tasks.executor import LocalExecutor
from gbkfit_server.workspace.changes import ProjectChange, RenamedPiece
from gbkfit_server.workspace.data import (
    delete_data,
    import_data,
    receive_data,
)
from gbkfit_server.workspace.names import run_name_of
from gbkfit_server.workspace.overview import Overviews
from gbkfit_server.workspace.pieces import (
    NewFromContent,
    NewFromCopy,
    PieceContent,
    create_piece,
    delete_piece,
    rename_piece,
    write_piece,
)
from gbkfit_server.workspace.projects import (
    create_project,
    delete_project,
    read_notes,
    rename_project,
    write_notes,
)
from gbkfit_server.workspace.revisions import ANY
from gbkfit_server.workspace.workspace import Workspace

from builders import write_data
from stand_ins import write_fit


def test_texts_are_written_in_utf_8(root, monkeypatch):
    # The default encoding is another one here, as on Windows
    text_encoding = io.text_encoding
    monkeypatch.setattr(io, 'text_encoding', lambda encoding, *args: (
        'latin-1' if encoding is None else text_encoding(encoding, *args)))
    server = Server(root, LocalExecutor())
    write_notes(server.workspace, 'study', 'σ = 8 km/s', ANY)
    assert pathlib.Path(root, 'study/README.md').read_bytes() \
        == 'σ = 8 km/s'.encode()
    assert read_notes(server.workspace, 'study').text == 'σ = 8 km/s'


@pytest.mark.parametrize('write', [
    lambda server: write_notes(server.workspace, 'study', 'new', ANY),
    lambda server: create_piece(server.workspace, NewFromContent(
        project='study', folder='comparisons', name='new',
        content=dict(runs=[]))),
    lambda server: write_piece(
        server.workspace, 'study', 'comparisons', 'old',
        PieceContent(content=dict(runs=[])), ANY),
    lambda server: create_piece(server.workspace, NewFromCopy(
        project='study', folder='params', source='disk')),
    lambda server: asyncio.run(
        server.preferences.update(PreferenceValues(theme='clay'))),
], ids=['notes', 'new comparison', 'comparison', 'copy', 'preferences'])
def test_a_write_that_fails_leaves_the_files_as_they_were(
        root, user_home, monkeypatch, write):
    server = Server(root, LocalExecutor())
    write_notes(server.workspace, 'study', 'old', ANY)
    create_piece(server.workspace, NewFromContent(
        project='study', folder='comparisons', name='old',
        content=dict(runs=['runs/disk/1'])))
    asyncio.run(server.preferences.update(PreferenceValues(theme='glacier')))

    def files():
        return {
            path: path.read_text() for folder in (root, user_home)
            for path in pathlib.Path(folder).rglob('*') if path.is_file()}

    def fail(source, target):
        raise OSError("the disk is full")

    before = files()
    monkeypatch.setattr(os, 'replace', fail)
    # The error of the disk is raised, either as it is or as an error of
    # the request
    with pytest.raises((OSError, Invalid), match='the disk is full'):
        write(server)
    assert files() == before


@pytest.mark.parametrize('write', [
    lambda workspace: create_piece(workspace, NewFromContent(
        project='study', folder='galaxies', name='new',
        content=dict(components=[]), values=dict(xpos=1))),
    lambda workspace: create_piece(workspace, NewFromCopy(
        project='study', folder='galaxies', source='disk')),
    lambda workspace: write_piece(
        workspace, 'study', 'galaxies', 'disk',
        PieceContent(content=dict(components=[]), values=dict(xpos=1)), ANY),
    lambda workspace: rename_piece(
        workspace, 'study', 'galaxies', 'disk', 'thin', ANY),
    lambda workspace: delete_piece(
        workspace, 'study', 'galaxies', 'disk', ANY),
], ids=['new', 'copy', 'change', 'rename', 'delete'])
def test_a_galaxy_and_its_values_are_written_both_or_neither(root, write):
    def files():
        return {
            path: path.read_text(encoding='utf-8')
            for path in pathlib.Path(root).rglob('*') if path.is_file()}

    # The values are written after the galaxy, and their folder is
    # read-only
    before, params = files(), pathlib.Path(root, 'study/params')
    params.chmod(0o500)
    try:
        with pytest.raises((OSError, Unavailable)):
            write(Workspace(root))
    finally:
        params.chmod(0o700)
    assert files() == before


def test_the_workspace_has_projects_and_stays_in_its_folder(root):
    server = Server(root, LocalExecutor())
    assert server.workspace.projects() == ['study']
    project = server.overviews.read('study')
    assert [(piece.folder, piece.name) for piece in project.pieces] == [
        ('galaxies', 'disk'), ('observations', 'image'), ('params', 'disk'),
        ('setups', 'disk')]
    with pytest.raises(Invalid, match="out of the workspace"):
        server.workspace.read_text('../elsewhere.yaml')


def test_a_link_in_the_workspace_is_followed(client, root, tmp_path_factory):
    # The data folder of the project is a link to another disk. Its
    # files keep their paths in the workspace. A path with '..' that
    # leads out of the workspace is still refused.
    disk = tmp_path_factory.mktemp('disk')
    write_data(root)
    data = pathlib.Path(root, 'study/data')
    (data / 'map.fits').rename(disk / 'map.fits')
    data.rmdir()
    data.symlink_to(disk, target_is_directory=True)
    folder = client.get('/api/v1/folders/study/data').json()
    assert [file['file'] for file in folder['files']] \
        == ['study/data/map.fits']
    assert client.post('/api/v1/descriptions/data-file', json=dict(
        file='study/data/map.fits')).status_code == 200
    workspace = Workspace(root)
    for path in (str(disk), '../elsewhere', 'study/data/../../../x'):
        with pytest.raises(Invalid, match="out of the workspace"):
            workspace.path(path)


def test_a_folder_in_a_project_stands_for_the_project(root):
    study = pathlib.Path(root, 'study')
    assert not Server(root, LocalExecutor()).workspace.is_project
    for folder in (study, study / 'observations'):
        workspace = Server(str(folder), LocalExecutor()).workspace
        assert (workspace.root, workspace.is_project) == (str(study), True)
        assert workspace.projects() == ['.']
    # A project that cannot be read is served too, so that the user can
    # see why
    (study / gbkfit.project.MARKER).write_text('format: other\n')
    workspace = Server(str(study), LocalExecutor()).workspace
    assert (workspace.root, workspace.projects()) == (str(study), ['.'])


@pytest.mark.parametrize('moment, use', [
    ('open', lambda workspace: workspace.open_project('study')),
    ('open', lambda workspace: workspace.writing('study').__enter__()),
    ('version', lambda workspace: workspace.open_current_project('study')),
    ('version', lambda workspace: workspace.writing('study').__enter__())])
def test_a_project_that_moves_as_it_is_opened_is_not_found(
        root, moment, use, monkeypatch):
    study = pathlib.Path(root, 'study')
    owner = gbkfit.project if moment == 'open' else gbkfit.project.Project
    now = getattr(owner, moment)

    def once_moved(project):
        if study.exists():
            study.rename(study.with_name('moved'))
        return now(project)
    monkeypatch.setattr(owner, moment, once_moved)
    with pytest.raises(NotFound, match='study'):
        use(Workspace(root))


def test_a_run_that_goes_as_it_is_opened_is_not_found(root, monkeypatch):
    run = pathlib.Path(root, 'study/runs/disk/1')
    write_fit(run).close('complete')
    opened = gbkfit.outputs.open

    def once_gone(path):
        shutil.rmtree(run)
        return opened(path)
    monkeypatch.setattr(gbkfit.outputs, 'open', once_gone)
    with pytest.raises(NotFound, match='disk, run 1'):
        Workspace(root).open_run('study/runs/disk/1')


def test_one_writes_in_a_project_at_a_time(root):
    workspace = Workspace(root)
    create_project(workspace, 'other')
    with concurrent.futures.ThreadPoolExecutor() as threads:
        with workspace.writing('study/params/disk.yaml'):
            waits = threads.submit(rename_project, workspace, 'study', 'new')
            # A write in another project does not wait
            threads.submit(
                write_notes, workspace, 'other', 'notes', ANY).result(5)
            with pytest.raises(TimeoutError):
                waits.result(0.2)
        waits.result(5)
    # The project has a new name now
    with pytest.raises(NotFound), workspace.writing('study'):
        pass


def test_files_of_one_name_at_once_are_all_kept(root):
    workspace = Workspace(root)
    for i in range(8):
        folder = pathlib.Path(root, f'night-{i}')
        folder.mkdir()
        fits.writeto(folder / 'cube.fits', np.full((2, 3), i))
    with concurrent.futures.ThreadPoolExecutor(8) as threads:
        names = list(threads.map(
            lambda i: import_data(workspace, 'study', f'night-{i}/cube.fits'),
            range(8)))
    assert len(set(names)) == 8
    for i, name in enumerate(names):
        assert (fits.getdata(workspace.file(name)) == i).all()


def test_each_write_in_a_project_tells_its_revision(root):
    told = []
    workspace = Workspace(root, told.append)
    overviews = Overviews(workspace)

    def heard():
        """Return the changes since the last call."""
        changes = told.copy()
        told.clear()
        return changes

    def now(project='study', **how):
        return ProjectChange(
            project=project, revision=overviews.read(project).revision, **how)

    gone = ProjectChange(project='study', revision=None)

    write_notes(workspace, 'study', 'notes', ANY)
    assert heard() == [now()]
    # A write that changes nothing or is refused gives no message
    write_notes(workspace, 'study', 'notes', ANY)
    with pytest.raises(NotFound):
        delete_piece(workspace, 'study', 'psfs', 'none', ANY)
    assert heard() == []
    # The piece is renamed inside a block that has already locked the
    # project, as a caller does that first checks whether the project is
    # idle
    with workspace.locked(workspace.path('study')):
        rename_piece(workspace, 'study', 'galaxies', 'disk', 'stars', ANY)
    assert heard() == [now(renamed=RenamedPiece(
        folder='galaxies', name='stars', before='disk'))]
    delete_piece(workspace, 'study', 'galaxies', 'stars', ANY)
    assert heard() == [now()]
    fits.writeto(pathlib.Path(root, 'cube.fits'), np.ones((2, 3)))
    file = import_data(workspace, 'study', 'cube.fits')
    assert heard() == [now()]
    delete_data(workspace, file)
    assert heard() == [now()]
    # Several writes in one block give one message
    with workspace.locked(workspace.path('study')):
        write_notes(workspace, 'study', 'more', ANY)
        write_notes(workspace, 'study', 'most', ANY)
    assert heard() == [now()]
    # A project is renamed, created and deleted
    rename_project(workspace, 'study', 'lecture')
    assert heard() == [
        now('lecture', moved_from='study'), gone]
    create_project(workspace, 'study')
    assert heard() == [now()]
    delete_project(workspace, 'study')
    assert heard() == [gone]


def test_data_sent_to_a_project_that_goes_meanwhile_make_it_not_anew(root):
    workspace = Workspace(root)

    async def chunks():
        yield b'SIMPLE'
        delete_project(workspace, 'study')
        yield b'T'

    with pytest.raises(NotFound):
        asyncio.run(receive_data(workspace, 'study', 'cube.fits', chunks()))
    assert os.listdir(root) == []


@pytest.mark.parametrize('folder, name', [
    ('study/runs/disk/2', 'disk, run 2'),
    ('runs/thin/disk/10', 'thin/disk, run 10'),
    ('runs/study/runs/disk/1', 'disk, run 1'),
    ('elsewhere', 'elsewhere')])
def test_a_run_is_called_by_its_setup_and_its_number(folder, name):
    assert run_name_of(folder) == name
