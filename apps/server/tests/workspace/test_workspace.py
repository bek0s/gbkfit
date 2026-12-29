"""The workspace: its projects, and the files it reads and writes."""

import io
import os
import pathlib

import pytest

import gbkfit.project
from gbkfit_server.errors import Invalid
from gbkfit_server.runs.executor import LocalExecutor
from gbkfit_server.server import Server
from gbkfit_server.workspace.overview import project_overview
from gbkfit_server.workspace.pieces import (
    copy_piece,
    create_piece,
    update_piece,
)


def test_texts_are_written_in_utf_8(root, monkeypatch):
    # Where the encoding of texts is another by default, as on Windows
    text_encoding = io.text_encoding
    monkeypatch.setattr(io, 'text_encoding', lambda encoding, *args: (
        'latin-1' if encoding is None else text_encoding(encoding, *args)))
    server = Server(root, LocalExecutor())
    server.workspace.write_text('study/README.md', 'σ = 8 km/s')
    assert pathlib.Path(root, 'study/README.md').read_bytes() \
        == 'σ = 8 km/s'.encode()
    assert server.workspace.read_text('study/README.md') == 'σ = 8 km/s'


@pytest.mark.parametrize('write', [
    lambda server: server.workspace.write_text('study/README.md', 'new'),
    lambda server: create_piece(
        server.workspace, 'study', 'comparisons', 'new', dict(runs=[])),
    lambda server: update_piece(
        server.workspace, 'study/comparisons/old.yaml', dict(runs=[])),
    lambda server: copy_piece(server.workspace, 'study/params/disk.yaml'),
    lambda server: server.preferences.update(dict(theme='clay')),
], ids=['notes', 'new comparison', 'comparison', 'copy', 'preferences'])
def test_a_write_that_fails_leaves_the_files_as_they_were(
        root, user_home, monkeypatch, write):
    server = Server(root, LocalExecutor())
    server.workspace.write_text('study/README.md', 'old')
    create_piece(
        server.workspace, 'study', 'comparisons', 'old',
        dict(runs=['runs/disk/1']))
    server.preferences.update(dict(theme='glacier'))

    def files():
        return {
            path: path.read_text() for folder in (root, user_home)
            for path in pathlib.Path(folder).rglob('*') if path.is_file()}

    def fail(source, target):
        raise OSError("the disk is full")

    before = files()
    monkeypatch.setattr(os, 'replace', fail)
    # Said as it is, or as an error of the request
    with pytest.raises((OSError, Invalid), match='the disk is full'):
        write(server)
    assert files() == before


def test_the_workspace_has_projects_and_stays_in_its_folder(root):
    server = Server(root, LocalExecutor())
    assert server.workspace.projects() == ['study']
    project = project_overview(server.workspace, 'study')
    assert project.pieces['setups'] == ['disk']
    assert project.pieces['observations'] == ['image']
    with pytest.raises(Invalid, match="out of the workspace"):
        server.workspace.read_text('../elsewhere.yaml')


def test_a_folder_in_a_project_stands_for_the_project(root):
    study = pathlib.Path(root, 'study')
    assert not Server(root, LocalExecutor()).workspace.is_project
    for folder in (study, study / 'observations'):
        workspace = Server(str(folder), LocalExecutor()).workspace
        assert (workspace.root, workspace.is_project) == (str(study), True)
        assert workspace.projects() == ['.']
    # One that cannot be read is served too, to say why
    (study / gbkfit.project.MARKER).write_text('format: other\n')
    workspace = Server(str(study), LocalExecutor()).workspace
    assert (workspace.root, workspace.projects()) == (str(study), ['.'])
