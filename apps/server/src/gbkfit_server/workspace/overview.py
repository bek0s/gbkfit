"""
The overview of a project: its pieces, and the links between them (see
Project).
"""

import datetime
import itertools
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import gbkfit.project
from gbkfit.config import FORMAT_VERSION
from gbkfit_server.files.states import file_state
from gbkfit_server.files.text import read_yaml_quietly
from gbkfit_server.model import Model, Time

from .comparisons import comparison_links
from .folders import PIECE_FOLDERS
from .piece_files import PieceRef, piece_file, piece_names
from .projects import ProjectSummary, project_name
from .revisions import NOTES, data_revision, project_revision
from .workspace import Workspace


__all__ = [
    'Link',
    'Overviews',
    'Pair',
    'PieceSummary',
    'Project'
]


class PieceSummary(PieceRef):
    """A piece of a project, without its options."""
    file: str
    """The path of the file in the workspace."""
    type: str | None
    """The option 'type' of the piece; null if the piece has none."""
    modified: Time


class Link(Model):
    """A piece that names another piece."""
    source: PieceRef
    target: PieceRef
    is_missing: bool
    """
    Whether the project has no such target, e.g. because it was deleted.
    """


class Pair(Model):
    """
    An observation and the dataset that a setup pairs with it, by name.
    """
    setup: str
    observation: str
    dataset: str


class Project(ProjectSummary):
    """The overview of a project."""
    revision: str
    """
    The revision changes whenever a piece, the notes or a data file of
    the project changes.
    """
    data_revision: str
    """
    The revision changes whenever a data file of the project changes.
    """
    is_older: bool
    """
    Whether an older GBKFIT has made the project. It must be migrated
    before anything can be written in it.
    """
    has_notes: bool
    pieces: tuple[PieceSummary, ...]
    """The pieces, sorted by folder and then by name."""
    links: tuple[Link, ...]
    pairs: tuple[Pair, ...]


class _Facts(NamedTuple):
    """
    The content of the file of a piece that the overview needs.

    Attributes
    ----------
    written : tuple of int
        The time of the last write in ns, and the size in bytes, when
        the file was read.
    type : str or None
        The type of the piece.
    links : tuple of PieceRef
        The pieces that the piece names.
    pairs : tuple of tuple
        The observations and datasets that a setup pairs (see
        _pairs_of).
    """
    written: tuple[int, int]
    type: str | None
    links: tuple[gbkfit.project.PieceRef, ...]
    pairs: tuple[tuple[str, str], ...]


class Overviews:
    """
    The overviews of the projects of a workspace. A file is read only if
    it has changed since it was last read.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace
        # The facts of the pieces, by the folder of the project
        self._facts: dict[str, dict[gbkfit.project.PieceRef, _Facts]] = {}

    def read(self, relative: str) -> Project:
        """
        Return the overview of a project.

        Raises
        ------
        NotFound
            If the folder is not a project.
        """
        workspace = self._workspace
        target = workspace.open_project(relative)
        # The revisions are taken before the files are read. If a file
        # changes in between, the overview then has an old revision, and
        # is read again.
        revision = project_revision(target.path) or ''
        of_data = data_revision(target.path)
        files = {
            gbkfit.project.PieceRef(folder, name):
                _file_of(target, folder, name)
            for folder in PIECE_FOLDERS
            for name in piece_names(target, folder)}
        facts = self._read_facts(target, files)
        links = [
            gbkfit.project.Link(source, piece)
            for source, fact in facts.items() for piece in fact.links]
        path = workspace.relative(target.path)
        return Project(
            path=path,
            name=project_name(workspace, path),
            revision=revision,
            data_revision=of_data,
            is_older=target.version() < FORMAT_VERSION,
            has_notes=os.path.isfile(os.path.join(target.path, NOTES)),
            pieces=tuple(
                PieceSummary(
                    folder=piece.folder, name=piece.name,
                    file=workspace.relative(str(files[piece])),
                    type=fact.type, modified=_time(fact.written[0]))
                for piece, fact in facts.items()),
            links=tuple(
                Link(source=_ref(link.source), target=_ref(link.target),
                     is_missing=link.target not in files)
                for link in [*links, *comparison_links(target)]),
            pairs=tuple(
                Pair(setup=setup, observation=observation, dataset=dataset)
                for (_, setup), fact in facts.items()
                for observation, dataset in fact.pairs))

    def _read_facts(
            self, project: gbkfit.project.Project,
            files: Mapping[gbkfit.project.PieceRef, Path]
    ) -> dict[gbkfit.project.PieceRef, _Facts]:
        """
        Return the facts of the pieces of a project, in the order of
        `files`. Pieces that have been deleted in the meantime are left
        out. Files that have not changed since the last time are not
        read again.
        """
        before = self._facts.get(project.path, {})
        written = {
            piece: at for piece, file in files.items()
            if (at := file_state(file)) is not None}
        changed = {
            piece: file for piece, file in files.items()
            if piece in written
            and (piece not in before
                 or before[piece].written != written[piece])}
        unchanged = [file for piece, file in files.items()
                     if piece not in changed]
        links = _links_of(project, unchanged) if changed else {}
        read = {
            piece: _facts_of(
                piece.folder, read_yaml_quietly(file), written[piece],
                links.get(piece, ()))
            for piece, file in changed.items()}
        facts = {piece: read.get(piece) or before[piece] for piece in written}
        self._facts[project.path] = facts
        return facts


def _file_of(
        project: gbkfit.project.Project, folder: str, name: str) -> Path:
    """
    Return the file of a piece. If a piece has two files, return the
    YAML file.
    """
    try:
        return piece_file(project, folder, name)
    except ValueError:
        return Path(project.path, folder, f'{name}.yaml')


def _ref(piece: gbkfit.project.PieceRef) -> PieceRef:
    """Return the reference to a piece as a shape of the contract."""
    return PieceRef(folder=piece.folder, name=piece.name)


def _time(ns: int) -> datetime.datetime:
    """Return a time as a UTC date and time, from its ns since 1970."""
    return datetime.datetime.fromtimestamp(ns / 1e9, datetime.UTC)


def _links_of(
        project: gbkfit.project.Project, others: Sequence[Path]
) -> dict[gbkfit.project.PieceRef, tuple[gbkfit.project.PieceRef, ...]]:
    """
    Return the pieces that each piece of a project names. The files in
    `others` are not read, which saves time. The library gets them as
    empty files.
    """
    empty = {str(file): '{}' for file in others}
    links = gbkfit.project.Project(project.path, empty).links()
    return {
        source: tuple(link.target for link in of_source)
        for source, of_source
        in itertools.groupby(links, key=lambda link: link.source)}


def _facts_of(
        folder: str, options: Any, written: tuple[int, int],
        links: tuple[gbkfit.project.PieceRef, ...]
) -> _Facts:
    """
    Return the facts of a piece from its options. The options can be
    anything, because the file is not checked.
    """
    if not isinstance(options, dict):
        return _Facts(written, None, links, ())
    kind = options.get('type')
    return _Facts(
        written, kind if isinstance(kind, str) else None, links,
        _pairs_of(options) if folder == 'setups' else ())


def _pairs_of(setup: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    """
    Return the names of the observations and datasets that a setup
    pairs. A setup pairs them by position. A pair is left out if one of
    the two is not a piece but is written in the setup itself.
    """
    def pieces(section: str) -> list[str | None]:
        items = setup.get(section)
        # An item is the name of a piece, or {name, use} with a name of
        # its own in the setup
        names = [
            item.get('use') if isinstance(item, dict) else item
            for item in (items if isinstance(items, list) else [items])]
        return [name if isinstance(name, str) else None for name in names]

    return tuple(
        (observation, dataset) for observation, dataset in zip(
            pieces('observations'), pieces('datasets'), strict=False)
        if observation is not None and dataset is not None)


