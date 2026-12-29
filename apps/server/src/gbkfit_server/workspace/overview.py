"""
What a project has: its pieces, and how they name each other (see
Project).
"""

import datetime
import itertools
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

import gbkfit.project
from gbkfit.config import FORMAT_VERSION
from gbkfit_server.model import Model, Time

from .comparisons import comparison_links
from .folders import PIECE_FOLDERS
from .piece_files import PieceRef, piece_file, piece_names
from .projects import ProjectName, project_name
from .revisions import NOTES, project_revision
from .text_files import read_yaml_quietly
from .workspace import Workspace


__all__ = [
    'Link',
    'Overviews',
    'Pair',
    'PieceSummary',
    'Project',
    'ProjectChanged'
]


class PieceSummary(PieceRef):
    """A piece (or a setup) of a project, but for its options."""
    file: str
    """Its file, in the workspace."""
    type: str | None
    """Its option 'type'; null if it has none."""
    modified: Time


class Link(Model):
    """A piece (or a setup) that names another, and that one."""
    source: PieceRef
    target: PieceRef
    is_missing: bool
    """Whether the target is not in the project (e.g. deleted)."""


class Pair(Model):
    """An observation that a setup pairs with a dataset, all by name."""
    setup: str
    observation: str
    dataset: str


class Project(ProjectName):
    """The index of a project."""
    revision: str
    """It changes with any file of its pieces, its notes or its data."""
    is_older: bool
    """
    Whether it was made with an older GBKFIT: nothing is written in it
    before it is migrated.
    """
    has_notes: bool
    pieces: tuple[PieceSummary, ...]
    """In the order of their folders, then of their names."""
    links: tuple[Link, ...]
    pairs: tuple[Pair, ...]


class ProjectChanged(Model):
    """
    The event of a write in a project through the server; what is
    changed there by others (e.g. an editor) is not followed.
    """
    type: Literal['project'] = 'project'
    project: str
    revision: str | None
    """That of the project now; null if it is no longer there."""
    moved_from: str | None = None
    """Its path before, if it was moved; that one is told of next."""


class _Facts(NamedTuple):
    """
    What the file of a piece (or a setup) says, and when it was last
    written (ns) and its size (bytes) as it was read: the type of the
    piece, the pieces that it names, and the observations that it pairs
    with a dataset (see _pairs_of).
    """
    written: tuple[int, int]
    type: str | None
    links: tuple[gbkfit.project.PieceRef, ...]
    pairs: tuple[tuple[str, str], ...]


class Overviews:
    """
    The projects of a workspace as they are read, each file of theirs
    once: again only if it was written since.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace
        # Of each project (its folder), by the pieces
        self._facts: dict[str, dict[gbkfit.project.PieceRef, _Facts]] = {}

    def read(self, relative: str) -> Project:
        """
        Return a project.

        Raises
        ------
        NotFound
            If the folder is not a project.
        """
        workspace = self._workspace
        target = workspace.open_project(relative)
        # Before its files, so that one that changes meanwhile is of
        # another revision
        revision = project_revision(target.path) or ''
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
        Return what the pieces of a project say, of their files, in
        their order, but those deleted meanwhile; those not written
        since they were read are not read again.
        """
        before = self._facts.get(project.path, {})
        written = {
            piece: at for piece, file in files.items()
            if (at := _written(file)) is not None}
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
    """Return the file of a piece of a project; of two, that of YAML."""
    try:
        return piece_file(project, folder, name)
    except ValueError:
        return Path(project.path, folder, f'{name}.yaml')


def _ref(piece: gbkfit.project.PieceRef) -> PieceRef:
    """Return a piece of the library as the contract names it."""
    return PieceRef(folder=piece.folder, name=piece.name)


def _written(file: Path) -> tuple[int, int] | None:
    """
    Return when a file was last written (ns) and its size (bytes); None
    if it is gone.
    """
    try:
        stat = os.stat(file)
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _time(ns: int) -> datetime.datetime:
    """Return a time in the time of the world, of its ns since 1970."""
    return datetime.datetime.fromtimestamp(ns / 1e9, datetime.UTC)


def _links_of(
        project: gbkfit.project.Project, others: Sequence[Path]
) -> dict[gbkfit.project.PieceRef, tuple[gbkfit.project.PieceRef, ...]]:
    """
    Return the pieces that each piece of a project names, but the pieces
    of some files: the library is given these as empty, which takes no
    time.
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
    Return what a piece of a folder says, of its options (whatever its
    file has).
    """
    if not isinstance(options, dict):
        return _Facts(written, None, links, ())
    kind = options.get('type')
    return _Facts(
        written, kind if isinstance(kind, str) else None, links,
        _pairs_of(options) if folder == 'setups' else ())


def _pairs_of(setup: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    """
    Return the observations that a setup (its options) pairs with a
    dataset, as it pairs them (by position): the names of the pieces of
    both (no pair of one that is in place).
    """
    def pieces(section: str) -> list[str | None]:
        items = setup.get(section)
        # A piece by name, or under a name of the setup ({name, use})
        names = [
            item.get('use') if isinstance(item, dict) else item
            for item in (items if isinstance(items, list) else [items])]
        return [name if isinstance(name, str) else None for name in names]

    return tuple(
        (observation, dataset) for observation, dataset in zip(
            pieces('observations'), pieces('datasets'), strict=False)
        if observation is not None and dataset is not None)


