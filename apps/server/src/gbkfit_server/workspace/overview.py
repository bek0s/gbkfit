"""
What a project has: its pieces and setups, and how they name each other
(see ProjectOverview).
"""

import dataclasses
import datetime
import itertools
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

from pydantic import BaseModel

import gbkfit.project
from gbkfit.config import FORMAT_VERSION

from .comparisons import comparison_links
from .piece_files import STUDIO_PIECES, PieceReference, piece_names, piece_path
from .text_files import read_yaml_quietly
from .workspace import Workspace


__all__ = [
    'Overviews',
    'PieceLink',
    'ProjectInfo',
    'ProjectOverview',
    'SetupPair'
]


class PieceLink(BaseModel):
    """
    A piece (or a setup) that names a piece (source), the piece it names
    (target), and whether that piece is missing (named, but not in the
    project: e.g. deleted).
    """
    source: PieceReference
    target: PieceReference
    missing: bool


class SetupPair(BaseModel):
    """
    An observation that a setup pairs with a dataset, all by name.
    """
    setup: str
    observation: str
    dataset: str


class ProjectInfo(BaseModel):
    """
    A project: its path, the names of its pieces and setups by folder
    (e.g. 'galaxies'), and its links: each piece or setup that names a
    piece, with the piece it names (see PieceLink). Also whether it has
    notes (its README.md), the file of each piece (YAML or JSON;
    relative to the workspace), the type of each piece that has one (its
    option 'type'), and when the file of each piece last changed (ISO
    8601, UTC), by folder and name, the observations paired with a
    dataset in a setup (see SetupPair), and whether it was made with an
    older GBKFIT: nothing is written in it before it is migrated.
    """
    path: str
    pieces: dict[str, list[str]]
    links: list[PieceLink]
    notes: bool = False
    files: dict[str, dict[str, str]] = {}
    types: dict[str, dict[str, str]] = {}
    modified: dict[str, dict[str, str]] = {}
    pairs: list[SetupPair] = []
    older: bool = False


@dataclasses.dataclass
class ProjectOverview:
    """
    A project: its path, the names of its pieces and setups by folder
    (and of the pieces of the Studio, e.g. its comparisons), and its
    links: each piece or setup that names a piece, with the piece it
    names and whether that piece is missing ({source: {folder, name},
    target: {folder, name}, missing}; see gbkfit.project.Project.links).
    Also: whether it has notes (its README.md), the file of each piece
    (YAML or JSON; relative to the workspace), the type of each piece
    that has one (its option 'type'), and when the file of each piece
    last changed (ISO 8601, UTC), by folder and name; the observations
    paired with a dataset in a setup, both by name ({setup, observation,
    dataset}; see _pairs_of); and whether it is of an older version of
    the format: nothing is written in it before it is migrated (see
    migrate_project).
    """
    path: str
    pieces: dict[str, list[str]]
    links: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    notes: bool = False
    files: dict[str, dict[str, str]] = dataclasses.field(
        default_factory=dict)
    types: dict[str, dict[str, str]] = dataclasses.field(default_factory=dict)
    modified: dict[str, dict[str, str]] = dataclasses.field(
        default_factory=dict)
    pairs: list[dict[str, str]] = dataclasses.field(default_factory=list)
    older: bool = False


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

    def read(self, relative: str) -> ProjectOverview:
        """
        Return a project.

        Raises
        ------
        NotFound
            If the folder is not a project.
        """
        target = self._workspace.open_project(relative)
        pieces = {
            folder: piece_names(target, folder)
            for folder in (*gbkfit.project.FOLDERS, *STUDIO_PIECES)}
        files = {
            folder: {
                name: file for name in names
                if (file := piece_path(target, folder, name)) is not None}
            for folder, names in pieces.items()}
        facts = self._read_facts(target, {
            gbkfit.project.PieceRef(folder, name): file
            for folder, paths in files.items()
            for name, file in paths.items()})
        types: dict[str, dict[str, str]] = {}
        for (folder, name), fact in facts.items():
            if fact.type is not None:
                types.setdefault(folder, {})[name] = fact.type
        named = [
            (source, piece)
            for source, fact in facts.items() for piece in fact.links]
        return ProjectOverview(
            self._workspace.relative(target.path), pieces,
            [dict(source=dict(folder=source[0], name=source[1]),
                  target=dict(folder=folder, name=name),
                  missing=name not in pieces.get(folder, ()))
             for source, (folder, name)
             in itertools.chain(named, comparison_links(target))],
            notes=Path(target.path, 'README.md').is_file(),
            files={
                folder: {
                    name: self._workspace.relative(str(file))
                    for name, file in paths.items()}
                for folder, paths in files.items()},
            types=types,
            modified=_modified(files),
            pairs=[
                dict(setup=setup, observation=observation, dataset=dataset)
                for (_, setup), fact in facts.items()
                for observation, dataset in fact.pairs],
            older=target.version() < FORMAT_VERSION)

    def _read_facts(
            self, project: gbkfit.project.Project,
            files: Mapping[gbkfit.project.PieceRef, Path]
    ) -> dict[gbkfit.project.PieceRef, _Facts]:
        """
        Return what the pieces of a project say, of their files, in
        their order; those not written since they were read are not read
        again.
        """
        before = self._facts.get(project.path, {})
        facts = {}
        written = {piece: _written(file) for piece, file in files.items()}
        changed = {
            piece for piece, at in written.items()
            if piece not in before or before[piece].written != at}
        links = _links_of(project, files, changed)
        for piece, file in files.items():
            if piece not in changed:
                facts[piece] = before[piece]
                continue
            options = read_yaml_quietly(file)
            facts[piece] = _Facts(
                written[piece], _type_of(options), links.get(piece, ()),
                _pairs_of(options) if piece.folder == 'setups' else ())
        self._facts[project.path] = facts
        return facts


def _written(file: Path) -> tuple[int, int]:
    """Return when a file was last written (ns) and its size (bytes)."""
    stat = os.stat(file)
    return stat.st_mtime_ns, stat.st_size


def _links_of(
        project: gbkfit.project.Project,
        files: Mapping[gbkfit.project.PieceRef, Path],
        pieces: Iterable[gbkfit.project.PieceRef]
) -> dict[
        gbkfit.project.PieceRef, tuple[gbkfit.project.PieceRef, ...]]:
    """
    Return what some of the pieces of a project name, by the pieces, of
    the files of all: the others are given to the library as empty,
    which takes no time.
    """
    pieces = set(pieces)
    if not pieces:
        return {}
    empty = {
        str(file): '{}' for piece, file in files.items()
        if piece not in pieces}
    links = gbkfit.project.Project(project.path, empty).links()
    return {
        source: tuple(link.target for link in of_source)
        for source, of_source
        in itertools.groupby(links, key=lambda link: link.source)}


def _type_of(options: Any) -> str | None:
    """Return the type of a piece (its option 'type'), if it has one."""
    kind = options.get('type') if isinstance(options, dict) else None
    return kind if isinstance(kind, str) else None


def _pairs_of(setup: Any) -> tuple[tuple[str, str], ...]:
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

    if not isinstance(setup, dict):
        return ()
    return tuple(
        (observation, dataset) for observation, dataset in zip(
            pieces('observations'), pieces('datasets'), strict=False)
        if observation is not None and dataset is not None)


def _modified(
        files: dict[str, dict[str, Path]]
) -> dict[str, dict[str, str]]:
    """
    Return when the file of each piece of a project last changed (ISO
    8601, UTC), by folder and name, of their files.
    """
    return {
        folder: {
            name: datetime.datetime.fromtimestamp(
                path.stat().st_mtime, datetime.UTC).isoformat()
            for name, path in paths.items()}
        for folder, paths in files.items() if paths}
