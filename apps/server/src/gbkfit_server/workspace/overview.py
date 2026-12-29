"""
What a project has: its pieces, setups and runs, and how they name each
other (see ProjectOverview).
"""

import dataclasses
import datetime
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

import gbkfit.outputs
import gbkfit.project
from gbkfit.config import FORMAT_VERSION

from .comparisons import comparison_links
from .piece_files import STUDIO_PIECES, PieceReference, piece_names, piece_path
from .run_folders import run_status
from .text_files import read_yaml_quietly
from .workspace import Workspace


__all__ = [
    'PieceLink',
    'ProjectInfo',
    'ProjectOverview',
    'ProjectRun',
    'SetupPair',
    'project_overview'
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


class ProjectRun(BaseModel):
    """
    A run of a setup of a project (see gbkfit.project.Project.runs): the
    name of the setup, the number of the run, and its folder (relative
    to the workspace).
    """
    setup: str
    number: int
    path: str


class ProjectInfo(BaseModel):
    """
    A project: its path, the names of its pieces and setups by folder
    (e.g. 'galaxies'), its runs (see ProjectRun), and its links: each
    piece or setup that names a piece, with the piece it names
    (see PieceLink). Also whether it has notes (its README.md), the file
    of each piece (YAML or JSON; relative to the workspace), the type
    of each piece that has one (its option 'type'), and when the file of
    each piece last changed (ISO 8601, UTC), by folder and name, the
    observations paired with a dataset in a setup (see SetupPair), and
    the status of the latest run of each setup that has run ('running',
    'complete', 'failed', 'interrupted' or 'paused'; see RunInfo), by
    name; and whether it was made with an older GBKFIT: nothing is
    written in it before it is migrated.
    """
    path: str
    pieces: dict[str, list[str]]
    runs: list[ProjectRun]
    links: list[PieceLink]
    notes: bool = False
    files: dict[str, dict[str, str]] = {}
    types: dict[str, dict[str, str]] = {}
    modified: dict[str, dict[str, str]] = {}
    pairs: list[SetupPair] = []
    latest: dict[str, str] = {}
    older: bool = False


@dataclasses.dataclass
class ProjectOverview:
    """
    A project: its path, the names of its pieces and setups by folder
    (and of the pieces of the Studio, e.g. its comparisons), its runs
    ({setup, number, path}, the path relative to the workspace;
    see gbkfit.project.Project.runs), and its links: each piece or setup
    that names a piece, with the piece it names and whether that piece
    is missing ({source: {folder, name}, target: {folder, name},
    missing}; see gbkfit.project.Project.links). Also: whether it has
    notes (its README.md), the file of each piece (YAML or JSON;
    relative to the workspace), the type of each piece that has one (its
    option 'type'), and when the file of each piece last changed (ISO
    8601, UTC), by folder and name; the observations paired with a
    dataset in a setup, both by name ({setup, observation, dataset}; see
    _pairs); the status of the latest run of each setup that has run
    (see run_status), by name; and whether it is of an older version of
    the format: nothing is written in it before it is migrated (see
    migrate_project).
    """
    path: str
    pieces: dict[str, list[str]]
    runs: list[dict[str, Any]]
    links: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    notes: bool = False
    files: dict[str, dict[str, str]] = dataclasses.field(
        default_factory=dict)
    types: dict[str, dict[str, str]] = dataclasses.field(default_factory=dict)
    modified: dict[str, dict[str, str]] = dataclasses.field(
        default_factory=dict)
    pairs: list[dict[str, str]] = dataclasses.field(default_factory=list)
    latest: dict[str, str] = dataclasses.field(default_factory=dict)
    older: bool = False


def project_overview(workspace: Workspace, relative: str) -> ProjectOverview:
    """
    Return a project.

    Raises
    ------
    NotFound
        If the folder is not a project.
    """
    target = workspace.open_project(relative)
    pieces = {
        folder: piece_names(target, folder)
        for folder in (*gbkfit.project.FOLDERS, *STUDIO_PIECES)}
    files = {
        folder: {
            name: file for name in names
            if (file := piece_path(target, folder, name)) is not None}
        for folder, names in pieces.items()}
    runs = target.runs()
    links = [
        dict(source=dict(folder=source[0], name=source[1]),
             target=dict(folder=folder, name=name),
             missing=name not in pieces.get(folder, ()))
        for source, (folder, name)
        in [*target.links(), *comparison_links(target)]]
    return ProjectOverview(
        workspace.relative(target.path), pieces,
        [dict(setup=run.setup, number=run.number,
              path=workspace.relative(run.path)) for run in runs],
        links,
        notes=Path(target.path, 'README.md').is_file(),
        files={
            folder: {
                name: workspace.relative(str(file))
                for name, file in paths.items()}
            for folder, paths in files.items()},
        types=_types(files),
        modified=_modified(files),
        pairs=_pairs(files.get('setups', {})),
        latest=_latest_runs(runs),
        older=target.version() < FORMAT_VERSION)


def _types(
        files: dict[str, dict[str, Path]]
) -> dict[str, dict[str, str]]:
    """
    Return the type of each piece of a project that has one (its option
    'type'), by folder and name, of their files.
    """
    types: dict[str, dict[str, str]] = {}
    for folder, paths in files.items():
        for name, path in paths.items():
            options = read_yaml_quietly(path)
            if isinstance(options, dict) \
                    and isinstance(kind := options.get('type'), str):
                types.setdefault(folder, {})[name] = kind
    return types


def _pairs(setups: dict[str, Path]) -> list[dict[str, str]]:
    """
    Return the observations that setups pair with a dataset, as they
    pair them (by position), of the files of the setups by name: the
    names of the pieces of both (no pair of one that is in place).
    """
    def pieces(options: dict[str, Any], section: str) -> list[str | None]:
        items = options.get(section)
        # A piece by name, or under a name of the setup ({name, use})
        names = [
            item.get('use') if isinstance(item, dict) else item
            for item in (items if isinstance(items, list) else [items])]
        return [name if isinstance(name, str) else None for name in names]

    pairs = []
    for setup, path in setups.items():
        options = read_yaml_quietly(path)
        if not isinstance(options, dict):
            continue
        pairs.extend(
            dict(setup=setup, observation=observation, dataset=dataset)
            for observation, dataset in zip(
                pieces(options, 'observations'), pieces(options, 'datasets'),
                strict=False)
            if observation is not None and dataset is not None)
    return pairs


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


def _latest_runs(runs: Sequence[gbkfit.project.RunRef]) -> dict[str, str]:
    """
    Return the status of the latest run of each setup that has run, by
    name, of the runs of a project in their order (see
    gbkfit.project.Project.runs); none of one whose manifest cannot be
    read (e.g. as it is made).
    """
    latest = {run.setup: run for run in runs}
    statuses = {}
    for name, run in latest.items():
        try:
            statuses[name] = run_status(gbkfit.outputs.open(run.path))
        except (ValueError, KeyError):
            continue
    return statuses
