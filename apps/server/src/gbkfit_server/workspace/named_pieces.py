"""
What the options of the pieces of a project name, as the library reads
it: other pieces, and their datasets.
"""

import dataclasses
import os
import time
from collections.abc import Mapping, Sequence
from typing import Any

import gbkfit.project
from gbkfit.config import paths_relative_to
from gbkfit.dataset import Dataset, dataset_parser
from gbkfit.params import merge_layers
from gbkfit_server.errors import NotFound, input_errors
from gbkfit_server.files.states import NO_FILES, FileStates
from gbkfit_server.model import Options

from .drafts import Draft, PieceOrOptions
from .named_files import named_files
from .piece_files import piece_file
from .workspace import Workspace


__all__ = [
    'GivenValues',
    'ReadDataset',
    'ResolvedPieces',
    'draft_options',
    'given_values',
    'load_dataset',
    'piece_options',
    'read_dataset',
    'resolve_pieces'
]


@dataclasses.dataclass(frozen=True)
class ResolvedPieces:
    """
    Pieces of a project, put where a configuration names them.

    Attributes
    ----------
    config : dict
        The configuration.
    files : FileStates
        The files of the pieces and those that they name (e.g. of data).
    """
    config: dict[str, Any]
    files: FileStates


def piece_options(
        project: gbkfit.project.Project, folder: str, content: PieceOrOptions
) -> Options:
    """
    Return the options of a piece of a folder of a project, by its name,
    or as they are given.

    Raises
    ------
    NotFound
        If the project has no such piece.
    Invalid
        If it cannot be read.
    """
    _check_there(project, folder, content)
    with input_errors():
        return project.piece(folder, content) \
            if isinstance(content, str) else content


def draft_options(
        workspace: Workspace, draft: Draft, folder: str
) -> tuple[gbkfit.project.Project, Options]:
    """
    Return the project of a draft of a piece of a folder, and the
    options of the piece (see piece_options).

    Raises
    ------
    NotFound
        If there is no such project, or no such piece in it.
    Invalid
        If the piece cannot be read.
    """
    project = workspace.open_project(draft.project)
    return project, piece_options(project, folder, draft.content)


def _check_there(
        project: gbkfit.project.Project, folder: str, content: PieceOrOptions
) -> None:
    """Check that a project has a piece that is given by its name."""
    if isinstance(content, str) and content not in project.names(folder):
        raise NotFound(f"no piece '{content}' of {folder}")


def resolve_pieces(
        project: gbkfit.project.Project,
        config: Mapping[str, Sequence[PieceOrOptions]]
) -> ResolvedPieces:
    """
    Put the pieces of a project where a configuration names them, by its
    sections, each of the folder of its name (see
    gbkfit.project.resolve).

    Raises
    ------
    NotFound
        If the project has no such piece.
    ConfigError
        If one cannot be read, or names another that is not there.
    """
    for folder, contents in config.items():
        for content in contents:
            _check_there(project, folder, content)
    since = time.time_ns()
    # A file that is not there, the source of what is in place
    resolved = gbkfit.project.resolve(
        config, os.path.join(project.path, 'observe.yaml'), project)
    return ResolvedPieces(resolved.config, FileStates.of([
        *(os.path.join(project.path, file)
          for file in resolved.sources.files()),
        *(named.path
          for named in named_files(resolved.config, project.path))], since))


@dataclasses.dataclass(frozen=True)
class GivenValues:
    """
    The values that the parameters of a galaxy or a lens are given.

    Attributes
    ----------
    properties : dict
        The values, by the parameters or their elements.
    files : FileStates
        The files that have them.
    """
    properties: Options
    files: FileStates


def given_values(
        project: gbkfit.project.Project, content: PieceOrOptions,
        values: Options
) -> GivenValues:
    """
    Return the values that the parameters of a galaxy or a lens of a
    project are given: of a piece by its name, with those that it is
    saved with, of the parameters that are given none.

    Raises
    ------
    Invalid
        If the saved ones cannot be read.
    """
    if not isinstance(content, str):
        return GivenValues(values, NO_FILES)
    with input_errors():
        file, since = piece_file(project, 'params', content), time.time_ns()
        saved = project.piece('params', content) if file.is_file() else {}
        both, _ = merge_layers([
            dict(properties=saved.get('properties') or {}),
            dict(properties=values)])
        return GivenValues(
            both['properties'], FileStates.of([str(file)], since))


@dataclasses.dataclass(frozen=True)
class ReadDataset:
    """
    A dataset, and the files that it was read from.
    """
    dataset: Dataset
    files: FileStates


def read_dataset(
        project: gbkfit.project.Project, dataset: PieceOrOptions
) -> ReadDataset:
    """
    Read a dataset of a project: a piece of it by name, or the options
    of one (its files relative to the project).

    Raises
    ------
    NotFound
        If the project has no such dataset.
    Invalid
        If the dataset cannot be read.
    """
    with input_errors():
        resolved = resolve_pieces(project, dict(datasets=[dataset]))
        with paths_relative_to(project.path):
            return ReadDataset(
                dataset_parser.load(resolved.config['datasets'][0]),
                resolved.files)


def load_dataset(
        project: gbkfit.project.Project, dataset: PieceOrOptions
) -> Dataset:
    """Return a dataset of a project (see read_dataset)."""
    return read_dataset(project, dataset).dataset
