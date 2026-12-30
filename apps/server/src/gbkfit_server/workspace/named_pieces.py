"""
The pieces that configurations of a project name, read by the library:
their options, their parameter values and their datasets.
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
    A configuration with the options of the pieces in place of their
    names.

    Attributes
    ----------
    config : dict
        The configuration.
    files : FileStates
        The files of the pieces, and the files that the pieces name,
        e.g. data files.
    """
    config: dict[str, Any]
    files: FileStates


def piece_options(
        project: gbkfit.project.Project, folder: str, content: PieceOrOptions
) -> Options:
    """
    Return the options of a piece of a project. If the options are given
    instead of a name, they are returned unchanged.

    Raises
    ------
    NotFound
        If the project has no piece of this name.
    Invalid
        If the piece cannot be read.
    """
    _check_there(project, folder, content)
    with input_errors():
        return project.piece(folder, content) \
            if isinstance(content, str) else content


def draft_options(
        workspace: Workspace, draft: Draft, folder: str
) -> tuple[gbkfit.project.Project, Options]:
    """
    Return the project of a draft, and the options of the draft (see
    piece_options).

    Raises
    ------
    NotFound
        If the project does not exist, or has no piece of this name.
    Invalid
        If the piece cannot be read.
    """
    project = workspace.open_project(draft.project)
    return project, piece_options(project, folder, draft.content)


def _check_there(
        project: gbkfit.project.Project, folder: str, content: PieceOrOptions
) -> None:
    """
    Check that a project has a piece, if the piece is given by name.
    """
    if isinstance(content, str) and content not in project.names(folder):
        raise NotFound(f"no piece '{content}' of {folder}")


def resolve_pieces(
        project: gbkfit.project.Project,
        config: Mapping[str, Sequence[PieceOrOptions]]
) -> ResolvedPieces:
    """
    Put the options of pieces in place of their names in a configuration
    (see gbkfit.project.resolve).

    Parameters
    ----------
    project : Project
        The project of the pieces.
    config : Mapping
        The pieces for each section of the configuration. The names of
        the sections are those of the folders of the pieces.

    Raises
    ------
    NotFound
        If the project has no piece of a given name.
    ConfigError
        If a piece cannot be read, or names another piece that does not
        exist.
    """
    for folder, contents in config.items():
        for content in contents:
            _check_there(project, folder, content)
    since = time.time_ns()
    # The library needs the file of the configuration, for its folder
    # and its messages. This file need not exist.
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
    The values given to the parameters of a galaxy or a lens.

    Attributes
    ----------
    properties : dict
        The values by the names of the parameters or of their elements.
    files : FileStates
        The files that the values were read from.
    """
    properties: Options
    files: FileStates


def given_values(
        project: gbkfit.project.Project, content: PieceOrOptions,
        values: Options
) -> GivenValues:
    """
    Return the values given to the parameters of a galaxy or a lens. If
    the piece is given by name, parameters without a value in `values`
    have their saved values.

    Raises
    ------
    Invalid
        If the saved values cannot be read.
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
    """A dataset, and the files that it was read from."""
    dataset: Dataset
    files: FileStates


def read_dataset(
        project: gbkfit.project.Project, dataset: PieceOrOptions
) -> ReadDataset:
    """
    Read a dataset of a project, given by its name or by its options.
    File names in the options are relative to the project.

    Raises
    ------
    NotFound
        If the project has no dataset of this name.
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
