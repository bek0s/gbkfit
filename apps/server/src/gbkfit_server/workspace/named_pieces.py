"""
What the options of the pieces of a project name, as the library reads
it: other pieces, and their datasets.
"""

import dataclasses
import os
import time
from collections.abc import Mapping
from typing import Any

import gbkfit.project
from gbkfit.config import paths_relative_to
from gbkfit.dataset import Dataset, dataset_parser
from gbkfit_server.errors import input_errors
from gbkfit_server.model import Options

from .drafts import PieceOrOptions
from .file_states import FileStates
from .named_files import named_files


__all__ = [
    'ReadDataset',
    'ResolvedPieces',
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
    ValueError
        If the project has no such piece, or it cannot be read.
    """
    return project.piece(folder, content) if isinstance(content, str) \
        else content


def resolve_pieces(
        project: gbkfit.project.Project, config: Mapping[str, Any]
) -> ResolvedPieces:
    """
    Put the pieces of a project where a configuration names them, by its
    sections (see gbkfit.project.resolve).

    Raises
    ------
    ConfigError
        If the project has no such piece, or it cannot be read.
    """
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
class ReadDataset:
    """
    A dataset, and the files that it was read from.
    """
    dataset: Dataset
    files: FileStates


def read_dataset(
        project: gbkfit.project.Project, dataset: str | Mapping[str, Any]
) -> ReadDataset:
    """
    Read a dataset of a project: a piece of it by name, or the options
    of one (its files relative to the project).

    Raises
    ------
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
        project: gbkfit.project.Project, dataset: str | Mapping[str, Any]
) -> Dataset:
    """Return a dataset of a project (see read_dataset)."""
    return read_dataset(project, dataset).dataset
