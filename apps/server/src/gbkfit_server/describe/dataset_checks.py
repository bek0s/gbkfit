"""
What a dataset of a project is, by the headers of its files, and what is
wrong with it, for a list of them.
"""

import os
import time
from collections.abc import Iterator, Mapping
from typing import Any

from pydantic import ValidationError

import gbkfit.project
from gbkfit.config import config_leaves
from gbkfit.dataset import Dataset, dataset_parser
from gbkfit.tasks.prep import preparation_path
from gbkfit_server.errors import Invalid, ServiceError, input_errors
from gbkfit_server.model import (
    Model,
    OptionPath,
    Options,
    Problem,
    Problems,
)
from gbkfit_server.workspace.drafts import Draft
from gbkfit_server.workspace.file_states import NO_FILES, FileStates
from gbkfit_server.workspace.named_pieces import resolve_pieces
from gbkfit_server.workspace.reading import Reading, SpectralReading
from gbkfit_server.workspace.workspace import Workspace

from .checks import Found
from .data_files import DataArray, DataFileRequest, describe_data_file
from .datasets import dataset_problems


__all__ = [
    'DatasetCheck',
    'DatasetChecks',
    'DatasetFile',
    'check_dataset'
]


# The options of a dataset, or of an item of it, that name arrays of
# files
_ARRAYS = 'data', 'mask', 'error', 'footprint'

# The options of the steps and the references of a grid, which the
# headers of the files of a dataset that has them need not have
_GRID = 'step', 'rpix', 'rval'


class DatasetFile(Model):
    """A file of an array of a dataset, as the dataset reads it."""
    option: OptionPath
    """That names it (e.g. ('moment1', 'mask'))."""
    array: DataArray | None
    """The one that it names; null: it cannot be read."""
    problem: str | None
    """Why it cannot be read; null: it can."""
    is_prepared: bool
    """Whether there is a record of how it was prepared."""


class DatasetCheck(Problems):
    """
    What a dataset is, as it is saved. Its problems are those of how its
    files fit together; those of each array are its own.
    """
    name: str
    files: tuple[DatasetFile, ...]
    """In the order of its options."""


class DatasetChecks(Model):
    """The datasets of a project, checked."""
    checks: tuple[DatasetCheck, ...]
    """In the order of their names, but those not checked yet."""
    nleft: int
    """How many these are: they are checked as it is asked again."""


def check_dataset(
        workspace: Workspace, project: gbkfit.project.Project, name: str
) -> Found[DatasetCheck]:
    """Check a dataset of a project, from the headers of its files."""
    since = time.time_ns()
    try:
        with input_errors():
            resolved = resolve_pieces(project, dict(datasets=[name]))
    except Invalid as e:
        problem = Problem(severity='error', path=(), message=str(e))
        return Found(
            DatasetCheck(name=name, problems=(problem,), files=()),
            NO_FILES, is_of_these=False)
    options = resolved.config['datasets'][0]
    named = dict(_named_arrays(options))
    folder = workspace.relative(project.path)
    try:
        problems = dataset_problems(
            workspace, Draft(project=folder, content=options)).problems
    except Invalid:
        # A file is out of the workspace, as its own problem says
        problems = ()
    records = [
        preparation_path(os.path.join(project.path, file))
        for file in named.values()]
    return Found(
        DatasetCheck(
            name=name, problems=problems,
            files=tuple(
                _dataset_file(
                    workspace, os.path.join(folder, file), options, option)
                for option, file in named.items())),
        resolved.files + FileStates.of(records, since),
        is_of_these=True)


def _named_arrays(options: Options) -> Iterator[tuple[OptionPath, str]]:
    """
    Yield the options of a dataset that name an array of a file (as its
    first, or as {file, hdu}), and the files.
    """
    for leaf in config_leaves(options, Dataset):
        option = leaf.path[:-1] if leaf.path[-1] == 'file' else leaf.path
        if leaf.kind == 'file' and option and option[-1] in _ARRAYS:
            yield option, leaf.value


def _dataset_file(
        workspace: Workspace, file: str, options: Options, option: OptionPath
) -> DatasetFile:
    """
    Return what the file of an option of a dataset has (the file in the
    workspace).
    """
    array, problem, is_prepared = None, None, False
    try:
        described = describe_data_file(workspace, DataFileRequest(
            file=file, reading=_reading(options, option),
            stated=_stated(options)))
    except ServiceError as e:
        problem = str(e)
    else:
        hdu = _hdu(_inside(options, option))
        array = next(
            (array for array in described.arrays
             if hdu in (array.index, array.name.upper())), None)
        problem = f"no array {hdu!r} in it" if array is None else None
        is_prepared = described.preparation is not None
    return DatasetFile(
        option=option, array=array, problem=problem, is_prepared=is_prepared)


def _hdu(named: str | Mapping[str, Any]) -> int | str:
    """
    Return the HDU that an option names: that given, a name in capitals
    as FITS writes it, or else the first.
    """
    hdu = named.get('hdu') if isinstance(named, Mapping) else None
    return hdu.upper() if isinstance(hdu, str) else hdu or 0


def _reading(options: Options, option: OptionPath) -> Reading:
    """
    Return how a dataset reads the file of an option. What it gives of
    it that is not valid is left out: it is one of its problems.
    """
    spectral = options.get('spectral')
    try:
        reading = SpectralReading.model_validate({
            name: spectral[name] for name in SpectralReading.model_fields
            if name in spectral} if isinstance(spectral, Mapping) else {})
    except ValidationError:
        reading = SpectralReading()
    # A footprint has no unit
    unit = None if option == ('footprint',) \
        else _inside(options, option[:-1]).get('unit')
    return Reading(
        spectral=reading, unit=unit if isinstance(unit, str) else None,
        plane=0 if _is_of_maps(options) else None)


def _stated(options: Options) -> tuple[str, ...]:
    """
    Return the options of the grid that a dataset states
    (see DataFileRequest).
    """
    spectral = options.get('spectral')
    of_spectral = spectral if isinstance(spectral, Mapping) else {}
    return (
        *(name for name in _GRID if options.get(name) is not None),
        *(f'spectral.{name}' for name in _GRID
          if of_spectral.get(name) is not None))


def _is_of_maps(options: Options) -> bool:
    """Check whether the values of a dataset are on two axes."""
    type_ = dataset_parser.registered_classes().get(str(options.get('type')))
    return type_ is not None and issubclass(type_, Dataset) \
        and type_.ndim == 2


def _inside(options: Options, path: OptionPath) -> Any:
    """Return what the options have at a path of theirs."""
    value: Any = options
    for key in path:
        value = value[key]
    return value
