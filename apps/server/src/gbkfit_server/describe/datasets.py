"""
What the library says of a dataset: what its files have and how they fit
together, and what is wrong with their values.
"""

from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

import gbkfit.dataset
import gbkfit.project
from gbkfit.config import config_leaves, paths_relative_to
from gbkfit.dataset import Dataset, dataset_parser
from gbkfit_server.errors import ServiceError
from gbkfit_server.model import Model, OptionPath, Options, Problems
from gbkfit_server.workspace.drafts import Draft
from gbkfit_server.workspace.named_files import named_path
from gbkfit_server.workspace.named_pieces import piece_options
from gbkfit_server.workspace.reading import Reading, SpectralReading
from gbkfit_server.workspace.workspace import Workspace

from .data_files import DataArray, DataFileRequest, describe_data_file
from .problems import problem_of


__all__ = [
    'DatasetDescription',
    'DatasetFile',
    'dataset_value_problems',
    'describe_dataset',
    'named_arrays'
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


class DatasetDescription(Problems):
    """
    What the library says of a dataset, from the headers of its files.
    Its problems are those of how the files fit together; those of each
    array are its own.
    """
    files: tuple[DatasetFile, ...]
    """In the order of its options."""


def describe_dataset(workspace: Workspace, draft: Draft) -> DatasetDescription:
    """
    Describe a dataset, from the headers of its files alone (see
    gbkfit.dataset.check_files).
    """
    project = workspace.open_project(draft.project)
    options = piece_options(project, 'datasets', draft.content)
    with paths_relative_to(project.path):
        problems = gbkfit.dataset.check_files(options)
    return DatasetDescription(
        problems=tuple(map(problem_of, problems)),
        files=tuple(
            _dataset_file(workspace, workspace.relative(file), options, option)
            for option, file in named_arrays(options, project).items()))


def dataset_value_problems(workspace: Workspace, draft: Draft) -> Problems:
    """
    Return the problems of the values of a dataset whose files have none
    (see gbkfit.dataset.check_values).
    """
    project = workspace.open_project(draft.project)
    options = piece_options(project, 'datasets', draft.content)
    with paths_relative_to(project.path):
        problems = gbkfit.dataset.check_values(options)
    return Problems(problems=tuple(map(problem_of, problems)))


def named_arrays(
        options: Options, project: gbkfit.project.Project
) -> dict[OptionPath, str]:
    """
    Return the files (absolute) of the arrays of a dataset of a project,
    by the options that name them: a file (its first array), or
    {file, hdu}.
    """
    named = {}
    for leaf in config_leaves(options, Dataset):
        option = leaf.path[:-1] if leaf.path[-1] == 'file' else leaf.path
        if leaf.kind == 'file' and option and option[-1] in _ARRAYS:
            named[option] = named_path(leaf.value, project.path)
    return named


def _dataset_file(
        workspace: Workspace, file: str, options: Options, option: OptionPath
) -> DatasetFile:
    """
    Return what the file of an option of a dataset has (the file as
    clients call it).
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


def _plane(named: str | Mapping[str, Any]) -> int:
    """
    Return the image that an option names, of an array of several: the
    first, if it names none, or none that there can be.
    """
    plane = named.get('plane') if isinstance(named, Mapping) else None
    return plane if isinstance(plane, int) and plane > 0 else 0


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
        plane=_plane(_inside(options, option)) if _is_of_maps(options)
        else None)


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
