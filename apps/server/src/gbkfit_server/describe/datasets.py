"""
The descriptions of datasets: the arrays in their files, whether the
files fit together, and the problems of their values.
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
from gbkfit_server.workspace.named_pieces import draft_options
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


# The options of a dataset or a data item that name an array in a file
_ARRAYS = 'data', 'mask', 'error', 'footprint'

# The options of a grid that a dataset can give itself. The headers of
# its files may then lack them.
_GRID = 'step', 'rpix', 'rval'


class DatasetFile(Model):
    """An array that a dataset reads from a file."""
    option: OptionPath
    """
    The path of the option that names the file, e.g. ('moment1',
    'mask').
    """
    array: DataArray | None
    """
    The description of the array; null if the array cannot be read.
    """
    problem: str | None
    """Why the array cannot be read; null if it can."""
    is_prepared: bool
    """Whether the file has a record of how it was prepared."""


class DatasetDescription(Problems):
    """
    The arrays and the problems of a dataset, from the headers of its
    files. The problems are about how the files fit together. Each array
    has the problems of its own.
    """
    files: tuple[DatasetFile, ...]
    """The files, in the order of the options."""


def describe_dataset(workspace: Workspace, draft: Draft) -> DatasetDescription:
    """
    Describe a dataset from the headers of its files, without reading
    the arrays (see gbkfit.dataset.check_files).
    """
    project, options = draft_options(workspace, draft, 'datasets')
    with paths_relative_to(project.path):
        problems = gbkfit.dataset.check_files(options)
    return DatasetDescription(
        problems=tuple(map(problem_of, problems)),
        files=tuple(
            _dataset_file(workspace, workspace.relative(file), options, option)
            for option, file in named_arrays(options, project).items()))


def dataset_value_problems(workspace: Workspace, draft: Draft) -> Problems:
    """
    Return the problems in the values of a dataset (see
    gbkfit.dataset.check_values). The files must be readable and fit
    together.
    """
    project, options = draft_options(workspace, draft, 'datasets')
    with paths_relative_to(project.path):
        problems = gbkfit.dataset.check_values(options)
    return Problems(problems=tuple(map(problem_of, problems)))


def named_arrays(
        options: Options, project: gbkfit.project.Project
) -> dict[OptionPath, str]:
    """
    Return the absolute path of the file of each array of a dataset, by
    the path of the option that names the file. An option is the path of
    a file, or has the keys `file` and `hdu`.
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
    Return the description of an array that a dataset reads.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    file : str
        The path of the file in the workspace.
    options : dict
        The options of the dataset.
    option : OptionPath
        The path of the option that names the file.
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
    Return the HDU that an option of a dataset names, by its index or
    its name. A name is in capitals, as in FITS files. The default is
    the first HDU.
    """
    hdu = named.get('hdu') if isinstance(named, Mapping) else None
    return hdu.upper() if isinstance(hdu, str) else hdu or 0


def _plane(named: str | Mapping[str, Any]) -> int:
    """
    Return the index of the image that an option of a dataset names, in
    an array with several images. It is 0 if the option names no image,
    or an index that is not valid.
    """
    plane = named.get('plane') if isinstance(named, Mapping) else None
    return plane if isinstance(plane, int) and plane > 0 else 0


def _reading(options: Options, option: OptionPath) -> Reading:
    """
    Return how a dataset reads the file of an option. Options that are
    not valid are left out: the library reports them as problems of the
    dataset.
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
    Return the options of the grid that a dataset gives itself (see
    DataFileRequest).
    """
    spectral = options.get('spectral')
    of_spectral = spectral if isinstance(spectral, Mapping) else {}
    return (
        *(name for name in _GRID if options.get(name) is not None),
        *(f'spectral.{name}' for name in _GRID
          if of_spectral.get(name) is not None))


def _is_of_maps(options: Options) -> bool:
    """Check whether the arrays of a dataset are maps, with two axes."""
    type_ = dataset_parser.registered_classes().get(str(options.get('type')))
    return type_ is not None and issubclass(type_, Dataset) \
        and type_.ndim == 2


def _inside(options: Options, path: OptionPath) -> Any:
    """Return the value at a path in the options."""
    value: Any = options
    for key in path:
        value = value[key]
    return value
