"""
Helpers of the datasets on grids (see DatasetGrid): the world
coordinates of their files and their grids (and of the spectral axis of
the spectra of regions), their footprints, the checks of their files
from their headers, their dumps, the correlations of their noise, and
their spectra masked whole.
"""

import os
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import astropy.io.fits
import numpy as np

from gbkfit.config import (
    ConfigProblem, DataFile, InputError, error_location, split_data_file,
    user_problems, warn)
from gbkfit.grid import (
    Coords, Grid, SpectralAxis, SpectralCoords, grid_options,
    make_cube_grid, make_grid, per_axis, rest_of_convention)
from gbkfit.instrument import LSF, VelocityChannel
from gbkfit.io import (
    SpectralReading, check_companion, check_footprint, header_shape,
    model_header, model_shape, open_footprint, read_header, write_data)
from .deferred import Deferred
from .data import DataFiles, NoiseCorrelation, dump_data, item_filenames

if TYPE_CHECKING:
    from .base import Dataset, DatasetGrid
    from .data import Data


class FileReferences(NamedTuple):
    """
    The options of the reading of the files of a dataset
    (see file_references): the reference pixels and values given for
    each axis (None where not given, and None if none is), and how the
    spectral axis is read.
    """
    rpix: list[float | None] | None
    rval: list[float | None] | None
    reading: SpectralReading


def grid_coords(
        coords: Coords,
        step: float | Sequence[float] | None,
        rota: float | None
) -> dict[str, Any]:
    """
    Return the world coordinates of the grid of a dataset from those of
    its files, with step and rota, if given, instead (rpix and rval are
    given to the reading of the files).
    """
    return dict(
        step=coords.step if step is None else step,
        rpix=coords.rpix,
        rval=coords.rval,
        rota=coords.rota if rota is None else rota)


def stated_options(
        step: float | Sequence[float] | None,
        rpix: float | Sequence[float] | None,
        rval: float | Sequence[float] | None,
        spectral: SpectralAxis | None = None
) -> frozenset[str]:
    """
    Return the names of the options of the grid of a dataset that it
    states, of the axes on the sky (step, rpix, rval) and of its
    spectral axis ('spectral.step', 'spectral.rpix', 'spectral.rval'):
    the steps and references that the headers of its files need not have
    (see reference_errors).
    """
    spectral = spectral or SpectralAxis()
    sky = dict(step=step, rpix=rpix, rval=rval)
    of_spectral = dict(
        step=spectral.step(), rpix=spectral.rpix(), rval=spectral.rval())
    return frozenset(
        [name for name, value in sky.items() if value is not None]
        + [f'spectral.{name}' for name, value in of_spectral.items()
           if value is not None])


def file_references(
        nspatial: int,
        rpix: float | Sequence[float] | None,
        rval: float | Sequence[float] | None,
        spectral: SpectralAxis | None
) -> FileReferences:
    """
    Return the options of the reading of the files of a dataset of
    nspatial axes on the sky and a spectral axis after them
    (see Data.from_files): the reference pixels and values given, for
    each axis, and how the spectral axis is read (its rest, medium,
    convention, kind and unit as the dataset gives them).

    Raises
    ------
    ValueError
        If the spectral axis has a size: its data give it; or rpix or
        rval has neither one value nor one for each axis on the sky.
    """
    spectral = spectral or SpectralAxis()
    if spectral.size() is not None:
        raise ValueError(
            "the data give the number of channels of their spectral axis; "
            "remove its size")

    def with_spectral(
            option: str,
            spatial: float | Sequence[float] | None,
            value: float | None
    ) -> list[float | None] | None:
        values = (
            [None] * nspatial if spatial is None
            else per_axis(option, spatial, nspatial))
        values = [*values, value]
        return None if all(v is None for v in values) else values
    return FileReferences(
        with_spectral('rpix', rpix, spectral.rpix()),
        with_spectral('rval', rval, spectral.rval()),
        SpectralReading(
            rest=spectral.rest(), convention=spectral.convention(),
            kind=spectral.kind(), unit=spectral.unit(),
            medium=spectral.medium()))


def read_footprint(
        file: DataFile | None,
        data: DataFile,
        spectral: SpectralReading = SpectralReading(),
        spectral_axis: int | None = None
) -> Deferred | None:
    """
    Return the footprint of a dataset on a grid (see DatasetGrid) of its
    file on the pixels of the file of the data of its items, as they are
    read (see open_footprint; spectral: how, see FileReferences),
    opened from the headers and read when first used; or None if it has
    no file.
    """
    if file is None:
        return None
    opened = open_footprint(
        file, data, spectral=spectral, spectral_axis=spectral_axis)
    return Deferred(opened.shape(), opened.read)


def check_axes(shape: tuple[int, ...], ndim: int) -> None:
    """
    Raise InputError, at the option of the data, unless data of a shape
    (in the orientation of the model) have the number of axes of the
    type of their dataset.
    """
    if len(shape) != ndim:
        raise InputError(
            f"data of {len(shape)} {'axis' if len(shape) == 1 else 'axes'} "
            f"· needs {ndim}", ['data'])


def item_file_problems(
        files: DataFiles,
        ndim: int,
        spectral: SpectralReading = SpectralReading(),
        spectral_axis: int | None = None
) -> tuple[list[ConfigProblem], astropy.io.fits.Header | None]:
    """
    Return the problems of the files of a data item, from their headers
    alone (see Dataset.file_problems), at the paths of its options: that
    its data have the axes of the type of its dataset (see check_axes),
    and that its errors and mask are on their pixels
    (see check_companion; spectral: how they are read, see read_arrays);
    and the header of its data in the orientation of the model.

    Data whose file cannot be read, or whose world coordinates are
    invalid, have none, and no header, and a file of errors or of a mask
    that cannot be read has none: those are problems of the files
    themselves (see describe_fits). So is a header of the data that does
    not state what reading them in the orientation of the model needs
    (e.g. the convention of their velocities): it has no header, but the
    shapes, which do not depend on it, are checked.
    """
    data = files.data
    filename = split_data_file(data)[0]
    try:
        header = read_header(data)
        shape = model_shape(
            filename, header, header_shape(header), spectral_axis)
    except (OSError, ValueError):
        return [], None
    try:
        model, _ = model_header(
            filename, header, header_shape(header), spectral, spectral_axis)
    except ValueError:
        model = None
    problems = problems_of(check_axes, shape, ndim)
    for role, name in (('error', 'errors'), ('mask', 'mask')):
        file = getattr(files, role)
        # One error for all the values has no file
        if file is not None and not isinstance(file, (int, float)):
            problems += problems_of(
                check_companion, file, data, name=name, path=[role],
                spectral=spectral, spectral_axis=spectral_axis)
    return problems, model


def footprint_problems(
        footprint: DataFile | None,
        data: DataFile,
        spectral: SpectralReading = SpectralReading(),
        spectral_axis: int | None = None
) -> list[ConfigProblem]:
    """
    Return the problems of the footprint of a dataset on the data of a
    file, from their headers alone (see check_footprint and
    item_file_problems; spectral: how the data are read,
    see read_arrays).
    """
    if footprint is None:
        return []
    return problems_of(
        check_footprint, footprint, data, spectral=spectral,
        spectral_axis=spectral_axis)


def problems_of(
        check: Callable[..., None], *args: Any, **kwargs: Any
) -> list[ConfigProblem]:
    """
    Return the problems of a check of files (see item_file_problems):
    the error it raises, at its path, unless a file cannot be read (of
    the file itself); none if it passes.
    """
    try:
        check(*args, **kwargs)
    except OSError:
        return []
    except ValueError as e:
        # Of a header that is not one of the data, e.g. of other world
        # coordinates, as it is: see describe_fits
        return user_problems(e) or [
            ConfigProblem('error', error_location(e)[0], str(e))]
    return []


def cube_coords(
        coords: Coords,
        step: float | Sequence[float] | None,
        rota: float | None,
        spectral: SpectralAxis | None
) -> dict[str, Any]:
    """
    Return the world coordinates of the grid of a dataset of axes on the
    sky and a spectral axis after them (see cube_grid), from those of
    its files, with the steps, rota, and the convention and the frame of
    its velocities, if given, instead (see file_references for the
    others). A convention or a frame given for files that state another
    (e.g. optical for radio velocities) relabels their velocities,
    without converting them: for a header that states the wrong one; a
    warning says so (see warn), as a convention copied by mistake puts
    the lines off (by 3.4% at 5000 km/s), and a frame the velocities (by
    up to some 30 km/s). The rest of the files is then that of the same
    line for the convention given (see rest_of_convention; e.g. the
    wavelength of a rest frequency).
    """
    spectral = spectral or SpectralAxis()
    known = coords.spectral or SpectralCoords()
    given, stated = spectral.convention(), known.convention
    if given is not None and stated is not None and given != stated:
        warn(
            f"the spectral axis of the data states velocities of the "
            f"convention '{stated}'; they are taken as given, of the "
            f"convention '{given}', without converting them")
    frame = spectral.frame()
    if frame is not None and known.frame is not None \
            and frame != known.frame:
        warn(
            f"the spectral axis of the data states velocities in the frame "
            f"'{known.frame}'; they are taken as given, in the frame "
            f"'{frame}', without converting them")
    rest, medium = known.rest, known.medium
    if given is not None:
        rest, medium = rest_of_convention(rest, medium, given)
    nspatial = len(coords.step) - 1
    return dict(
        step=coords.step[:nspatial] if step is None else step,
        rpix=coords.rpix[:nspatial],
        rval=coords.rval[:nspatial],
        rota=coords.rota if rota is None else rota,
        spectral=SpectralAxis(
            step=spectral.step() or coords.step[nspatial],
            rpix=coords.rpix[nspatial], rval=coords.rval[nspatial],
            convention=given or stated, rest=rest, medium=medium,
            frame=frame or known.frame))


def dataset_grid(
        dataset: Dataset,
        step: float | Sequence[float] | None,
        rpix: float | Sequence[float] | None,
        rval: float | Sequence[float] | None,
        rota: float | None
) -> Grid:
    """
    Return the grid of the items of a dataset, with the given world
    coordinates or their defaults (see make_grid).
    """
    return make_grid(dataset.shape()[::-1], step, rpix, rval, rota)


def cube_grid(
        dataset: Dataset,
        step: float | Sequence[float] | None,
        rpix: float | Sequence[float] | None,
        rval: float | Sequence[float] | None,
        rota: float | None,
        spectral: SpectralAxis | None
) -> Grid:
    """
    Return the grid of the items of a dataset of axes on the sky and a
    spectral axis after them, its last, with the given world coordinates
    or their defaults (see make_cube_grid). The data give the
    number of channels.

    Raises
    ------
    ValueError
        If the spectral axis has another number of channels, or the grid
        is not valid.
    """
    shape = dataset.shape()[::-1]
    spectral = spectral or SpectralAxis()
    if spectral.size() not in (None, shape[-1]):
        raise ValueError(
            f"the data have {shape[-1]} channels; the spectral axis has "
            f"{spectral.size()}")
    return make_cube_grid(
        shape[:-1], step, rpix, rval, rota,
        spectral.replaced(SpectralAxis(size=shape[-1])))


def dump_grid_dataset(
        dataset: DatasetGrid,
        prefix: str = '',
        dump_path: bool = True,
        overwrite: bool = False
) -> dict[str, Any]:
    """
    Return the configuration of a dataset whose data items are on a
    grid: the world coordinates of the grid (and of its spectral axis,
    if any, but its convention, which the headers of the files give),
    the items, written to FITS files named after the prefix and their
    names (with their world coordinates), and its footprint, if any,
    written so too (of the sky of a cube, without its spectral axis).
    """
    grid = dataset.grid()
    info = dict(type=dataset.type(), **grid_options(grid, sizes=False))
    if 'spectral' in info:
        info['spectral'] = {
            key: value for key, value in info['spectral'].dump().items()
            if key != 'convention'}

    def write(filename: str, array: np.ndarray) -> None:
        write_data(
            filename, array, grid.coords, grid.spectral_axis,
            overwrite=overwrite)
    for key, item in dataset.items():
        info[key] = dump_data(
            item, item_filenames(prefix, key), write, dump_path,
            f'{prefix}{key}_', overwrite)
    footprint = dataset.footprint()
    if footprint is not None:
        filename = f'{prefix}footprint.fits'
        write_data(
            filename, footprint, grid.coords,
            grid.spectral_axis if footprint.ndim == dataset.ndim else None,
            overwrite=overwrite)
        info['footprint'] = filename if dump_path \
            else os.path.basename(filename)
    return info


def flatten_single_item(
        info: dict[str, Any], name: str
) -> dict[str, Any]:
    """
    Return the configuration of a dataset of one data item with the
    options of the item beside its own, as it is given.
    """
    info = dict(info)
    return info | info.pop(name)


def grid_noise_correlation(
        dataset: DatasetGrid, key: str
) -> NoiseCorrelation | None:
    """
    Return the correlation of the noise of a data item of a dataset on a
    grid of the sky (see Dataset.noise_correlation): the shapes of its
    correlations on the pixels and the channels of the grid, out to the
    largest separations of the data, divided by their values at their
    centres (the data have a spectral axis if they have a spectral
    correlation, see Dataset). Raise ValueError if a shape is not
    largest at its centre.
    """
    item = dataset[key]
    spatial, spectral = item.spatial_correlation(), item.spectral_correlation()
    if spatial is None and spectral is None:
        return None
    grid = dataset.grid()
    if spatial is not None:
        nx, ny = grid.size[:2]
        spatial = _centred(spatial.asarray(
            grid.coords.step[:2], (2 * nx - 1, 2 * ny - 1),
            rota=grid.coords.rota), key)
    if spectral is not None:
        spectral = _spectral_shape(key, spectral, grid)
    return NoiseCorrelation(spatial, spectral)


def spectra_noise_correlation(
        dataset: Dataset, key: str, grid: Grid
) -> NoiseCorrelation | None:
    """
    Return the correlation of the noise of a data item of spectra at
    positions that are not pixels of the sky (along a slit, or regions;
    see Dataset.noise_correlation), on the channels of the spectral axis
    of a grid: along it alone. Raise ValueError if the item has a
    spatial correlation, which the positions cannot have (a slit has no
    pixels across it, and regions are of any shape), or the shape is not
    largest at its centre.
    """
    item = dataset[key]
    if item.spatial_correlation() is not None:
        raise ValueError(
            f"the noise of {dataset.type()} data can be correlated along "
            f"their spectral axis alone (spectral_correlation), not on the "
            f"sky")
    if (spectral := item.spectral_correlation()) is None:
        return None
    return NoiseCorrelation(None, _spectral_shape(key, spectral, grid))


def _spectral_shape(key: str, spectral: LSF, grid: Grid) -> np.ndarray:
    """
    Return the shape of the spectral correlation of the noise of data
    item key on the channels of the spectral axis of a grid
    (see grid_noise_correlation).
    """
    # Drawn at the middle channel, of the widths of the light there
    channel = VelocityChannel.middle(grid)
    try:
        shape = spectral.asarray(
            channel.width, channel, 2 * grid.size[grid.spectral_axis] - 1)
    except RuntimeError as e:
        raise RuntimeError(
            f"the spectral correlation of the noise of '{key}' is drawn "
            f"on the channels of the data, as they are: {e}") from None
    return _centred(shape, key)


def whole_spectra(item: Data) -> np.ndarray:
    """
    Return the values of a data item of spectra (its channels the first
    axis) with each spectrum masked whole (NaN) where it masks any of
    its channels, but for the channels it masks in every spectrum
    (see Dataset.mask_whole_spectra).
    """
    kept = item.mask() != 0
    channels = np.any(kept.reshape(kept.shape[0], -1), axis=1)
    whole = np.all(kept[channels], axis=0)
    return np.where(whole, item.data(), np.nan)


def _centred(shape: np.ndarray, key: str) -> np.ndarray:
    """
    Return the shape of a correlation of the noise of data item key (of
    odd sizes) divided by its value at its centre, or raise ValueError
    unless that is its largest (the variance of the noise).
    """
    centre = shape[tuple(n // 2 for n in shape.shape)]
    if not centre > 0 or np.any(shape > centre):
        raise ValueError(
            f"the correlation of the noise of '{key}' must be largest at "
            f"its centre (at a separation of 0)")
    return shape / centre
