"""
Helpers of the datasets on grids (see DatasetGrid), and of the spectral
axis of the spectra of regions: the reading of their files, with their
world coordinates, and their checks from their headers alone; their
grids, the sizes of windows and blocks along their axes, their
footprints, and their dumps.
"""

import numbers
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import astropy.io.fits
import numpy as np

from gbkfit.config import (
    ConfigError, ConfigProblem, DataFile, InputError, dumped_file,
    error_location, split_data_file, user_problems, warn)
from gbkfit.grid import (
    Coords, Grid, SkyProjection, SpectralAxis, SpectralCoords,
    grid_options, make_cube_grid, per_axis, rest_of_convention)
from gbkfit.io import (
    SpectralReading, check_companion, check_error_unit, check_footprint,
    data_unit, has_wcs, header_shape, model_header, model_shape,
    open_footprint, read_header, write_data)
from .deferred import Deferred
from .data import Data, DataFiles, dump_items

if TYPE_CHECKING:
    from .base import Dataset, DatasetGrid


# How close a step (relative) and a rotation (degrees) given for a
# dataset are to those of its files to be the same: 0.01 of a pixel over
# 1e4 pixels, so that those of a dump are
_SAME_STEP = 1e-6
_SAME_ROTA = 1e-4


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


def grid_projection(
        coords: Coords,
        step: float | Sequence[float] | None,
        rota: float | None
) -> SkyProjection | None:
    """
    Return the projection of the sky on the grid of a dataset, that of
    the world coordinates of its files; none if step or rota are given
    instead of those of the files, and are others.
    """
    same = (
        (step is None or np.allclose(
            step, coords.step[:2], rtol=_SAME_STEP, atol=0))
        and (rota is None or abs(rota - coords.rota) <= _SAME_ROTA))
    return coords.projection if same else None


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
    (see read_arrays).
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
        cls: type[Dataset],
        rpix: float | Sequence[float] | None,
        rval: float | Sequence[float] | None,
        spectral: SpectralAxis | None
) -> FileReferences:
    """
    Return the options of the reading of the files of a dataset of a
    type (see Data.from_files): the reference pixels and values given
    for each axis, those on the sky and then the spectral axis, if it
    has one, and how the spectral axis is read (its rest, medium,
    convention, kind and unit as the dataset gives them).

    Raises
    ------
    ConfigError
        If the spectral axis has a size, which the data give.
    InputError
        If rpix or rval has neither one value nor one for each axis on
        the sky (see per_axis).
    """
    spectral = spectral or SpectralAxis()
    if spectral.size() is not None:
        raise ConfigError(
            "given by the data; remove it", ['spectral', 'size'])
    nsky = cls.ndim - (cls.spectral_axis is not None)

    def given(
            option: str,
            sky: float | Sequence[float] | None,
            value: float | None
    ) -> list[float | None] | None:
        values = (
            [None] * nsky if sky is None
            else list(per_axis(option, sky, nsky)))
        if cls.spectral_axis is not None:
            values.append(value)
        return None if all(v is None for v in values) else values
    return FileReferences(
        given('rpix', rpix, spectral.rpix()),
        given('rval', rval, spectral.rval()),
        SpectralReading(
            rest=spectral.rest(), convention=spectral.convention(),
            kind=spectral.kind(), unit=spectral.unit(),
            medium=spectral.medium()))


def read_item(
        cls: type[Dataset],
        files: DataFiles,
        step: float | Sequence[float] | None = None,
        rpix: float | Sequence[float] | None = None,
        rval: float | Sequence[float] | None = None,
        rota: float | None = None,
        spectral: SpectralAxis | None = None,
        footprint: DataFile | None = None
) -> tuple[Data, dict[str, Any], SkyProjection | None]:
    """
    Read the one data item of a dataset of a type from its files
    (see Data.from_files), and return it with the options of the grid of
    the dataset: the world coordinates of the file of its values, but
    those given (see grid_coords and cube_coords), and the footprint of
    its file, if any (see read_footprint); and with the projection of
    the sky on its pixels, if any (see grid_projection).

    Raises
    ------
    InputError
        If the data do not have the axes of the type (see check_axes).
    """
    references = file_references(cls, rpix, rval, spectral)
    item, coords = Data.from_files(
        files.data, files.mask, files.error, references.rpix,
        references.rval, spectral=references.reading,
        spectral_axis=cls.spectral_axis, unit=files.unit, beam=files.beam,
        spatial_correlation=files.spatial_correlation,
        spectral_correlation=files.spectral_correlation,
        error_kind=files.error_kind, mask_kind=files.mask_kind,
        stated=stated_options(step, rpix, rval, spectral))
    check_axes(item.shape(), cls.ndim)
    if cls.spectral_axis is None:
        options = grid_coords(coords, step, rota)
    else:
        options = cube_coords(coords, step, rota, spectral)
    options['footprint'] = read_footprint(
        footprint, files.data, references.reading, cls.spectral_axis)
    return item, options, grid_projection(coords, step, rota)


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


def axis_sizes(
        size: Sequence[float],
        axes: Sequence[str],
        what: str,
        odd: bool = False
) -> tuple[int, ...]:
    """
    Return a size of the options along the axes of data (FITS order,
    e.g. x, y and the channels), of their windows or blocks (what), in
    numpy order. Raise ValueError unless it is a positive integer for
    each axis, odd if asked (so that a window has a centre).
    """
    size = tuple(size)
    if len(size) != len(axes) or not all(
            isinstance(n, numbers.Integral) and not isinstance(n, bool)
            and n >= 1 and (n % 2 == 1 or not odd) for n in size):
        names = (
            axes[0] if len(axes) == 1
            else f"{', '.join(axes[:-1])} and {axes[-1]}")
        integer = 'an odd positive integer' if odd else 'a positive integer'
        raise ValueError(
            f"the size of the {what} of these data is {integer} for each "
            f"of {names}; it is {list(size)}")
    return size[::-1]


def item_file_problems(
        cls: type[Dataset],
        files: DataFiles,
        stated: Collection[str] = (),
        spectral: SpectralReading = SpectralReading()
) -> tuple[list[ConfigProblem], astropy.io.fits.Header | None]:
    """
    Return the problems of the files of a data item of a dataset of a
    type, from their headers alone (see Dataset.file_problems), at the
    paths of its options: that its data have the axes of the type
    (see check_axes) and world coordinates (see missing_coordinates;
    stated: the options of the grid that the dataset states), that its
    errors and mask are on their pixels
    (see check_companion; spectral: how they are read, see read_arrays),
    and that it has errors (a warning, if not), in the unit of their
    kind (see check_error_unit); and the header of its data in the
    orientation of the model.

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
            filename, header, header_shape(header), cls.spectral_axis)
    except (OSError, ValueError):
        return [], None
    try:
        model, _ = model_header(
            filename, header, header_shape(header), spectral,
            cls.spectral_axis)
    except ValueError:
        model = None
    problems = problems_of(check_axes, shape, cls.ndim)
    problems += missing_coordinates(cls, header, stated)
    for role, name in (('error', 'errors'), ('mask', 'mask')):
        file = getattr(files, role)
        # One error for all the values has no file
        if file is not None and not isinstance(file, (int, float)):
            problems += problems_of(
                check_companion, file, data, name=name, path=[role],
                spectral=spectral, spectral_axis=cls.spectral_axis)
            if role == 'error':
                problems += problems_of(
                    check_error_unit, file, data, files.error_kind,
                    files.unit)
    if files.error is None:
        # Each value counts with an error of 1 in its unit
        problems.append(ConfigProblem(
            'warning', ['error'],
            'none given · without them the chi-square has no scale'))
    return problems, model


def missing_coordinates(
        cls: type[Dataset],
        header: astropy.io.fits.Header,
        stated: Collection[str]
) -> list[ConfigProblem]:
    """
    Return the problem of a header of the data of a dataset of a type
    without world coordinates, at the option of the data: a warning of
    the steps they are read with, but those that the options of the
    dataset state (see stated_options); none if it states them all.
    """
    if has_wcs(header):
        return []
    steps = []
    if cls.sky_pixels and 'step' not in stated:
        steps.append('pixels of 1 arcsec')
    if cls.spectral_axis is not None and 'spectral.step' not in stated:
        steps.append('channels of 1 km/s')
    return [] if not steps else [ConfigProblem(
        'warning', ['data'],
        f"no world coordinates · read as {', '.join(steps)}")]


def missing_unit(files: DataFiles) -> list[ConfigProblem]:
    """
    Return the problem of the unit of the data of an item, a warning, if
    neither their header nor the options of the item (files) give one.
    Data that cannot be read, or whose unit is not one, have none: those
    are problems of the file itself (see describe_fits).
    """
    try:
        unit = data_unit(
            split_data_file(files.data)[0], read_header(files.data),
            files.unit)
    except (OSError, ValueError):
        return []
    return [] if unit is not None else [
        ConfigProblem('warning', ['unit'], 'BUNIT missing')]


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


def item_files(options: Mapping[str, Any]) -> DataFiles:
    """
    Return the files of a dataset of one data item, and their options
    (see DataFiles), among those of the dataset.
    """
    return DataFiles(**{
        name: options[name] for name in DataFiles._fields
        if name in options})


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
    up to some 30 km/s between topocentric and barycentric ones, some
    230 km/s for galactocentric ones). The rest of the files is then
    that of the same line for the convention given
    (see rest_of_convention; e.g. the wavelength of a rest frequency).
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
    if (frame is not None and known.frame is not None
            and frame != known.frame):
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


def cube_grid(
        sky: Sequence[int],
        nchannels: int,
        step: float | Sequence[float] | None,
        rpix: float | Sequence[float] | None,
        rval: float | Sequence[float] | None,
        rota: float | None,
        spectral: SpectralAxis | None
) -> Grid:
    """
    Return the grid of data of a size on the sky (FITS order; none, of
    the spectra of regions) and of a number of channels along a spectral
    axis after them, with the given world coordinates or their defaults
    (see make_cube_grid).

    Raises
    ------
    ValueError
        If the spectral axis has another number of channels, or the grid
        is not valid.
    """
    spectral = spectral or SpectralAxis()
    if spectral.size() not in (None, nchannels):
        raise ValueError(
            f"the data have {nchannels} channels; the spectral axis has "
            f"{spectral.size()}")
    return make_cube_grid(
        sky, step, rpix, rval, rota,
        spectral.replaced(SpectralAxis(size=nchannels)))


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
    written so too (of the sky of a cube, without its spectral axis), as
    bytes of 0 and 1 (FITS has no bool).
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
    info |= dump_items(dataset, write, prefix, dump_path, overwrite)
    footprint = dataset.footprint()
    if footprint is not None:
        filename = f'{prefix}footprint.fits'
        write_data(
            filename, footprint.astype(np.uint8), grid.coords,
            grid.spectral_axis if footprint.ndim == dataset.ndim else None,
            overwrite=overwrite)
        info['footprint'] = dumped_file(filename, dump_path)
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
