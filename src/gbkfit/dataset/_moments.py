"""
Helpers of the datasets of moments (see DatasetPixelMoments and
DatasetRegionMoments): the options and units of their data items, and
the reading of their files (their names and orders are those of
gbkfit.moments).
"""

from collections.abc import Collection, Mapping, Sequence
from typing import Any

import astropy.units
import numpy as np

import gbkfit.units
from gbkfit.config import (
    ConfigError, ConfigProblem, InputError, config_path, shape_text,
    split_data_file)
from gbkfit.grid import Coords, Grid, make_grid, pixels_on
from gbkfit.io import data_unit, read_header
from gbkfit.moments import HERMITE_ORDERS, MOMENT_ITEMS, MOMENT_ORDERS
from ._grids import check_axes, problems_of
from .data import Data, DataFiles


# How far (in pixels) the world coordinates of the maps of moments may
# put their pixels from those of the first (as those of the errors and
# masks of data, see read_arrays)
_GRID_TOLERANCE = 1e-3

# The titles of the options of the moments (see MOMENT_ITEMS), of the
# datasets of moments (see Serializable.config_titles)
MOMENT_TITLES = {
    f'moment{order}': f'Moment {order}' for order in MOMENT_ORDERS} | {
    f'h{order}': f'Gauss-Hermite h{order}' for order in HERMITE_ORDERS}


def moment_options(values: Mapping[str, Any]) -> dict[str, Any]:
    """
    Return the options of the moments given among the arguments of a
    constructor (see MOMENT_ITEMS; e.g. its locals()), by name. Raise
    ConfigError if none is.
    """
    options = {
        name: values[name] for name in MOMENT_ITEMS
        if values[name] is not None}
    if not options:
        raise ConfigError(
            f"no moments · give at least one of {', '.join(MOMENT_ITEMS)}")
    return options


def moment_items(
        moments: Mapping[int, Data],
        hermite: Mapping[int, Data] | None = None
) -> dict[str, Data]:
    """
    Return the data items of the central moments of the given orders
    (moment0 to moment7) and of the given coefficients of a
    Gauss-Hermite series (h3 and h4; see MOMENT_ITEMS), as the models
    give them, each in its unit (see _in_own_unit). Raise ValueError for
    other orders, and InputError for other units (at the option of the
    unit of the item).
    """
    hermite = hermite or {}
    if invalid := sorted(set(moments) - set(MOMENT_ORDERS), key=str):
        raise ValueError(
            f"the orders of the moments are 0 to 7; they include {invalid}")
    if invalid := sorted(set(hermite) - set(HERMITE_ORDERS), key=str):
        raise ValueError(
            f"the coefficients of a Gauss-Hermite series are h3 and h4; "
            f"they include the orders {invalid}")
    items = {
        f'moment{order}': moments[order] for order in sorted(moments)} | {
        f'h{order}': hermite[order] for order in sorted(hermite)}
    return {name: _in_own_unit(name, data) for name, data in items.items()}


def read_moments(
        files: Mapping[str, DataFiles],
        ndim: int,
        rpix: float | Sequence[float] | None = None,
        rval: float | Sequence[float] | None = None,
        stated: Collection[str] = ()
) -> tuple[dict[str, Data], Coords]:
    """
    Read the moments of the given names from their files, at least one
    (see MOMENT_ITEMS and Data.from_files; stated: the options of the
    grid stated, see stated_options), each of ndim axes, and return them
    with the world coordinates of the file of the first. Maps of moments
    must be on the pixels of the first on the sky, to within
    _GRID_TOLERANCE (e.g. their headers may round the steps differently;
    what else their world coordinates state, e.g. the frame of
    velocities of a moment 1, is not of the grid); moments of regions
    have no pixels on the sky.

    Raises
    ------
    InputError
        If the data of a moment do not have ndim axes (see check_axes),
        or a map is not on the pixels of the first (see check_on_first).
    """
    items, coords = {}, {}
    for name, item in files.items():
        with config_path(name):
            items[name], coords[name] = Data.from_files(
                item.data, item.mask, item.error, rpix, rval,
                unit=item.unit, beam=item.beam,
                spatial_correlation=item.spatial_correlation,
                spectral_correlation=item.spectral_correlation,
                error_kind=item.error_kind, mask_kind=item.mask_kind,
                stated=stated)
            check_axes(items[name].shape(), ndim)
    (first, first_coords), *others = coords.items()
    if ndim == 2:
        for name, value in others:
            check_on_first(
                name, items[name].shape(), value, first,
                items[first].shape(), first_coords)
    return items, first_coords


def check_on_first(
        name: str,
        shape: tuple[int, ...],
        coords: Coords,
        first: str,
        first_shape: tuple[int, ...],
        first_coords: Coords
) -> None:
    """
    Raise InputError, at the option of its data, unless a map of a
    moment of a shape (numpy order) and world coordinates is on the
    pixels of the first map (see read_moments).
    """
    title = MOMENT_TITLES[first].lower()
    if shape != first_shape:
        raise InputError(
            f"map {shape_text(shape)} · must match that of {title}, "
            f"{shape_text(first_shape)}", [name, 'data'])
    if not _on_the_same_pixels(shape, coords, first_coords):
        raise InputError(
            f"map off the pixels of that of {title} (by their world "
            f"coordinates)", [name, 'data'])


def unit_problems(name: str, files: DataFiles) -> list[ConfigProblem]:
    """
    Return the problems of the unit of the files of a moment, from the
    header of its data alone (see item_file_problems and _own_unit): a
    warning, if they have none, of the unit they are then read in (see
    _in_own_unit), but for the coefficients of a Gauss-Hermite series,
    which have none. Data whose unit is not one have none: it is a
    problem of their file (see describe_fits).
    """
    try:
        unit = data_unit(
            split_data_file(files.data)[0], read_header(files.data),
            files.unit)
    except (OSError, ValueError):
        return []
    if unit is not None:
        return problems_of(_own_unit, name, unit)
    if name.startswith('h'):
        return []
    read = '' if name == 'moment0' else (
        f" · read as {gbkfit.units.format_unit(_velocity_unit(name))}")
    return [ConfigProblem('warning', [name, 'unit'], f"BUNIT missing{read}")]


def _in_own_unit(name: str, data: Data) -> Data:
    """
    Return the data of a moment in the unit the models give it in
    (see _own_unit): converted from theirs (e.g. m/s), if they have one,
    or taken to be in it (their file states none, see read_moments).
    """
    unit = data.unit()
    if unit is None:
        return data
    own = _own_unit(name, unit)
    return data if unit.to(own) == 1 else data.to_unit(own)


def _own_unit(
        name: str, unit: gbkfit.units.AnyUnit
) -> gbkfit.units.AnyUnit:
    """
    Return the unit the models give a moment in (see MOMENT_ITEMS): the
    mean velocity (moment 1) and the dispersion (2) in km/s, the central
    moments of an order k above 2 in (km/s)^k, the coefficients of a
    Gauss-Hermite series dimensionless, and moment 0 in that of its
    data. Raise InputError, at the option of its unit, if the unit of
    its data is not one of the same.
    """
    if name == 'moment0':
        return unit
    order = int(name[-1])
    dimensionless = astropy.units.dimensionless_unscaled
    if name.startswith('h'):
        own, wanted = dimensionless, (
            f"h{order} is dimensionless (a central moment is the item "
            f"moment{order})")
    else:
        own = _velocity_unit(name)
        velocity = 'velocity' if order <= 2 else f'velocity^{order}'
        wanted = (
            f"moment {order} is in a unit of {velocity} (e.g. "
            f"'{gbkfit.units.format_unit(own)}')")
        if order in HERMITE_ORDERS and unit.is_equivalent(dimensionless):
            wanted += (
                f" (h{order} of a Gauss-Hermite series is the item "
                f"h{order})")
    if not unit.is_equivalent(own):
        raise InputError(
            f"'{gbkfit.units.format_unit(unit)}' · {wanted}",
            [name, 'unit'])
    return own


def _velocity_unit(name: str) -> gbkfit.units.AnyUnit:
    """
    Return the unit the models give a central moment of the order of 1
    or above in, by its name (see _own_unit).
    """
    order = int(name[-1])
    return (astropy.units.km / astropy.units.s) ** (
        1 if order <= 2 else order)


def _on_the_same_pixels(
        shape: tuple[int, ...], coords: Coords, other_coords: Coords
) -> bool:
    """
    Check whether a map of a shape (numpy order) and world coordinates
    is on the pixels of another of its shape on the sky
    (see _GRID_TOLERANCE).
    """
    def sky_grid(c: Coords) -> Grid:
        return make_grid(shape[::-1], c.step, c.rpix, c.rval, c.rota)
    x, y = pixels_on(sky_grid(coords), sky_grid(other_coords))
    j, i = np.indices(shape)
    return bool(
        np.allclose(x, i, rtol=0, atol=_GRID_TOLERANCE)
        and np.allclose(y, j, rtol=0, atol=_GRID_TOLERANCE))
