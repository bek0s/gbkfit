"""
A setup as one of its observations sees it (see Observed).
"""

import dataclasses
from collections.abc import Mapping
from typing import Any

import numpy as np
from pydantic import BaseModel

from gbkfit.grid import GridData, SpectraData
from gbkfit_server.scene.lines import CubeLine
from gbkfit_server.scene.placement import (
    Placement,
    PlacementInfo,
)
from gbkfit_server.scene.rotation import Rotation, RotationInfo
from gbkfit_server.views.cube import Cube
from gbkfit_server.views.instruments import psf_axes


__all__ = [
    'Merits',
    'MeritsInfo',
    'ObservationMeritsInfo',
    'Observed',
    'ObservedArray',
    'ObservedArrayInfo',
    'ObservedInfo',
    'collect_observed'
]


# The kinds of the arrays of an observation kept (see ObservedArray)
_OBSERVED_KINDS = ('model', 'data', 'error', 'residual', 'wresidual')

class ObservedArrayInfo(BaseModel):
    """
    An array of a galaxy observed: its kind ('model', 'mock', the model
    with the noise of the observation, 'data' or 'error', and of a setup
    'residual' and 'wresidual': the data minus the model, and over the
    noise the fit counts), its item (e.g. 'spectra',
    'brightness', 'moment1'), the path the views of cubes take it at
    (its array 0; a map, a cube of one channel; kept for a while,
    see Views.put; of a model, see /views/fits), its shape in the order
    of the model (nx, ny, nchannels: 1 for a map), the unit of its
    values ('' if unknown), and its pixels on the sky: their size (x, y;
    arcsec) and the pixel (x, y; 0-based) that the model measures
    positions from.
    """
    kind: str
    item: str
    path: str
    shape: list[int]
    unit: str
    step: list[float]
    rpix: list[float]


class ObservationMeritsInfo(BaseModel):
    """
    The merits of an observation of a setup evaluated: its label, and
    the reduced chi-square of its data (null without data).
    """
    label: str
    reduced_chi2: float | None


class MeritsInfo(BaseModel):
    """
    The merits of a setup evaluated (see Merits): the reduced chi-square
    of the data of its observations with data, as a fit counts it (null
    where not defined), and those of each of its observations, in their
    order.
    """
    reduced_chi2: float | None
    observations: list[ObservationMeritsInfo]


class ObservedInfo(BaseModel):
    """
    A galaxy as an observation of its project sees it: the type of the
    observation (e.g. 'pixel_spectra'), its arrays (the model of each
    item, and the data and errors of the data, if it has them), the
    warnings of the library as it set them up, the lines of the galaxy
    in its cube, by name, if they are known, which the moments can be
    about (see /views/moments), the rotation of its pixels on the sky
    (the position angle of their y axis; degrees), the axes of its PSF
    (see PSFViewInfo; null without one), where the galaxy is for it (of
    a setup, its first galaxy the observation sees; null without one),
    and of a setup, the rotation of that galaxy along its major axis
    (null if it has none, or is lensed), its merits (null without data)
    and the names of the parts of its model that can be seen alone (its
    galaxies and their components, if several; see
    SetupObservedRequest); and the velocities of its channels (km/s;
    null without a spectral axis), and the channel in the middle of the
    light of its data (null without a cube of data).
    """
    type: str
    arrays: list[ObservedArrayInfo]
    notes: list[str]
    lines: list[str]
    rota: float
    psf: tuple[float, float, float | None] | None = None
    placement: PlacementInfo | None = None
    rotation: RotationInfo | None = None
    merits: MeritsInfo | None = None
    parts: list[str] = []
    velocities: list[float] | None = None
    middle: int | None = None


@dataclasses.dataclass
class ObservedArray:
    """
    An array of a galaxy observed: its kind ('model', 'mock', the model
    with the noise of the observation drawn, or 'data' and 'error', and
    of a setup 'residual' and 'wresidual': the data minus the model, and
    over the noise the fit counts, see
    gbkfit.setup.evaluation_outputs), its item (e.g. 'spectra',
    'brightness', 'moment1'), the unit of its values ('' if none is
    known), and the cube of them to look at (of a map, of one channel).
    """
    kind: str
    item: str
    unit: str
    cube: Cube


@dataclasses.dataclass
class Merits:
    """
    The merits of a setup evaluated (see SetupObservedRequest): the
    reduced chi-square of the data of its observations with data, as a
    fit of its free parameters counts it (see FitStatistics),
    and of each of its observations, in their order, its label and that
    of its data (see Objective.observation_reduced_chi2; NaN without
    data).
    """
    reduced_chi2: float
    observations: list[tuple[str, float]]


@dataclasses.dataclass
class Observed:
    """
    A setup as an observation sees it: the type of the observation
    (e.g. 'pixel_spectra'), its arrays (the model of
    each item, and the data and errors of the data, if it has them), the
    velocities of its channels (km/s; None without a spectral axis), the
    channel in the middle of the light of its data (see _middle_channel;
    None without a cube of data), the lines of the galaxy in its cube,
    if known (see lines_in_cube), and the warnings of the library as it
    set them up (e.g. a PSF narrower than the pixels), and its pixels on
    the sky: their size (x, y; arcsec) and the pixel (x, y; 0-based)
    that the model measures positions from, and their rotation (degrees;
    see Coords); the axes of its PSF (see psf_axes; None without one);
    and where the galaxy is for it (see Placement; of a setup, its first
    galaxy that the observation sees; None without one), and of a setup,
    the rotation of that galaxy along its major axis (see Rotation; None
    if it has none, or is lensed), its merits (see Merits; None without
    data) and the names of the parts of its model that can be seen alone
    (see parts.parts_of).
    """
    type: str
    arrays: list[ObservedArray]
    velocities: np.ndarray | None
    notes: list[str]
    step: tuple[float, float]
    rpix: tuple[float, float]
    rota: float
    psf: tuple[float, float, float | None] | None
    middle: int | None = None
    lines: tuple[CubeLine, ...] = ()
    placement: Placement | None = None
    rotation: Rotation | None = None
    merits: Merits | None = None
    parts: list[str] = dataclasses.field(default_factory=list)


def _item_unit(item: str, light: Any) -> str:
    """
    Return the unit of an item of an observation, of the unit of its
    light (None: unknown): km/s, of moments 1 and 2, else that (of
    moment maps, that of moment 0).
    """
    if item in ('moment1', 'moment2'):
        return 'km/s'
    unit = getattr(light, 'unit', light)
    return '' if unit is None else str(unit)


def collect_observed(
        observation: Any,
        outputs: Mapping[str, Any],
        label: str | None,
        notes: list[str],
        lines: tuple[CubeLine, ...] = (),
        ndims: tuple[int, ...] = (2, 3)
) -> Observed:
    """
    Return what an observation sees of an evaluation
    (see SetupObservedRequest): the model, data and errors of its items
    among the outputs (of the observation of the label, if given; else
    all of them; of the given numbers of axes: the views of a fit do not
    draw those of one, e.g. a moment of each region), the velocities of
    its channels, the notes, the lines in its cube, its pixels, its
    rotation, and its PSF.
    """
    light = observation.data_unit()
    spectral = observation.spectral()
    velocities = None if spectral is None or spectral.size() is None \
        else spectral.rval() + spectral.step() * (
            np.arange(spectral.size()) - spectral.rpix())
    arrays, cubes = [], {}
    for output in outputs.values():
        if label is not None and output.ids.get('observation') != label:
            continue
        on_axes = isinstance(output.value, (GridData, SpectraData))
        data = output.value.data if on_axes else output.value
        item = output.ids.get('item')
        if output.kind in _OBSERVED_KINDS and item \
                and isinstance(data, np.ndarray) and data.ndim in ndims:
            # The residuals over the noise have no unit; the value
            # given holds the values kept, not a copy of its own
            values = np.asarray(data, dtype=np.float32)
            record = output.value._replace(data=values) if on_axes else None
            arrays.append(ObservedArray(
                output.kind, item,
                '' if output.kind == 'wresidual' else _item_unit(item, light),
                _cube_of(values, velocities, lines, record)))
            if values.ndim == 3:
                cubes[output.kind] = values
    step, rpix = observation.step(), observation.rpix()
    psf = observation.instrument().psf()
    return Observed(
        observation.type(), arrays, velocities, notes,
        (float(step[0]), float(step[1])), (float(rpix[0]), float(rpix[1])),
        float(observation.rota()), None if psf is None else psf_axes(psf),
        _middle_channel(cubes.get('data'), cubes.get('error')), lines)


def _cube_of(
        values: np.ndarray,
        velocities: np.ndarray | None,
        lines: tuple[CubeLine, ...],
        record: Any = None
) -> Cube:
    """
    Return the cube of an array of an observation, to look at it, of the
    velocities of its channels, its lines and the value the observation
    gives of it (see Cube); a map is one of one channel, without
    velocities.
    """
    if values.ndim < 3:
        values, velocities = values[(np.newaxis,) * (3 - values.ndim)], None
    return Cube.of(
        values, velocities, None if velocities is None else 'km/s',
        record=record, lines=lines)


def _middle_channel(
        data: np.ndarray | None, errors: np.ndarray | None = None
) -> int | None:
    """
    Return the channel in the middle of the light of a cube of data:
    that with half of the light in the voxels brighter than 3 times
    their errors, if given, or than 0, on each side; None without a
    cube, or without light.
    """
    if data is None:
        return None
    light = np.sum(
        data, axis=(1, 2), dtype=float,
        where=data > (0 if errors is None else 3 * errors))
    if not light.sum() > 0:
        return None
    return int(np.searchsorted(np.cumsum(light), light.sum() / 2))
