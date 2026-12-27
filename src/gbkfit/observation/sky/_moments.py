"""
Helpers shared by the observations of moments: what needs their scene,
instrument or model cube (the moments themselves, their names and their
measurement, are those of gbkfit.moments).
"""

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import astropy.units
import numpy as np

from gbkfit.config import warn
from gbkfit.dataset import Dataset
from gbkfit.grid import SpectralAxis, make_cube_grid
from gbkfit.instrument import Instrument
from gbkfit.io import Beam
from gbkfit.moments import (
    DeviceMomentMaps, check_moment_items, check_moment_orders,
    moment_item, moment_unit)
from gbkfit.utils import numutils
from ..plan import ModelData, ModelItem
from . import _model_cube
from ._checks import check_convention
from .base import ObservationSky

if TYPE_CHECKING:
    from ._scene import SeenScenes
    from .base import SkyOptions
    from .pixel_moments import ObservationPixelMoments
    from .region_moments import ObservationRegionMoments


_log = logging.getLogger(__name__)


# The default channel width (km/s) of the spectral axis of the cube that
# moments are computed from, and its default span (km/s)
SPEC_STEP = 1
SPEC_RANGE = 1000

# The titles of the options of the moments that the observations of
# moments share (see Serializable.config_titles)
OPTION_TITLES = dict(
    flux_floor='Flux floor',
    orders='Moment orders',
    method='Measurement method')

# The smallest dispersion (km/s) a spectral axis derived from the data
# leaves room for (see cube_spectral_axis)
_MIN_DISPERSION = 100

# The percentiles of the moments of the data that a spectral axis
# derived from them takes (see cube_spectral_axis): of moment1, the
# values within three dispersions of the range between them; of moment2,
# the upper one
_PERCENTILES = (0.5, 99.5)


class ObservationMoments(ObservationSky):
    """
    The base of the observations of moments (ObservationPixelMoments
    and ObservationRegionMoments, the first base of each): the orders
    of the moments, how they are measured, the flux floor, and the
    spectral axis of the cube they are measured from, with what follows
    from them.
    """

    _orders: tuple[int, ...]
    _spectral: SpectralAxis
    _flux_floor: float
    _method: str

    def _set_moments(
            self,
            spectral: SpectralAxis,
            orders: Sequence[int] | None,
            flux_floor: float,
            method: str
    ) -> None:
        """Check and keep the options of the moments."""
        self._orders = check_moment_orders(orders, method)
        self._spectral = cube_spectral_axis(spectral)
        self._flux_floor = flux_floor
        self._method = method

    def orders(self) -> tuple[int, ...]:
        """Return the orders of the moments, sorted."""
        return self._orders

    def flux_floor(self) -> float:
        """
        Return the fraction of the largest moment 0 of the model that
        the moment 0 of a spectrum must be above to have moments.
        """
        return self._flux_floor

    def method(self) -> str:
        """
        Return how the moments are measured
        (see gbkfit.moments.MOMENT_METHODS).
        """
        return self._method

    def spectral(self) -> SpectralAxis:
        """
        Return the spectral axis of the cube the moments are measured
        from.
        """
        return self._spectral

    def keys(self) -> tuple[str, ...]:
        return tuple(moment_item(i, self._method) for i in self._orders)

    def blurring_parts(self) -> tuple[str, ...]:
        # An LSF, symmetric, changes neither the flux nor the mean
        # velocity of a spectrum
        parts = super().blurring_parts()
        if set(self.keys()) <= {'moment0', 'moment1'}:
            return tuple(part for part in parts if part != 'lsf')
        return parts

    def light_items(self) -> tuple[str, ...]:
        return ('moment0',) if 0 in self._orders else ()

    def model_unit(
            self, key: str
    ) -> tuple[astropy.units.UnitBase | None, Beam | None]:
        """
        Return the unit of the values of a moment of its model, and
        their beam (see ObservationSky.model_unit); without data of a
        unit, that of the models (see gbkfit.moments.moment_unit).
        """
        unit, beam = super().model_unit(key)
        return moment_unit(key) if unit is None else unit, beam

    def model_can_have_missing_values(self) -> bool:
        # Moment 0, the flux, always has a value
        return any(order >= 1 for order in self._orders)

    def _check_options(self, options: SkyOptions) -> None:
        super()._check_options(options)
        warn_unmasked_noise(self._flux_floor, options.instrument)

    def _check_scenes(self, scenes: SeenScenes) -> None:
        check_one_line(scenes)
        super()._check_scenes(scenes)

    def check_dataset(self, dataset: Dataset) -> None:
        check_moment_items(dataset, self._method)
        super().check_dataset(dataset)


def cube_spectral_axis(
        spectral: SpectralAxis,
        dataset: Dataset | None = None
) -> SpectralAxis:
    """
    Return the spectral axis of the cube that moments are measured from:
    the given one, with the defaults of the options not given. A given
    size, rpix or rval is kept.

    - The step is SPEC_STEP.
    - The size and the velocity rval, at the channel rpix (the centre by
      default), cover the velocities of the data, if they have moment 1,
      or else SPEC_RANGE and 0.
    - The velocities of the data are the range of moment1, and three
      times the largest dispersion on each side: that of moment2, but at
      least _MIN_DISPERSION (also without moment2), so that the lines of
      a model with a larger dispersion than the data's are not cut.
    - So that a few bad values (e.g. at noisy edges) do not make the
      axis long, the largest dispersion is the upper percentile of
      _PERCENTILES of moment2, and the range that of the values of
      moment1 within three of it of the range between its percentiles;
      a warning tells how many are not (the velocities of the model
      there are its own, but such data are likely bad: mask them, e.g.
      by the sigma clipping of gbkfit.prep).
    - Without rval, the axis is centred on the range (or on 0), and rval
      is the velocity of its channel rpix: a given rpix only refers to a
      channel of the same axis. With rval, the size covers the range
      around rval, at the centre (or from the first channel,
      rval - rpix step, given rpix).

    Parameters
    ----------
    spectral : SpectralAxis
        The spectral axis, of the options given.
    dataset : Dataset, optional
        The data of the moments, if any.

    Returns
    -------
    SpectralAxis
        The spectral axis, complete.

    Raises
    ------
    ValueError
        If the convention of its velocities is not known
        (see check_convention).
    """
    check_convention(spectral)
    step = spectral.step() or SPEC_STEP
    size, rpix, rval = spectral.size(), spectral.rpix(), spectral.rval()
    centre = 0.0
    if dataset is not None and 'moment1' in dataset:
        velocity = dataset['moment1'].data()
        dispersion = _MIN_DISPERSION
        if 'moment2' in dataset:
            dispersion = max(dispersion, np.nanpercentile(
                dataset['moment2'].data(), _PERCENTILES[1]))
        margin = 3 * dispersion
        low, high = np.nanpercentile(velocity, _PERCENTILES)
        kept = (velocity >= low - margin) & (velocity <= high + margin)
        if beyond := int(np.count_nonzero(np.isfinite(velocity) & ~kept)):
            _log.warning(
                f"{beyond} values of moment1 are beyond {low - margin:.0f} "
                f"to {high + margin:.0f} km/s (its {_PERCENTILES} "
                f"percentiles, and three times the dispersion beyond), "
                f"which the cube of the model covers: they are likely bad; "
                f"mask them (e.g. by sigma clipping, see gbkfit.prep)")
        vmin = np.min(velocity[kept]) - margin
        vmax = np.max(velocity[kept]) + margin
        centre = float((vmin + vmax) / 2)
        if size is None:
            if rval is None:
                size = numutils.ceil_odd((vmax - vmin) / step)
            elif rpix is None:
                half = max(vmax - rval, rval - vmin)
                size = numutils.ceil_odd(2 * half / step)
            else:
                size = int(np.ceil((vmax - rval) / step + rpix)) + 1
    if size is None:
        size = numutils.ceil_odd(SPEC_RANGE / step)
    middle = size / 2 - 0.5
    if rpix is None:
        rpix = middle
    if rval is None:
        rval = centre + (rpix - middle) * step
    return spectral.replaced(SpectralAxis(
        size=size, step=step, rpix=rpix, rval=rval))


def covered(
        spectral: SpectralAxis | None, dataset: Dataset
) -> dict[str, Any]:
    """
    Return the spectral axis of the cube that the moments of an
    observation made for data are measured from, as its option spectral:
    the given one, that covers the velocities of the data unless its
    size and rval are given (see cube_spectral_axis); none if it is not
    given, or they are.
    """
    if spectral is None or (
            spectral.size() is not None and spectral.rval() is not None):
        return {}
    return dict(spectral=cube_spectral_axis(spectral, dataset))


def warn_unmasked_noise(flux_floor: float, instrument: Instrument) -> None:
    """
    Warn if the flux floor of moments is 0 with a PSF or an LSF, whose
    convolution leaves noise in the faint parts of the model.
    """
    if flux_floor == 0 and (
            instrument.psf() is not None or instrument.lsf() is not None):
        warn(
            "flux_floor is 0, but the instrument has a PSF or an LSF: the "
            "FFT-based convolution leaves noise in the faint parts of the "
            "model, whose moments can give artefacts; a flux_floor "
            "greater than 0 is highly recommended")


def spectra_model_cube(
        observation: ObservationPixelMoments | ObservationRegionMoments,
        options: SkyOptions,
        median_size: int | None = None
) -> _model_cube.ModelCube:
    """
    Return the ModelCube of the spectra that the moments of an
    observation are measured from, as it sees them with its options
    (see SkyOptions): on its spatial grid and its spectral axis
    (see cube_spectral_axis), smoothed by the median filter of
    median_size (if given; see ModelCube).
    """
    grid = observation.grid()
    coords = grid.coords
    return _model_cube.ModelCube.from_options(
        make_cube_grid(
            grid.size, coords.step, coords.rpix, coords.rval, coords.rota,
            observation.spectral()),
        options, oversampling=options.oversampling + (1,),
        smooth_weights=False, median_size=median_size)


def check_one_line(scenes: SeenScenes) -> None:
    """
    Raise ValueError if the moments of the spectra of what an
    observation sees would mix several lines: the components whose light
    it sees draw more than one (e.g. Ha and [NII] of one component, or
    of two). Moments cannot tell the lines of a spectrum apart, whatever
    the spectral axis covers, so that an observation of moments names
    the line of its data (in its tracer), whose moments its data are.
    """
    lines = set()
    for _, _, component in scenes.components():
        lines.update(scenes.view().rows(component.light()))
    if len(lines) > 1:
        named = sorted(str(line) for line in lines if line is not None)
        raise ValueError(
            f"the moments of a spectrum mix its lines, and the observation "
            f"sees several: {named}; name the line of its data in its "
            f"tracer (e.g. tracer: {{type: lines, lines: [{named[0]}]}})")


def model_data(maps: DeviceMomentMaps, regions: bool = False) -> ModelData:
    """
    Return the model data of moment maps measured on a driver
    (see MomentsPlan): the model item of each, with the mask and the
    weights that they share. The moments of regions are measured from a
    cube of one row of their spectra (see RegionMomentsPlan): their
    items are the vectors of that row.
    """
    if regions:
        maps = DeviceMomentMaps(
            {key: data[0] for key, data in maps.data.items()},
            maps.mask[0], maps.weights[0])
    return {
        key: ModelItem(data, maps.mask, maps.weights)
        for key, data in maps.data.items()}
