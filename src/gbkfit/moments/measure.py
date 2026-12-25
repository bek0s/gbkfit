"""
The measurement of moment maps from the spectra of cubes: on a driver,
at each evaluation of a model (MomentsPlan), and of a cube on the host
(e.g. of data, or of a model evaluated alone; moment_maps).
"""

import dataclasses
import logging
from collections.abc import Sequence
from typing import Annotated, NamedTuple, TypeAlias

import numpy as np
import numpy.typing as npt
from annotated_types import Ge, Lt

from gbkfit.driver import DeviceArray, Driver, DriverHost
from gbkfit.params import ModelEvaluationError
from .names import MOMENT_METHODS, Method, check_moment_orders, moment_item


__all__ = [
    'DeviceMomentMaps',
    'FluxFloor',
    'MomentMaps',
    'MomentsPlan',
    'check_cube',
    'moment_maps'
]


_log = logging.getLogger(__name__)

# A line of a model is cut by an end of its spectral axis if the channel
# there is above this fraction of the mean channel of its spectrum: a
# Gaussian line then loses more than about 0.1% (one narrow for the
# axis) to 1% (one as wide as fits in it) of its light
_MAX_EDGE = 0.2

# The flux floor of the moments: a fraction of the flux of the brightest
# spectrum (see MomentsPlan)
FluxFloor: TypeAlias = Annotated[float, Ge(0), Lt(1)]


class DeviceMomentMaps(NamedTuple):
    """
    The moment maps of the spectra of a cube, measured on a driver
    (see MomentsPlan).

    Attributes
    ----------
    data : dict of str to DeviceArray
        The map (ny, nx) of each order, by the name of its data item
        (see moment_item); NaN where its spectrum is masked.
    mask : DeviceArray
        Where the moments are measured (1) or the spectrum is masked
        (0), shared by the maps.
    weights : DeviceArray
        The weights of the maps (of the weights of the cube, with the
        method moments; 1 otherwise), shared by them.
    """
    data: dict[str, DeviceArray]
    mask: DeviceArray
    weights: DeviceArray


@dataclasses.dataclass(frozen=True)
class MomentMaps:
    """
    The moment maps of a spectral cube (see moment_maps).

    Attributes
    ----------
    data : dict of str to np.ndarray
        The map (ny, nx) of each order, by name (moment0, moment1, ...;
        h3 and h4 of a Gauss-Hermite series, see moment_maps).
    mask : np.ndarray
        Where the moments are measured (ny, nx): False where the
        spectrum is masked, whose moments from order 1 are NaN (moment 0
        keeps its value, but is NaN where the spectrum has no value at
        all, and with the method moments, where a channel has none).
    """
    data: dict[str, np.ndarray]
    mask: np.ndarray

    def skewness(self) -> np.ndarray:
        """
        Return the map of the skewness of the spectra: moment 3 over the
        dispersion (moment 2) cubed; NaN where the dispersion is 0. Of
        maps measured as moments (a Gauss-Hermite series has h3 and h4,
        its own measures of the shape, instead).

        Raises
        ------
        KeyError
            If the maps have no moment 2 or 3.
        """
        return self._standardized(3)

    def kurtosis(self) -> np.ndarray:
        """
        Return the map of the excess kurtosis of the spectra: moment 4
        over the dispersion (moment 2) to the power 4, less 3 (0 for a
        Gaussian); NaN where the dispersion is 0. Of maps measured as
        moments, as skewness.

        Raises
        ------
        KeyError
            If the maps have no moment 2 or 4.
        """
        return self._standardized(4) - 3

    def _standardized(self, order: int) -> np.ndarray:
        """Return a central moment over the dispersion to its order."""
        if f'moment{order}' not in self.data:
            raise KeyError(
                f"the maps have no moment {order} (those of a Gauss-Hermite "
                f"series have h3 and h4, not central moments)")
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = (
                self.data[f'moment{order}'] / self.data['moment2'] ** order)
        return np.where(np.isfinite(ratio), ratio, np.nan)


class MomentsPlan:
    """
    The moments of the given orders of the spectra of cubes (nz, ny, nx)
    on a driver, measured with the given method (see MOMENT_METHODS): a
    map (ny, nx) for each order, one mask shared by them (the spectra
    whose moment 0 is not above flux_floor times the largest of the map,
    in absolute value, and those whose fit fails), and one weight map
    shared by them (with the method moments). evaluate takes models, in
    which a moment 0 that is not a number (NaN) is a model that failed
    there, not one without flux; measure takes data, whose channels can
    have no value. The first model whose lines are cut by the ends of
    the spectral axis has a warning.

    Parameters
    ----------
    driver : Driver
        The driver of the cubes.
    size : Sequence of int
        The size of the maps (nx, ny).
    orders : Sequence of int
        The orders of the moments (see check_moment_orders).
    flux_floor : float
        The share of the largest moment 0 of the map (in absolute value)
        that the moment 0 of a spectrum must be above.
    method : Method
        The method (see MOMENT_METHODS).
    dtype : np.dtype
        The floating type of the cubes.
    """

    def __init__(
            self,
            driver: Driver,
            size: Sequence[int],
            orders: Sequence[int],
            flux_floor: float,
            method: Method,
            dtype: np.dtype
    ):
        shape = tuple(size)[::-1]
        self._orders = orders
        self._flux_floor = flux_floor
        self._method = method
        self._orders_d = driver.mem_alloc_d(len(orders), np.int32)
        self._maps_d = driver.mem_alloc_d((len(orders),) + shape, dtype)
        self._mask_d = driver.mem_alloc_d(shape, dtype)
        self._weights_d = driver.mem_alloc_d(shape, dtype)
        driver.mem_copy_h2d(np.array(orders, dtype=np.int32), self._orders_d)
        driver.mem_fill(self._maps_d, np.nan)
        driver.mem_fill(self._mask_d, 0)
        driver.mem_fill(self._weights_d, 1)
        # The map of moment 0 that gives the floor: its own order, mask
        # and weights
        self._flux_orders_d = driver.mem_alloc_d(1, np.int32)
        self._flux_d = driver.mem_alloc_d((1,) + shape, dtype)
        self._flux_mask_d = driver.mem_alloc_d(shape, dtype)
        self._flux_weights_d = driver.mem_alloc_d(shape, dtype)
        driver.mem_copy_h2d(
            np.zeros(1, dtype=np.int32), self._flux_orders_d)
        self._warned_cut = False
        self._driver = driver
        self._backend = driver.native_class('Moments', dtype)()

    def evaluate(
            self,
            step: Sequence[float],
            zero: Sequence[float],
            cube: DeviceArray,
            wcube: DeviceArray | None
    ) -> DeviceMomentMaps:
        """
        Return the moments of cube (and its weights, wcube, if any), a
        model whose world coordinates are step and zero (see Grid): for
        each order, its map, and the mask and the weights they share.

        Parameters
        ----------
        step, zero : Sequence of float
            The step of each axis of the cube, and the world position of
            its first pixel (see Grid.zero).
        cube : DeviceArray
            The cube (nz, ny, nx).
        wcube : DeviceArray or None
            Its weights, if any.

        Returns
        -------
        DeviceMomentMaps
            The maps.

        Raises
        ------
        ModelEvaluationError
            If the moment 0 of a spectrum of the cube is not a number.
        """
        # A spectrum that crosses the floor is masked at once, so a
        # chi-square of the maps jumps there
        flux = self._flux(step, zero, cube)
        failed = np.count_nonzero(np.isnan(flux))
        if failed:
            raise ModelEvaluationError(
                f"the model has no flux (NaN) in {failed} of its spectra: it "
                f"cannot be evaluated there (e.g. a rotation or a dispersion "
                f"without a solution)")
        cutoff = self._cutoff(flux)
        if not self._warned_cut:
            self._warn_cut(step[2], cube, flux, cutoff)
        return self.measure(step, zero, cube, wcube, cutoff)

    def measure(
            self,
            step: Sequence[float],
            zero: Sequence[float],
            cube: DeviceArray,
            wcube: DeviceArray | None,
            cutoff: float | None = None
    ) -> DeviceMomentMaps:
        """
        Return the moments of cube, as evaluate, but of data: with the
        spectra whose moment 0 is not above cutoff (in absolute value)
        masked, and a spectrum without one (NaN) missing, not a model
        that failed. The fits of the methods gauss_fit and gauss_hermite
        leave the channels without a value (NaN) out; the moments of a
        spectrum with one are not numbers.

        Parameters
        ----------
        step, zero, cube, wcube
            As those of evaluate.
        cutoff : float, optional
            The moment 0 that a spectrum must be above (in absolute
            value): by default, the flux floor times the largest of the
            spectra that have one.

        Returns
        -------
        DeviceMomentMaps
            The maps, as evaluate.
        """
        if cutoff is None:
            cutoff = self._cutoff(self._flux(step, zero, cube))
        if self._method in ('gauss_fit', 'gauss_hermite'):
            self._backend.evaluate_gaussian(
                step[2], zero[2], cube, cutoff, self._orders_d,
                self._maps_d, self._mask_d,
                hermite=self._method == 'gauss_hermite')
        else:
            self._backend.evaluate(
                step[2], zero[2], cube, wcube, cutoff, self._orders_d,
                self._maps_d, self._mask_d, self._weights_d)
        return DeviceMomentMaps(
            {moment_item(order, self._method): self._maps_d[i]
             for i, order in enumerate(self._orders)},
            self._mask_d, self._weights_d)

    def _warn_cut(
            self,
            step: float,
            cube: DeviceArray,
            flux: np.ndarray,
            cutoff: float
    ) -> None:
        """
        Log a warning, once, if the lines of a model are cut by the ends
        of its spectral axis (of the given step): if the first or last
        channel of a spectrum that is not masked (its moment 0, of the
        map flux, is above cutoff) is above _MAX_EDGE of its mean
        channel.
        """
        mem_copy = self._driver.mem_copy_d2h
        edge = np.maximum(mem_copy(cube[0]), mem_copy(cube[-1]))
        mean = flux[0] / (len(cube) * step)
        seen = np.abs(flux[0]) > cutoff
        cut = np.count_nonzero(seen & (edge > _MAX_EDGE * np.abs(mean)))
        if cut:
            self._warned_cut = True
            _log.warning(
                f"the spectral axis cuts the lines of the model in {cut} of "
                f"{np.count_nonzero(seen)} spectra: raise the size of the "
                f"option spectral of the observation ({len(cube)})")

    def _flux(
            self,
            step: Sequence[float],
            zero: Sequence[float],
            cube: DeviceArray
    ) -> np.ndarray:
        """
        Return the map of the moment 0 of the spectra of cube, measured
        with nothing masked (a cutoff below 0), on the host.
        """
        self._backend.evaluate(
            step[2], zero[2], cube, None, -1, self._flux_orders_d,
            self._flux_d, self._flux_mask_d, self._flux_weights_d)
        return self._driver.mem_copy_d2h(self._flux_d)

    def _cutoff(self, flux: np.ndarray) -> float:
        """
        Return the cutoff of the moment 0 of the spectra of a map of it
        (see _flux): the flux floor times the largest (in absolute
        value) of those that are numbers; 0 without any.
        """
        return self._flux_floor * float(np.nanmax(np.abs(flux), initial=0))


def moment_maps(
        cube: npt.ArrayLike,
        velocities: npt.ArrayLike,
        orders: Sequence[int] = (0, 1, 2),
        method: Method = 'moments',
        flux_floor: float = 0.0,
        driver: Driver | None = None
) -> MomentMaps:
    """
    Return the moment maps of a spectral cube, measured as data
    (see MomentsPlan.measure): the moments of each spectrum (its flux,
    mean velocity, dispersion, and central moments above 2), or those of
    a Gaussian or a Gauss-Hermite series fitted to it. A channel without
    a value (NaN) is missing, not one without flux: the fits leave it
    out, and the moments of a spectrum with one are masked (NaN,
    moment 0 too).

    Parameters
    ----------
    cube : array_like
        The cube (channels, ny, nx).
    velocities : array_like
        The velocities of its channels, evenly spaced, in either order.
    orders : Sequence of int, optional
        The orders of the maps.
    method : Method, optional
        How the maps are measured: 'moments'; 'gauss_fit' (the flux,
        centre and dispersion of a Gaussian fitted to each spectrum, for
        the orders 0 to 2); or 'gauss_hermite' (of a Gauss-Hermite
        series, for the orders 0 to 4: its flux, centre, dispersion, h3
        and h4).
    flux_floor : float, optional
        The spectra whose moment 0 is not above this fraction of the
        largest (in absolute value) are masked: from 0 to below 1.
    driver : Driver, optional
        The driver that measures them (a DriverHost by default).

    Returns
    -------
    MomentMaps
        The maps.

    Raises
    ------
    ValueError
        If the cube is not of the velocities, they are not evenly spaced
        (or fewer than two), or the options are not valid.
    """
    cube, velocities = check_cube(cube, velocities)
    steps = np.diff(velocities)
    if len(velocities) < 2 or not np.allclose(
            steps, steps[0], rtol=1e-6, atol=0) or steps[0] == 0:
        raise ValueError(
            "the velocities must be at least two, and evenly spaced")
    if method not in MOMENT_METHODS:
        raise ValueError(
            f"the method must be one of {MOMENT_METHODS}; it is {method!r}")
    if not 0 <= flux_floor < 1:
        raise ValueError(
            f"the flux floor must be from 0 to below 1; it is {flux_floor}")
    orders = check_moment_orders(orders, method)
    # The velocities from the lowest, so that moment 0 is positive
    if steps[0] < 0:
        cube, velocities = cube[::-1], velocities[::-1]
    dtype = np.float32 if cube.dtype == np.float32 else np.float64
    cube = cube.astype(dtype)
    blank = np.isnan(cube).all(axis=0)
    step = (velocities[-1] - velocities[0]) / (len(velocities) - 1)
    flux = np.nansum(cube, axis=0) * step
    cutoff = flux_floor * float(np.max(np.abs(flux), initial=0))
    if driver is None:
        driver = DriverHost()
    _, ny, nx = cube.shape
    plan = MomentsPlan(
        driver, (nx, ny), orders, flux_floor, method, dtype)
    maps = plan.measure(
        (1, 1, step), (0, 0, velocities[0]), driver.mem_copy_h2d(cube),
        None, cutoff)
    data = {key: driver.mem_copy_d2h(value)
            for key, value in maps.data.items()}
    mask = driver.mem_copy_d2h(maps.mask) == 1
    mask &= ~blank
    for value in data.values():
        value[blank] = np.nan
    return MomentMaps(data=data, mask=mask)


def check_cube(
        cube: npt.ArrayLike, velocities: npt.ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return a cube of spectra and their velocities, checked: the cube of
    shape (channels, ny, nx), and one velocity per channel.

    Parameters
    ----------
    cube : array_like
        The cube.
    velocities : array_like
        The velocities of its channels.

    Returns
    -------
    np.ndarray
        The cube.
    np.ndarray
        The velocities, as floats.

    Raises
    ------
    ValueError
        If the cube is not of the velocities.
    """
    cube = np.asarray(cube)
    velocities = np.asarray(velocities, dtype=float)
    if cube.ndim != 3 or velocities.shape != (len(cube),):
        raise ValueError(
            "the cube must be (channels, ny, nx), of one velocity per "
            "channel")
    return cube, velocities
