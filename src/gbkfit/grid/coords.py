"""
Grids of pixels with world coordinates, and data on them.

The axes of a grid are in FITS order: x, y and, for spectral cubes, the
velocity (see spatial and spectral for each kind of axis).
"""

import numbers
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import astropy.units
import numpy as np

import gbkfit.units
from gbkfit.config import InputError
from .spectral import (
    DopplerConvention, Medium, RestFrame, SpectralAxis, VelocityConvention,
    light_speed_problem, make_convention, make_frame, make_medium, make_rest)

if TYPE_CHECKING:
    from gbkfit.io import Beam


__all__ = [
    'Coords',
    'Grid',
    'GridData',
    'SkyProjection',
    'SpectraData',
    'SpectralCoords',
    'grid_options',
    'make_cube_grid',
    'make_grid',
    'per_axis'
]


class SpectralCoords(NamedTuple):
    """
    What velocities mean: the light at each, and their rest frame.

    The light at each velocity is set by the rest, the medium of its
    wavelengths and the convention (see VelocityConvention). The
    velocities are those of a spectral axis, or the values of data
    without one (e.g. a velocity map).

    Attributes
    ----------
    rest : Quantity or None
        The rest wavelength or frequency that the velocities refer to
        (in m or Hz; see make_rest).
    medium : Medium or None
        The medium of the wavelengths of the velocities and of their
        rest (see make_medium); None without a rest wavelength.
    convention : DopplerConvention or None
        The convention of the velocities (see make_convention); None:
        the default of the rest (optical of a rest wavelength, radio of
        a rest frequency, or relativistic without a rest).
    frame : RestFrame or None
        The rest frame of the velocities, if known.
    """
    rest: astropy.units.Quantity | None = None
    medium: Medium | None = None
    convention: DopplerConvention | None = None
    frame: RestFrame | None = None


class SkyProjection(NamedTuple):
    """
    How the sky is projected on the pixels of data, as the header of
    their file says.

    The model takes the sky as flat around the reference pixel
    (see Coords). The files that it writes have the projection of the
    data, so that their positions on the sky are those of the data, also
    far from the reference pixel.

    Attributes
    ----------
    keywords : tuple
        The keywords of the header that do not depend on the pixels, and
        their values (e.g. CTYPE1, CRVAL1, PV2_1 and RADESYS).
    centre : tuple of float
        The reference point of the header (CRPIX) from the reference
        pixel of the model, along x and y (arcsec).
    matrix : tuple
        The intermediate world coordinates of the header (degrees; a row
        for each) of 1 arcsec along x and y.
    """
    keywords: tuple[tuple[str, str | float], ...]
    centre: tuple[float, float]
    matrix: tuple[tuple[float, float], tuple[float, float]]


class Coords(NamedTuple):
    """
    The world coordinates of the pixels of data, in the units of the
    model, for each axis in FITS order.

    Axes without a known type have the values of their header.

    Attributes
    ----------
    step : tuple of float
        The size of the pixels: arcsec (x and y) and km/s (the
        velocity).
    rpix : tuple of float
        The reference pixel (0-based).
    rval : tuple of float
        The world position at the reference pixel: RA and Dec
        (degrees) and the velocity (km/s). The model measures the x and
        y axes from the reference pixel.
    rota : float
        The rotation of the pixel grid on the sky: the position angle
        (degrees, north through east) of the +y axis.
    spectral : SpectralCoords or None
        What the velocities of the data are: of their spectral axis, or
        of their values without one (e.g. a map of velocities); None if
        nothing is known.
    projection : SkyProjection or None
        How the sky is projected on the pixels, of data on the sky from
        files. None: gnomonic (TAN) around the reference pixel.
    """
    step: tuple[float, ...]
    rpix: tuple[float, ...]
    rval: tuple[float, ...]
    rota: float
    spectral: SpectralCoords | None = None
    projection: SkyProjection | None = None

    def axes(self, *indices: int) -> Coords:
        """
        Return the world coordinates of some of the axes.

        Parameters
        ----------
        *indices : int
            The indices of the axes.

        Returns
        -------
        Coords
            The world coordinates of the axes, with the same rotation
            and spectral coordinates.
        """
        def pick(values: tuple[float, ...]) -> tuple[float, ...]:
            return tuple(values[i] for i in indices)
        return self._replace(
            step=pick(self.step), rpix=pick(self.rpix), rval=pick(self.rval))


class Grid(NamedTuple):
    """
    A grid of pixels with world coordinates.

    Attributes
    ----------
    size : tuple of int
        The number of pixels of each axis, in FITS order.
    coords : Coords
        The world coordinates.
    spectral_axis : int or None
        The index of the spectral axis, if any.
    """
    size: tuple[int, ...]
    coords: Coords
    spectral_axis: int | None

    def zero(self) -> tuple[float, ...]:
        """
        Return the world position of the first pixel of each axis.

        Returns
        -------
        tuple of float
            The positions, in model units: the x and y axes are measured
            from the reference pixel, and the spectral axis from its
            world value there.
        """
        step, rpix, rval = self.coords.step, self.coords.rpix, self.coords.rval
        zero = []
        for axis in range(len(self.size)):
            # The model measures the axes on the sky from the reference
            # pixel, and the spectral axis in world values
            reference = rval[axis] if axis == self.spectral_axis else 0
            zero.append(reference - rpix[axis] * step[axis])
        return tuple(zero)

    def centres(self, axis: int) -> np.ndarray:
        """
        Return the world positions of the centres of the pixels of an
        axis (e.g. the velocities of the channels of a cube).

        Parameters
        ----------
        axis : int
            The axis, in FITS order.

        Returns
        -------
        ndarray
            The positions, in model units (see zero).
        """
        return (self.zero()[axis]
                + self.coords.step[axis] * np.arange(self.size[axis]))

    def edges(self, axis: int) -> np.ndarray:
        """
        Return the world positions of the edges of the pixels of an
        axis, one more than the pixels (see centres).

        Parameters
        ----------
        axis : int
            The axis, in FITS order.

        Returns
        -------
        ndarray
            The positions, in model units (see zero).
        """
        return self.zero()[axis] + self.coords.step[axis] * (
            np.arange(self.size[axis] + 1) - 0.5)

    def spatial(self) -> Grid:
        """
        Return the grid of the axes on the sky: all but the spectral
        axis (e.g. x and y of a cube, or the axis along a slit).

        Returns
        -------
        Grid
            The grid, without a spectral axis or spectral coordinates.
        """
        sky = [
            axis for axis in range(len(self.size))
            if axis != self.spectral_axis]
        return Grid(
            tuple(self.size[axis] for axis in sky),
            self.coords.axes(*sky)._replace(spectral=None), None)

    def projected(self, projection: SkyProjection | None) -> Grid:
        """
        Return the grid with another projection of the sky on its pixels
        (see Coords).

        Parameters
        ----------
        projection : SkyProjection or None
            The projection.

        Returns
        -------
        Grid
            The grid.
        """
        return self._replace(
            coords=self.coords._replace(projection=projection))

    def spectral(self) -> Grid:
        """
        Return the grid of the spectral axis.

        Returns
        -------
        Grid
            The grid of one axis, not rotated.

        Raises
        ------
        ValueError
            If the grid has no spectral axis.
        """
        axis = self.spectral_axis
        if axis is None:
            raise ValueError("the grid has no spectral axis")
        return Grid(
            (self.size[axis],),
            self.coords.axes(axis)._replace(rota=0, projection=None), 0)


class GridData(NamedTuple):
    """
    Data on a grid with world coordinates.

    Attributes
    ----------
    data : ndarray
        The data, in numpy order (the reverse of FITS order).
    coords : Coords
        The world coordinates of its axes, in FITS order.
    spectral_axis : int or None
        The index of its spectral axis (FITS order), if any.
    unit : AnyUnit or None
        The unit of its values, if known.
    beam : Beam or None
        The beam of its values, if known (e.g. of a unit per beam).
    """
    data: np.ndarray
    coords: Coords
    spectral_axis: int | None
    unit: gbkfit.units.AnyUnit | None = None
    beam: Beam | None = None


class SpectraData(NamedTuple):
    """
    Spectra of regions of the sky, with the world coordinates of their
    spectral axis.

    Attributes
    ----------
    data : ndarray
        The spectra, of shape (nchannels, nregions).
    coords : Coords
        The world coordinates of the spectral axis (one axis).
    unit : AnyUnit or None
        The unit of the spectra, if known.
    beam : Beam or None
        The beam of the spectra, if known (e.g. of a unit per beam).
    """
    data: np.ndarray
    coords: Coords
    unit: gbkfit.units.AnyUnit | None = None
    beam: Beam | None = None


def per_axis[T](
        option: str,
        value: T | Sequence[T],
        naxes: int
) -> tuple[T, ...]:
    """
    Return the values of an option of a grid with a value per axis
    (e.g. size, step), given one value for all axes, or one for each.

    Parameters
    ----------
    option : str
        The name of the option, for messages.
    value : T or Sequence of T
        One value, or one for each axis.
    naxes : int
        The number of axes.

    Returns
    -------
    tuple of T
        The value of each axis.

    Raises
    ------
    InputError
        If the option has neither one value nor one for each axis (at
        the option).
    """
    if np.ndim(value) == 0:
        return (value,) * naxes
    if len(value) != naxes:
        raise InputError(
            f"must have one value for all {naxes} axes, or one for each; it "
            f"is {list(value)}", [option])
    return tuple(value)


def make_grid(
        size: Sequence[int],
        step: float | Sequence[float] | None = None,
        rpix: float | Sequence[float] | None = None,
        rval: float | Sequence[float] | None = None,
        rota: float | None = None,
        spectral_axis: int | None = None,
        rest: str | astropy.units.Quantity | None = None,
        medium: str | None = None,
        convention: str | None = None,
        frame: str | None = None
) -> Grid:
    """
    Make a grid.

    Parameters
    ----------
    size : Sequence of int
        The number of pixels of each axis, in FITS order.
    step, rpix, rval : float or Sequence of float, optional
        The world coordinates (see Coords): a value for all axes, or one
        for each (None for the default). By default, a step of 1, the
        reference pixel at the centre and a reference value of 0.
    rota : float, optional
        The rotation of the grid on the sky (see Coords); by default 0.
    spectral_axis : int, optional
        The index of the spectral axis, if any.
    rest : str or Quantity, optional
        The rest of the spectral axis (see make_rest).
    medium : str, optional
        The medium of the wavelengths of a rest wavelength
        (see make_medium).
    convention : str, optional
        The convention of the velocities of the rest
        (see make_convention).
    frame : str, optional
        The rest frame of the velocities (see make_frame).

    Returns
    -------
    Grid
        The grid.

    Raises
    ------
    ValueError
        If the sizes are not positive integers, a step is not positive,
        the spectral axis is not an axis of the grid, a grid without a
        spectral axis has a rest, a medium, a convention or a frame, or
        one of them is not valid.
    InputError
        If the world coordinates have neither one value nor one for
        each axis (at the option).
    """
    ndim = len(size)
    if not all(isinstance(n, numbers.Integral) and not isinstance(n, bool)
               and n > 0 for n in size):
        raise ValueError(
            f"the sizes of a grid must be positive integers; they are "
            f"{tuple(size)}")
    step = tuple(
        1.0 if value is None else value
        for value in per_axis('step', step, ndim))
    # The reference pixel at the centre (0-based)
    rpix = tuple(
        n / 2 - 0.5 if value is None else value
        for n, value in zip(size, per_axis('rpix', rpix, ndim)))
    rval = tuple(
        0.0 if value is None else value
        for value in per_axis('rval', rval, ndim))
    if rota is None:
        rota = 0.0
    if not all(value > 0 for value in step):
        raise ValueError(f"step must be positive; it is {step}")
    if spectral_axis is not None and spectral_axis not in range(ndim):
        raise ValueError(
            f"the grid has {ndim} axes; its spectral axis cannot be "
            f"{spectral_axis}")
    if spectral_axis is None:
        if any(x is not None for x in (rest, medium, convention, frame)):
            raise ValueError(
                "a grid without a spectral axis has no rest, medium, "
                "convention or frame")
        return Grid(tuple(size), Coords(step, rpix, rval, rota), None)
    rest = make_rest(rest)
    spectral = SpectralCoords(
        rest, make_medium(medium, rest), make_convention(convention, rest),
        make_frame(frame))
    return Grid(
        tuple(size), Coords(step, rpix, rval, rota, spectral), spectral_axis)


def make_cube_grid(
        size: Sequence[int],
        step: float | Sequence[float] | None,
        rpix: float | Sequence[float] | None,
        rval: float | Sequence[float] | None,
        rota: float | None,
        spectral: SpectralAxis
) -> Grid:
    """
    Make a grid of axes on the sky (as make_grid) and a spectral axis
    after them: by default, of a step of 1, a reference value of 0 and
    its reference pixel at the centre.

    Parameters
    ----------
    size : Sequence of int
        The number of pixels of each axis on the sky, in FITS order.
    step, rpix, rval : float or Sequence of float or None
        The world coordinates of the axes on the sky (see make_grid).
    rota : float or None
        The rotation of the grid on the sky (see make_grid).
    spectral : SpectralAxis
        The spectral axis, with its number of channels.

    Returns
    -------
    Grid
        The grid.

    Raises
    ------
    ValueError
        If the spectral axis has no size, or the grid is not valid
        (see make_grid).
    InputError
        If the world coordinates on the sky have neither one value nor
        one for each axis (at the option), or the spectral axis has
        velocities that no light has (see light_speed_problem).
    """
    if spectral.size() is None:
        raise ValueError(
            "the spectral axis of a cube grid needs its number of channels")
    nsky = len(size)

    def joined(
            option: str,
            sky: float | Sequence[float] | None,
            value: float | None
    ) -> tuple[float | None, ...]:
        return (*per_axis(option, sky, nsky), value)
    grid = make_grid(
        (*size, spectral.size()),
        joined('step', step, spectral.step()),
        joined('rpix', rpix, spectral.rpix()),
        joined('rval', rval, spectral.rval()),
        rota, nsky, spectral.rest(), spectral.medium(),
        spectral.convention(), spectral.frame())
    first = grid.zero()[nsky]
    last = first + (grid.size[nsky] - 1) * grid.coords.step[nsky]
    problem = light_speed_problem(
        [first, last], VelocityConvention.of(grid.coords.spectral))
    if problem is not None and problem[0] == 'error':
        raise InputError(problem[1], ['spectral', 'rval'])
    return grid


def grid_options(grid: Grid, sizes: bool = True) -> dict[str, Any]:
    """
    Return the options that make a grid: those of make_grid of a grid
    without a spectral axis, or of make_cube_grid of one with a spectral
    axis after its axes on the sky.

    Parameters
    ----------
    grid : Grid
        The grid.
    sizes : bool, optional
        Whether the options have the numbers of pixels of its axes
        (size, and that of the spectral axis): not for data, which give
        them.

    Returns
    -------
    dict
        The options: size (if sizes), step, rpix and rval, each of the
        axes on the sky (before the spectral axis), rota and, of a grid
        with a spectral axis, spectral, its SpectralAxis.
    """
    sky = grid.spatial()
    options = dict(
        size=sky.size, step=sky.coords.step, rpix=sky.coords.rpix,
        rval=sky.coords.rval, rota=sky.coords.rota)
    if not sizes:
        del options['size']
    if grid.spectral_axis is not None:
        spectral = SpectralAxis.of(grid)
        if not sizes:
            spectral = SpectralAxis(**{
                key: value for key, value in spectral.dump().items()
                if key != 'size'})
        options.update(spectral=spectral)
    return options
