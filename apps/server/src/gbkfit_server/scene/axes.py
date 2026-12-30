"""
The coordinates of pixels and channels: the spectral axis, the position
of the pixels on the sky, and the beam.
"""

from typing import Literal, cast

import astropy.units as u
import numpy as np

from gbkfit.grid import (
    DopplerConvention,
    Medium,
    RestFrame,
    SpectralCoords,
    VelocityConvention,
)
from gbkfit.units import format_unit
from gbkfit_server.model import Model, Point, Quantity


__all__ = [
    'KMS',
    'Beam',
    'ChannelVelocities',
    'Channels',
    'PSFWidth',
    'SkyFrame',
    'SpectralAxis',
    'SpectralCoordinates',
    'SpectralQuantity',
    'readable_rest',
    'value_in',
    'velocities_of',
    'velocity_axis'
]


# The unit of velocities
KMS = 'km s-1'


type SpectralQuantity = Literal['velocity', 'frequency', 'wavelength']


class SpectralCoordinates(Model):
    """The meaning of the numbers on a spectral axis."""
    quantity: SpectralQuantity
    unit: str
    convention: DopplerConvention | None
    """
    The convention of velocities. null for other quantities, and if the
    convention is not known.
    """
    medium: Medium | None
    """
    The medium of wavelengths, or of the rest wavelength of velocities.
    null if there is no wavelength.
    """
    frame: RestFrame | None
    """null if the frame is not known."""
    rest: Quantity | None
    """
    The rest frequency or wavelength, in a unit that is usual for it.
    null if it is not known.
    """


class Channels(SpectralCoordinates):
    """The coordinates of channels that all have the same width."""
    first: float
    """The coordinate of the first channel."""
    last: float
    """The coordinate of the last channel."""
    width: float
    """
    The step from one channel to the next. Negative if the coordinate
    decreases.
    """
    nchannels: int


class ChannelVelocities(SpectralCoordinates):
    """The velocities of the channels, and their meaning."""
    values: tuple[float, ...]
    """The velocity of each channel."""


class SpectralAxis(Model):
    """The coordinates of the channels of a cube."""
    quantity: SpectralQuantity
    unit: str
    values: tuple[float, ...]
    """The coordinate of each channel."""


class SkyFrame(Model):
    """The relation between pixels and positions on the sky."""
    reference_pixel: Point
    """
    The pixel from which the model measures positions. The first pixel
    is 0.
    """
    pixel_scale: Point
    """The size of the pixels, in arcsec."""
    rotation: float
    """The position angle of the +y axis, in degrees."""


class Beam(Model):
    """The beam of data. The names are those of FITS."""
    bmaj: float
    """The full width at half maximum of the major axis, in arcsec."""
    bmin: float
    """The full width at half maximum of the minor axis, in arcsec."""
    bpa: float
    """The position angle of the major axis, in degrees."""


class PSFWidth(Model):
    """
    The full widths at half maximum of a PSF. They come from the options
    of the PSF or, if the options have no widths, from its pixels.
    """
    fwhm_major: float
    """The width along the major axis, in arcsec."""
    fwhm_minor: float
    """The width along the minor axis, in arcsec."""
    position_angle: float | None
    """
    The position angle of the major axis, in degrees. null if the PSF is
    round.
    """


def velocity_axis(velocities: np.ndarray) -> SpectralAxis:
    """Return the spectral axis of channels with velocities (km/s)."""
    return SpectralAxis(
        quantity='velocity', unit=KMS, values=tuple(velocities.tolist()))


def velocities_of(
        known: SpectralCoords | None, unit: str = KMS
) -> SpectralCoordinates:
    """
    Return the meaning of the velocities on a spectral axis.

    Parameters
    ----------
    known : SpectralCoords or None
        The coordinates of the axis; None if nothing is known.
    unit : str, optional
        The unit of the velocities.
    """
    if known is None:
        return SpectralCoordinates(
            quantity='velocity', unit=unit, convention=None, medium=None,
            frame=None, rest=None)
    return SpectralCoordinates(
        quantity='velocity', unit=unit,
        convention=VelocityConvention.of(known).name()
        or DopplerConvention.RELATIVISTIC,
        medium=known.medium, frame=known.frame,
        rest=None if known.rest is None else readable_rest(known.rest))


def readable_rest(rest: u.Quantity) -> Quantity:
    """
    Return a rest in a unit that is usual for it. A wavelength is in
    Angstrom, or in um from 1 um. A frequency is in GHz, or in MHz below
    1 GHz.
    """
    if u.get_physical_type(rest) == 'length':
        unit = u.Angstrom if value_in(rest, u.um) < 1 else u.um
    else:
        unit = u.GHz if value_in(rest, u.GHz) >= 1 else u.MHz
    return Quantity(value=value_in(rest, unit), unit=format_unit(unit))


def value_in(quantity: u.Quantity, unit: u.UnitBase) -> float:
    """Return the value of a quantity in a unit."""
    return float(cast(float, quantity.to_value(unit)))
