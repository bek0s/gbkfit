"""
The coordinates of the pixels and channels of data and pictures: their
spectral axis, where their pixels are on the sky, and their beam.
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
    """What the numbers along a spectral axis mean."""
    quantity: SpectralQuantity
    unit: str
    convention: DopplerConvention | None
    """null: they are not velocities, or it is not known."""
    medium: Medium | None
    """
    Of wavelengths, and of the rest wavelength of velocities; null: of
    neither.
    """
    frame: RestFrame | None
    """null: not known."""
    rest: Quantity | None
    """In the unit that people read it in; null: not known."""


class Channels(SpectralCoordinates):
    """Even channels, by their coordinates."""
    first: float
    last: float
    width: float
    """Negative if the coordinates fall along the channels."""
    nchannels: int


class ChannelVelocities(SpectralCoordinates):
    """The velocity of every channel, and what they are."""
    values: tuple[float, ...]


class SpectralAxis(Model):
    """The coordinate of every channel."""
    quantity: SpectralQuantity
    unit: str
    values: tuple[float, ...]


class SkyFrame(Model):
    """
    Where pixels are on the sky, about the point that a model measures
    positions from.
    """
    reference_pixel: Point
    """The pixel at that point, from 0."""
    pixel_scale: Point
    """The size of the pixels; arcsec."""
    rotation: float
    """The position angle of the +y axis; degrees."""


class Beam(Model):
    """The beam of data, as FITS names it."""
    bmaj: float
    """arcsec"""
    bmin: float
    """arcsec"""
    bpa: float
    """degrees"""


class PSFWidth(Model):
    """
    The full widths at half maximum of a PSF: those that it is given by,
    or else as they are measured on its pixels.
    """
    fwhm_major: float
    """arcsec"""
    fwhm_minor: float
    """arcsec"""
    position_angle: float | None
    """Of the major axis, degrees; null: round."""


def velocity_axis(velocities: np.ndarray) -> SpectralAxis:
    """Return the axis of channels of velocities (km/s)."""
    return SpectralAxis(
        quantity='velocity', unit=KMS, values=tuple(velocities.tolist()))


def velocities_of(
        known: SpectralCoords | None, unit: str = KMS
) -> SpectralCoordinates:
    """
    Return what velocities in a unit are, as far as it is known (None:
    nothing).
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
    Return a rest in the unit that people read it in: a wavelength in
    Angstrom (um from 1 um), a frequency in GHz (MHz below 1 GHz).
    """
    if u.get_physical_type(rest) == 'length':
        unit = u.Angstrom if value_in(rest, u.um) < 1 else u.um
    else:
        unit = u.GHz if value_in(rest, u.GHz) >= 1 else u.MHz
    return Quantity(value=value_in(rest, unit), unit=format_unit(unit))


def value_in(quantity: u.Quantity, unit: u.UnitBase) -> float:
    """Return the number of a quantity in a unit."""
    return float(cast(float, quantity.to_value(unit)))
