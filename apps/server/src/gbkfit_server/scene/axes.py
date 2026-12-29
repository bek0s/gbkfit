"""
The coordinates of the pixels and channels of data and pictures: their
spectral axis, where their pixels are on the sky, and their beam.
"""

from typing import Literal

import numpy as np

from gbkfit.grid import DopplerConvention, Medium, RestFrame
from gbkfit_server.model import Model, Point, Quantity


__all__ = [
    'KMS',
    'Beam',
    'Channels',
    'PSFWidth',
    'SkyFrame',
    'SpectralAxis',
    'SpectralCoordinates',
    'SpectralQuantity',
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
    """The full widths at half maximum of a PSF."""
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
