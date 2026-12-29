"""
The coordinates of the pixels and channels of a picture: its spectral
axis, and where its pixels are on the sky.
"""

from typing import Literal

import numpy as np

from gbkfit_server.model import Model, Point


__all__ = [
    'KMS',
    'PSFWidth',
    'SkyFrame',
    'SpectralAxis',
    'velocity_axis'
]


# The unit of velocities
KMS = 'km s-1'


class SpectralAxis(Model):
    """The coordinate of every channel."""
    quantity: Literal['velocity', 'frequency', 'wavelength']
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
