"""
The resolution of data on the grid of an observation on the sky: the
widths of the PSF and the LSF of its instrument in their pixels and
channels (see Observation.resolution).
"""

from typing import TYPE_CHECKING

from gbkfit.instrument import LSF, PSF, VelocityChannel
from ._checks import channel_velocities

if TYPE_CHECKING:
    from .base import ObservationSky


def grid_resolution(
        observation: ObservationSky, psf: PSF | None, lsf: LSF | None
) -> tuple[float, ...]:
    """
    Return the full widths at half maximum of a PSF and an LSF along
    each axis of the grid of an observation, in its pixels and channels:
    the widest of the channels of those that vary, that of its major
    axis for a PSF that is not round, and 0 without one.
    """
    steps = observation.step()
    if observation.spectral() is None:
        width = _psf_width(observation, psf)
        return tuple(width / abs(step) for step in steps)
    *sky, channel = steps
    width = _psf_width(observation, psf)
    return (
        *(width / abs(step) for step in sky),
        _lsf_width(observation, lsf) / abs(channel))


def _psf_width(observation: ObservationSky, psf: PSF | None) -> float:
    """Return the width of a PSF (arcsec; see grid_resolution)."""
    if psf is None:
        return 0.0
    psfs = (
        psf.at(*channel_velocities(observation)) if psf.varies() else [psf])
    return max(float(each.beam().bmaj) for each in psfs)


def _lsf_width(observation: ObservationSky, lsf: LSF | None) -> float:
    """Return the width of an LSF (km/s; see grid_resolution)."""
    if lsf is None:
        return 0.0
    velocities, convention = channel_velocities(observation)
    if not lsf.varies():
        velocities = velocities[:1]
    step = abs(observation.spectral().step())
    return max(
        each.on(VelocityChannel(float(v.value), step, convention)).fwhm(step)
        for each, v in zip(lsf.at(velocities, convention), velocities))
