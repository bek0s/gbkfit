"""
The drawings of the responses of an instrument (see gbkfit.instrument):
a PSF on pixels, and an LSF on channels. The widths of the responses are
found here too.
"""

import dataclasses
import math
from typing import NamedTuple, cast

import astropy.units as u
import numpy as np

import gbkfit.units
from gbkfit.grid.spectral import VelocityConvention, make_rest
from gbkfit.instrument.lsfs import (
    LSF,
    ChannelLSF,
    UnitChannel,
    VelocityChannel,
)
from gbkfit.instrument.psfs import PSF, PSFGGauss, PSFMoffat
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.model import Point

from .axes import KMS, PSFWidth


__all__ = [
    'LSFChannels',
    'LSFDrawing',
    'PSFDrawing',
    'draw_lsf',
    'draw_psf',
    'psf_width'
]


# The unit of an axis of velocities
_KMS = u.km / u.s

# About how many pixels or channels a response is drawn on if no size of
# the pixels is given, and the most if a size is given
_ACROSS = 129
_MOST = 1025

# The most pixels along each side of a PSF if no size of the pixels is
# given. Wider wings are cut off. The number is small, because the
# drawing is sent again each time an option changes.
_OWN_MOST = 257

# For _own_scale. _CORE is the fewest pixels across the core of a PSF,
# which is the region above half of its peak. The core is measured on a
# window of _PROBE pixels. If the core is only one pixel, the pixels
# become _ZOOM times smaller, at most _TRIES times.
_CORE = 12
_PROBE = 65
_ZOOM = 16
_TRIES = 30

# How many times finer the pixels are when the widths of a PSF are
# measured (see _measured_width)
_FINER = 3


class PSFDrawing(NamedTuple):
    """
    A PSF drawn on pixels.

    Attributes
    ----------
    values : ndarray
        The values of the pixels (ny, nx). Their sum is 1.
    pixel_scale : tuple of float
        The size of the pixels (x, y), in arcsec.
    """
    values: np.ndarray
    pixel_scale: Point


def draw_psf(psf: PSF, pixel_scale: Point | None = None) -> PSFDrawing:
    """
    Draw a PSF on pixels.

    Parameters
    ----------
    psf : PSF
        The PSF.
    pixel_scale : tuple of float, optional
        The size of the pixels (x, y), in arcsec, e.g. that of data. The
        default is a size that suits the PSF (see _own_scale).

    Raises
    ------
    Invalid
        If the PSF varies along the spectral axis, or needs too many
        pixels.
    """
    _check_constant(psf, 'PSF')
    # Drawing can fail, e.g. because the wings of a Moffat with a beta
    # very close to 1 are far too wide
    with input_errors(lambda e: f"cannot draw the PSF: {e}"):
        if pixel_scale is None:
            own = _own_scale(psf)
            pixel_scale = (own, own)
            size = _size_at_most(psf, pixel_scale, _OWN_MOST)
        else:
            if min(pixel_scale) <= 0:
                raise Invalid(
                    f"the size of the pixels must be positive: "
                    f"{pixel_scale}")
            size = psf.size(pixel_scale)
            if max(size) > _MOST:
                raise Invalid(
                    f"the PSF needs {size[0]} x {size[1]} pixels of "
                    f"{pixel_scale[0]:g} x {pixel_scale[1]:g} arcsec; at "
                    f"most {_MOST}")
        return PSFDrawing(
            np.asarray(psf.asarray(pixel_scale, size)), pixel_scale)


def psf_width(psf: PSF) -> PSFWidth | None:
    """
    Return the full widths at half maximum of a PSF. They come from the
    options of the PSF if possible, and are measured on its pixels
    otherwise. Return None if the PSF is a point.

    Raises
    ------
    Invalid
        If the PSF varies along the spectral axis, or cannot be drawn.
    """
    _check_constant(psf, 'PSF')
    try:
        psf.beam_area()
    # The PSF is a point
    except ValueError:
        return None
    return _given_width(psf) or _measured_width(psf)


def _given_width(psf: PSF) -> PSFWidth | None:
    """
    Return the widths of a PSF from its options. Return None if the PSF
    has no options for its widths, e.g. because it is an image.
    """
    if (beam := psf.exact_beam()) is not None:
        major, minor = float(beam.bmaj), float(beam.bmin)
        angle = float(beam.bpa)
    elif isinstance(psf, (PSFGGauss, PSFMoffat)) \
            and 'fwhm' in (options := psf.dump()):
        major, minor = options['fwhm'], options['fwhm'] * options['ratio']
        angle = options['posa']
    else:
        return None
    return PSFWidth(
        fwhm_major=major, fwhm_minor=minor,
        position_angle=None if minor == major else angle % 180)


def _measured_width(psf: PSF) -> PSFWidth:
    """
    Measure the widths of a PSF on its pixels.

    The widths are those of an ellipse that has the same second moments
    as the region above half of the peak. In a filled ellipse, the
    variance along an axis is a quarter of the square of the semi-axis.
    A PSF counts as round if its widths differ by less than 1%.
    """
    with input_errors(lambda e: f"cannot draw the PSF: {e}"):
        step = _own_scale(psf) / _FINER
        values = psf.asarray((step, step), _size_at_most(psf, (step, step)))
    y, x = np.mgrid[:values.shape[0], :values.shape[1]]
    half = values >= values.max() / 2
    xs, ys = x[half] * step, y[half] * step
    variances, vectors = np.linalg.eigh(np.cov(np.vstack([xs, ys]), bias=True))
    major, minor = 4 * np.sqrt(np.maximum(variances[::-1], 0))
    # On the array, the angle of the major axis is measured from x. This
    # is the position angle plus 90 degrees.
    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
    return PSFWidth(
        fwhm_major=float(major), fwhm_minor=float(minor),
        position_angle=None if major - minor < 0.01 * major
        else float((angle - 90) % 180))


@dataclasses.dataclass(frozen=True)
class LSFChannels:
    """
    The channels that an LSF is drawn on.

    Attributes
    ----------
    width : float or None
        The width of the channels. None for a width that suits the LSF,
        with about _ACROSS channels across it.
    rest : str or None
        The rest of the line, e.g. '6562.8 Angstrom'. It is needed if
        the channels are velocities and the LSF has its width in
        wavelength or frequency.
    unit : str
        The unit of the channels. It can be a velocity. The LSF is then
        drawn at a velocity of 0. It can be the unit of the widths of
        the LSF, e.g. 'Angstrom'. It can also be 'pix'. The channels are
        then those of the data, and have a width of 1.
    data_width : float or None
        The width of the channels of the data. It is needed if the LSF
        has widths in pixels or a Hanning smoothing. None if the
        channels of the drawing are those of the data.
    """
    width: float | None = None
    rest: str | None = None
    unit: str = KMS
    data_width: float | None = None


class LSFDrawing(NamedTuple):
    """
    An LSF drawn on channels.

    Attributes
    ----------
    values : ndarray
        The values of the channels. Their sum is 1.
    channel_width : float
        The width of the channels, in their unit.
    fwhm : float or None
        The full width at half maximum, in the same unit. None if the
        LSF is a point, or has several peaks (see _fwhm).
    """
    values: np.ndarray
    channel_width: float
    fwhm: float | None


def draw_lsf(lsf: LSF, channels: LSFChannels) -> LSFDrawing:
    """
    Draw an LSF on channels.

    Raises
    ------
    Invalid
        If the LSF varies along the spectral axis, or needs too many
        channels, or needs a rest that is not given. Also if the
        channels are not valid.
    """
    _check_constant(lsf, 'LSF')
    for width in (channels.width, channels.data_width):
        if width is not None and width <= 0:
            raise Invalid(
                f"the width of the channels must be positive: {width}")
    with input_errors(str):
        unit = cast(u.UnitBase, gbkfit.units.parse_unit(channels.unit))
        convention = VelocityConvention(make_rest(channels.rest))
    if unit != _KMS and channels.rest is not None:
        raise Invalid(
            f"a rest is of an axis of velocities, not of '{channels.unit}'")
    if unit == u.pix and channels.data_width is not None:
        raise Invalid("the channels of an axis of pixels are of width 1")
    # The velocity 0 is that of the rest. There, a width in km/s of the
    # light is as many km/s on the axis. A width in wavelength or
    # frequency is converted with the rest. On an axis with the unit of
    # the widths, nothing has to be converted.
    data = 1.0 if unit == u.pix else channels.data_width

    def on(width: float) -> ChannelLSF:
        width = width if data is None else data
        return lsf.on(
            VelocityChannel(0.0, width, convention) if unit == _KMS
            else UnitChannel(unit, width))

    def undrawn(error: Exception) -> str:
        return f"cannot draw the LSF: {error}"

    with input_errors(undrawn):
        # The widths to try, in their order. If no width is given, they
        # start at about 1/_ACROSS of the LSF. They are round numbers,
        # or the width of the channels of the data divided by a whole
        # number, because a Hanning smoothing can be drawn only on such
        # channels.
        if channels.width is not None:
            widths = [channels.width]
        elif channels.data_width is not None:
            parts = math.ceil(
                channels.data_width / (on(1.0).size(1.0) / _ACROSS))
            widths = [
                channels.data_width / k for k in range(parts, parts + 4)]
        else:
            widths = _round_below(on(1.0).size(1.0) / _ACROSS)
    for i, width in enumerate(widths):
        try:
            size = on(width).size(width)
            if size > _MOST:
                name = 'km/s' if unit == _KMS else channels.unit
                raise Invalid(
                    f"the LSF needs {size} channels of {width:g} {name}; "
                    f"at most {_MOST}")
            values = np.asarray(
                on(width).asarray(width, size), dtype=np.float32)
        except RuntimeError as e:
            if i == len(widths) - 1:
                raise Invalid(undrawn(e)) from e
            continue
        return LSFDrawing(values, width, _fwhm(on(width), values, width))
    raise AssertionError("unreachable: there is a width")


def _check_constant(response: PSF | LSF, what: str) -> None:
    """Raise Invalid if a response varies along the spectral axis."""
    if response.varies():
        raise Invalid(
            f"the {what} varies along the spectral axis: such a one cannot "
            f"be drawn")


def _size_at_most(
        psf: PSF, step: tuple[float, float], most: int = _MOST
) -> tuple[int, int]:
    """
    Return the size of the array of a PSF, in pixels, with a limit along
    each axis. The limit is needed for a PSF with wide wings, e.g. a
    Moffat with a small beta.

    Parameters
    ----------
    psf : PSF
        The PSF.
    step : tuple of float
        The size of the pixels (x, y), in arcsec.
    most : int, optional
        The limit. It must be odd, because the array has a pixel at its
        centre.
    """
    nx, ny = psf.size(step)
    return min(nx, most), min(ny, most)


def _core(values: np.ndarray) -> int:
    """
    Return the number of pixels across the core of a PSF, which is the
    region above half of its peak. It is the larger of the numbers along
    x and along y.
    """
    y, x = np.nonzero(values >= values.max() / 2)
    return int(max(np.ptp(x), np.ptp(y))) + 1


def _own_scale(psf: PSF) -> float:
    """
    Return a size of the pixels that suits a PSF (arcsec).

    The whole PSF is on _ACROSS pixels if its core then has at least
    _CORE pixels. Otherwise the pixels are smaller. This is so for a PSF
    with wide wings, e.g. a Moffat with a small beta. Its core would be
    on one pixel if the whole PSF were on _ACROSS pixels.
    """
    step = max(psf.size((1.0, 1.0))) / _ACROSS
    for _ in range(_TRIES):
        core = _core(psf.asarray((step, step), (_PROBE, _PROBE)))
        if core >= _CORE:
            break
        step *= 1 / _ZOOM if core == 1 else core / _CORE
    return step


def _round_below(value: float) -> list[float]:
    """
    Return the round numbers that are not above a value, from the
    largest down, over three powers of 10. A round number is 1, 2, 2.5
    or 5 times a power of 10.
    """
    power = 10.0 ** np.floor(np.log10(value))
    rounds = [
        m * power * 10.0 ** k for k in (0, -1, -2, -3)
        for m in (5, 2.5, 2, 1)]
    return [float(f'{r:.6g}') for r in rounds if r <= value]


def _fwhm(
        lsf: ChannelLSF, values: np.ndarray, step: float
) -> float | None:
    """
    Return the full width at half maximum of an LSF (see
    ChannelLSF.fwhm).

    Return None if the LSF is a point, or if it has another peak above
    half of the highest one. A Hanning smoothing has such peaks if it is
    drawn on finer channels than those of the data.

    Parameters
    ----------
    lsf : ChannelLSF
        The LSF.
    values : ndarray
        The values of the channels.
    step : float
        The width of the channels.
    """
    high = np.flatnonzero(values >= values.max() / 2)
    if high[-1] - high[0] + 1 != high.size:
        return None
    return lsf.fwhm(step) or None
