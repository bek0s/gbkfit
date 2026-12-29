"""
The responses of instruments: a PSF drawn on pixels and an LSF on
channels (see gbkfit.instrument), and their widths.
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

# The pixels (channels) across a response drawn at its own scale, and
# the most drawn at a scale given (e.g. that of the data)
_ACROSS = 129
_MOST = 1025

# The most pixels across a PSF drawn at its own scale, of its core and
# as much of its wings as they hold (a view, sent again as its options
# change)
_OWN_MOST = 257

# The fewest pixels across the core of a PSF (its region above half its
# peak) drawn at its own scale; the pixels across the window about its
# centre that finds them, how many times finer a core of one pixel is
# drawn next, and the most tries (see _own_scale)
_CORE = 12
_PROBE = 65
_ZOOM = 16
_TRIES = 30

# How many times finer than its own scale a PSF is drawn to measure its
# widths (see _measured_width)
_FINER = 3


class PSFDrawing(NamedTuple):
    """
    A PSF drawn on pixels.

    Attributes
    ----------
    values : ndarray
        Those of the pixels (ny, nx), which sum to 1.
    pixel_scale : tuple of float
        The size of the pixels (x, y; arcsec).
    """
    values: np.ndarray
    pixel_scale: Point


def draw_psf(psf: PSF, pixel_scale: Point | None = None) -> PSFDrawing:
    """
    Draw a PSF on pixels of a size (x, y; arcsec; e.g. those of data),
    or of its own scale (see _own_scale).

    Raises
    ------
    Invalid
        If it varies along the spectral axis, or needs too many pixels.
    """
    _check_constant(psf, 'PSF')
    # A mistake is e.g. wings far too heavy to draw, of a Moffat of a
    # beta very close to 1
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
    Return the full widths at half maximum of a PSF along its major and
    minor axes: those that it is of, or else as they are measured on its
    pixels. A point has none.

    Raises
    ------
    Invalid
        If it varies along the spectral axis, or cannot be drawn.
    """
    _check_constant(psf, 'PSF')
    try:
        psf.beam_area()
    # A point
    except ValueError:
        return None
    return _given_width(psf) or _measured_width(psf)


def _given_width(psf: PSF) -> PSFWidth | None:
    """
    Return the widths that a PSF is of: those of a Gaussian, or the
    options of another; None if it is given by none (e.g. an image).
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
    Return the widths of a PSF as measured: those of the ellipse of the
    second moments of the region above half its peak, drawn on pixels
    _FINER times finer than those of its own scale (for a filled
    ellipse, the variance along an axis is a quarter of the square of
    its semi-axis). It is round to 1%.
    """
    with input_errors(lambda e: f"cannot draw the PSF: {e}"):
        step = _own_scale(psf) / _FINER
        values = psf.asarray((step, step), _size_at_most(psf, (step, step)))
    y, x = np.mgrid[:values.shape[0], :values.shape[1]]
    half = values >= values.max() / 2
    xs, ys = x[half] * step, y[half] * step
    variances, vectors = np.linalg.eigh(np.cov(np.vstack([xs, ys]), bias=True))
    major, minor = 4 * np.sqrt(np.maximum(variances[::-1], 0))
    # The angle of the major axis on the array, from x, is that of the
    # position angle from north plus 90
    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
    return PSFWidth(
        fwhm_major=float(major), fwhm_minor=float(minor),
        position_angle=None if major - minor < 0.01 * major
        else float((angle - 90) % 180))


@dataclasses.dataclass(frozen=True)
class LSFChannels:
    """
    The channels that an LSF is drawn on: of velocities, which it is
    drawn at 0 of, or of another unit.

    Attributes
    ----------
    width : float or None
        Their width; None for those of its own scale (about _ACROSS
        across it).
    rest : str or None
        The rest of the line that velocities are of (e.g. '6562.8
        Angstrom'), which widths of wavelength or frequency need.
    unit : str
        That of the width: of velocities; or of its widths (e.g.
        'Angstrom'), which draws it as they give it; or 'pix', of
        channels of the data, each of width 1.
    data_width : float or None
        The width of the channels of the data, which its widths in
        pixels and its Hanning smoothing are of; None if it is drawn on
        these.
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
        Those of the channels, which sum to 1.
    channel_width : float
        In the unit of the channels.
    fwhm : float or None
        Its full width at half maximum, in the same unit; None of a
        point, or of one with several peaks (see _fwhm).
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
        If it varies along the spectral axis, or needs too many channels
        or a rest that is not given, or the rest or the unit is not one,
        or they do not go together, or a width is not positive.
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
    # Its widths in km/s of the light span as many km/s at 0 km/s, the
    # velocity of the rest, and those of wavelength or frequency span
    # km/s by the rest; or on an axis of their unit, as much as they are
    data = 1.0 if unit == u.pix else channels.data_width

    def on(width: float) -> ChannelLSF:
        width = width if data is None else data
        return lsf.on(
            VelocityChannel(0.0, width, convention) if unit == _KMS
            else UnitChannel(unit, width))

    def undrawn(error: Exception) -> str:
        return f"cannot draw the LSF: {error}"

    with input_errors(undrawn):
        # Of its own scale, the first width below about 1/_ACROSS of it
        # that it can be drawn on: round, or a whole part of the
        # channels of the data, if given (e.g. a Hanning smoothing, only
        # on channels of which its width is a multiple)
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
    Return the size of the array of a PSF on pixels of a size, cut to
    the most pixels (odd, as its sizes are) along each axis: the heavy
    wings of some (e.g. a Moffat of a small beta) reach far beyond its
    core.
    """
    nx, ny = psf.size(step)
    return min(nx, most), min(ny, most)


def _core(values: np.ndarray) -> int:
    """
    Return the pixels across the core of a PSF drawn (its region above
    half its peak), along x or y, the wider.
    """
    y, x = np.nonzero(values >= values.max() / 2)
    return int(max(np.ptp(x), np.ptp(y))) + 1


def _own_scale(psf: PSF) -> float:
    """
    Return the size of the pixels of a PSF at its own scale (arcsec):
    those of the whole of it (its extent) across _ACROSS pixels, or
    finer, so that its core is at least _CORE pixels across (e.g. a
    Moffat of a small beta, whose wings reach far beyond its core: the
    whole of it on _ACROSS pixels would put its core on one, or on a
    tiny part of one), drawn then out to _OWN_MOST pixels. The core is
    measured on a window about its centre, _ZOOM times finer while it is
    on one pixel.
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
    Return the round numbers (1, 2, 2.5 and 5 times a power of 10) at or
    below a value, from it down, over three powers of 10.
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
    Return the full width at half maximum of an LSF drawn on channels of
    a width (its values; see ChannelLSF.fwhm); none for a point, or if
    it has another peak above half of its own (e.g. the spikes of a
    Hanning smoothing of channels of the data drawn on finer ones).
    """
    high = np.flatnonzero(values >= values.max() / 2)
    if high[-1] - high[0] + 1 != high.size:
        return None
    return lsf.fwhm(step) or None
