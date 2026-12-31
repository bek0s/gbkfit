"""
The errors of sums of pixels (see errors_of_sums), e.g. of the spectrum
of a region of a cube. The pixels of a radio image that one beam covers
share their noise, so that their sum is less certain than that of as
many independent pixels (see sky_correlation).
"""

import numpy as np
import numpy.typing as npt
import scipy.signal

from gbkfit.grid import Coords
from gbkfit.instrument import PSF, PSFGauss
from gbkfit.io import Beam
from .masks import bounding_box


__all__ = [
    'errors_of_sums',
    'sky_correlation'
]


# About how many pixels are convolved at once: the channels of a cube
# together are faster than one by one, but all need much memory
_PIXELS_AT_ONCE = 2_000_000


def sky_correlation(
        coords: Coords, beam: Beam | None, given: PSF | None = None
) -> np.ndarray | None:
    """
    Return the correlation of the noise of two pixels against their
    separation on the sky: the shape of the correlation given for the
    data (see Data), or else of their beam, over its value at its
    centre. Over many pixels, a beam of n pixels then makes the error of
    a sum sqrt(n) times that of independent pixels, as it does the
    errors of a fit (see Dataset.beam_pixels).

    Parameters
    ----------
    coords : Coords
        The world coordinates of the pixels, those of the sky first.
    beam : Beam or None
        The beam of the data, if any. A channel whose beam has no width
        (e.g. an empty one of CASA) has independent pixels.
    given : PSF, optional
        The correlation given for the data (spatial_correlation).

    Returns
    -------
    np.ndarray or None
        The correlation, of shape (n, ny, nx), of odd ny and nx, with
        the separation of 0 at the centre: n is 1, or the number of
        channels if each has its own beam. None if the noise of the
        pixels is independent.
    """
    if given is not None:
        shapes = [given]
    elif beam is not None:
        shapes = [
            PSFGauss.from_beam(*map(float, axes)) if min(axes[:2]) > 0
            else None
            for axes in zip(*np.atleast_1d(beam.bmaj, beam.bmin, beam.bpa))]
    else:
        return None
    step = coords.step[:2]
    nx, ny = np.max(
        [(1, 1) if psf is None else psf.size(step) for psf in shapes], axis=0)
    correlation = np.zeros((len(shapes), ny, nx))
    correlation[:, ny // 2, nx // 2] = 1
    for i, psf in enumerate(shapes):
        if psf is not None:
            drawn = psf.asarray(step, (nx, ny), rota=coords.rota)
            correlation[i] = drawn / drawn[ny // 2, nx // 2]
    return correlation


def errors_of_sums(
        errors: npt.ArrayLike,
        correlation: np.ndarray | None = None,
        footprint: np.ndarray | None = None
) -> np.ndarray:
    """
    Return the error of the sum of the pixels of each channel of a cube:
    of pixels i and j of errors e and of noise of the correlation C,

        error^2 = sum_ij C_ij e_i e_j

    which is their sum in quadrature if the noise is independent.

    Parameters
    ----------
    errors : array_like
        The errors of the pixels (standard deviations), of shape
        (nchannels, ny, nx). Those that are not finite and positive are
        of pixels left out of the sum.
    correlation : np.ndarray, optional
        The correlation of the noise of the pixels
        (see sky_correlation); by default, it is independent.
    footprint : np.ndarray, optional
        The pixels that are summed (True), of shape (ny, nx); by
        default, all.

    Returns
    -------
    np.ndarray
        The error of the sum of each channel (float64); NaN for a
        channel without pixels.
    """
    errors = np.asarray(errors)
    if footprint is None:
        footprint = np.ones(errors.shape[1:], bool)
    variances = np.zeros(len(errors))
    if footprint.any():
        y, x = bounding_box(footprint)
        errors, footprint = errors[:, y, x], footprint[y, x]
        if correlation is not None:
            correlation = _between(correlation, *footprint.shape)
        step = max(_PIXELS_AT_ONCE // footprint.size, 1)
        for start in range(0, len(errors), step):
            channels = slice(start, start + step)
            some = errors[channels].astype(float)
            some[~(np.isfinite(some) & (some > 0) & footprint)] = 0
            shared = some
            if correlation is not None:
                shared = scipy.signal.fftconvolve(
                    some, correlation if len(correlation) == 1
                    else correlation[channels], mode='same', axes=(1, 2))
            variances[channels] = np.sum(some * shared, axis=(1, 2))
    return np.sqrt(np.where(variances > 0, variances, np.nan))


def _between(correlation: np.ndarray, ny: int, nx: int) -> np.ndarray:
    """
    Return a correlation (see sky_correlation) at the separations of the
    pixels of an image of ny x nx pixels alone.
    """
    y, x = (n // 2 for n in correlation.shape[1:])
    dy, dx = min(y, ny - 1), min(x, nx - 1)
    return correlation[:, y - dy:y + dy + 1, x - dx:x + dx + 1]
