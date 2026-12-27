"""
The check of the spectra of a cube for a continuum, which the models of
spectra do not have (see DatasetPixelSpectra.value_problems).
"""

import warnings

import numpy as np
import scipy.ndimage

from gbkfit.utils.numutils import MAD_TO_STD


# The parts the band is cut in, of which the first and the last are its
# ends; the signal-to-noise ratio of light in the band, and at each end;
# the least of the light through the band over the brightest value of
# its spectrum, so that the wings of a line are not a continuum; the
# least of the light at the ends over it, as a continuum goes on to
# them; and the fewest pixels, side by side, whose spectra have it
_PARTS = 20
_MIN_SNR = 5.0
_MIN_RATIO = 0.01
_MIN_FLATNESS = 0.1
_MIN_PIXELS = 5

# The error of the median of values of Gaussian noise over that of their
# mean
_MEDIAN_ERROR = np.sqrt(np.pi / 2)


def has_continuum(cube: np.ndarray) -> bool:
    """
    Check whether spectra of a cube have the light of a continuum: light
    through the band (in most of its parts, which a line is not in) that
    goes on to both of its ends. The light at the ends is that of all
    the pixels side by side that have light through the band, so that a
    continuum too faint to be seen at the ends of a spectrum alone is
    found; the light of a rotating galaxy is at one end or the other of
    each spectrum.

    Parameters
    ----------
    cube : np.ndarray
        The cube, of shape (nz, ny, nx); its NaN values do not count.

    Returns
    -------
    bool
        Whether they have.
    """
    channels = np.flatnonzero(np.isfinite(cube).any(axis=(1, 2)))
    if channels.size < 3:
        return False
    parts = np.array_split(channels, min(_PARTS, channels.size))
    with warnings.catch_warnings():
        # Pixels without values in a part of the band have a NaN level
        warnings.simplefilter('ignore', RuntimeWarning)
        levels = np.stack([np.nanmean(cube[part], axis=0) for part in parts])
        through = np.nanmedian(levels[1:-1], axis=0)
        error = _MEDIAN_ERROR * _error(levels[1:-1], through)
        ends = levels[[0, -1]]
        found = (
            (through > _MIN_SNR * error)
            & (through > _MIN_RATIO * np.fmax.reduce(cube, axis=0))
            & np.isfinite(ends).all(axis=0))
        errors = np.stack([
            _error(cube[part], level)
            for part, level in zip((parts[0], parts[-1]), ends)])
    regions, count = scipy.ndimage.label(found, np.ones((3, 3)))
    return any(
        _reaches_ends(through[region], ends[:, region], errors[:, region])
        for region in (regions == i + 1 for i in range(count)))


def _reaches_ends(
        through: np.ndarray, ends: np.ndarray, errors: np.ndarray
) -> bool:
    """
    Check whether the light through the band of some pixels goes on to
    both of its ends: that of all of them is seen at each end, and in
    most of them it is not far below that through the band.
    """
    if through.size < _MIN_PIXELS:
        return False
    is_seen = (
        ends.sum(axis=1) > _MIN_SNR * np.sqrt((errors ** 2).sum(axis=1)))
    flatness = np.median(ends.min(axis=0) / through)
    return bool(is_seen.all() and flatness > _MIN_FLATNESS)


def _error(channels: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """
    Return the error of the mean of some channels of each spectrum: the
    larger of that of the scatter of each channel about the next, and of
    that of the negative means over the sky (see prep.noise_errors),
    which has the noise that the channels share.
    """
    error = np.zeros(mean.shape)
    if len(channels) > 1:
        scatter = MAD_TO_STD * np.nanmedian(
            np.abs(np.diff(channels, axis=0)), axis=0) / np.sqrt(2)
        error = scatter / np.sqrt(np.isfinite(channels).sum(axis=0))
    negative = mean[mean < 0]
    if negative.size < _MIN_PIXELS:
        return error
    return np.fmax(error, MAD_TO_STD * np.median(-negative))
