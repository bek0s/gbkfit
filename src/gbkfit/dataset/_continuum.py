"""
The check of the spectra of a cube for a continuum, which the models of
spectra do not have (see DatasetPixelSpectra.value_problems).
"""

import warnings

import numpy as np
import scipy.ndimage

from gbkfit.utils.numutils import MAD_TO_STD


# The part of the band that each of its ends is, the signal-to-noise
# ratio of light at an end (of the mean of its channels), the least of
# it over the brightest value of the spectrum, so that the wings of a
# line are not a continuum, and the fewest pixels, side by side, whose
# spectra have it
_END = 0.05
_MIN_SNR = 5.0
_MIN_RATIO = 0.01
_MIN_PIXELS = 5


def has_continuum(cube: np.ndarray) -> bool:
    """
    Check whether spectra of a cube have light at both ends of the
    band, as those of a continuum do (or of lines wider than the band);
    the light of a rotating galaxy is at one end or the other.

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
    if channels.size < 2:
        return False
    count = max(1, round(_END * channels.size))
    ends = cube[channels[:count]], cube[channels[-count:]]
    with warnings.catch_warnings():
        # Pixels without values at an end have a NaN level there
        warnings.simplefilter('ignore', RuntimeWarning)
        levels = [np.nanmean(end, axis=0) for end in ends]
        found = np.logical_and(*(
            level > _MIN_SNR * _error(end, level)
            for end, level in zip(ends, levels)))
        if not found.any():
            return False
        found &= np.minimum(*levels) > _MIN_RATIO * np.nanmax(cube, axis=0)
    regions, _ = scipy.ndimage.label(found, np.ones((3, 3)))
    return bool(np.bincount(regions.ravel())[1:].max(initial=0)
                >= _MIN_PIXELS)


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
