"""
Tests for the noise, the masks and the continuum of prepared data
(gbkfit.tasks.prep).
"""

import astropy.io.fits as fits
import numpy as np
import pytest

import gbkfit.prep
from gbkfit.config import ConfigError
from gbkfit.prep import noise_errors
from gbkfit.tasks import prep
from support.prep import UNCHANGED_SPECTRA, prep_pixel_spectra, write_cube


def test_the_noise_of_a_cube_is_that_of_its_negative_values():
    # A blob of 1 on noise of 0.01 to 0.1 from channel to channel: the
    # error of each channel is its noise (the faint wings of the blob,
    # which sigma clipping keeps, raised the dispersion of all the
    # values by up to 17% on smaller channels), to its scatter (1.5%
    # here)
    rng = np.random.default_rng(1)
    z, y, x = np.indices((6, 100, 100))
    sigma = np.linspace(0.01, 0.1, 6)[:, None, None]
    blob = np.exp(-((x - 50) ** 2 + (y - 40) ** 2) / 50)
    data = blob + sigma * rng.standard_normal(z.shape)
    errors = noise_errors(data)
    np.testing.assert_allclose(
        errors, np.broadcast_to(sigma, errors.shape), rtol=0.08)


def test_the_errors_of_a_prepared_cube_can_be_its_noise():
    write_cube('cube.fits')
    data = fits.getdata('cube.fits')
    noisy = data + 0.05 * np.random.default_rng(2).standard_normal(data.shape)
    fits.writeto('cube.fits', noisy.astype(np.float32), overwrite=True)
    prep_pixel_spectra('cube.fits', noise_error=True)
    np.testing.assert_allclose(
        fits.getdata('prep_cube_error.fits'), 0.05, rtol=0.3)
    with pytest.raises(ConfigError, match="one of"):
        prep.prep_pixel_spectra(
            'cube.fits', 'errors.fits', None, **UNCHANGED_SPECTRA,
            noise_error=True)


def test_the_noise_of_a_cube_is_measured_whatever_is_cropped_or_masked():
    # A mask of the source, or a crop to it, leaves its light, which
    # hides the noise; but flagged values (of -9 here) are no noise
    z, y, x = np.indices((4, 60, 60))
    source = np.hypot(x - 30, y - 30) < 12
    noise = 0.05 * np.random.default_rng(3).standard_normal(z.shape)
    data = (noise + 0.2 * source).astype(np.float32)
    flags = x < 20
    fits.writeto('cube.fits', data)
    fits.writeto('source.fits', source.astype(np.uint8))
    fits.writeto('flagged.fits', np.where(flags, -9, data))
    fits.writeto('flags.fits', flags.astype(np.uint8))
    for name, mask, options in (
            ('cube', 'source.fits', {}),
            ('cube', None, dict(roi_spat=[24, 37, 24, 37])),
            ('flagged', 'flags.fits', dict(mask_kind='invalid'))):
        prep.prep_pixel_spectra(
            f'{name}.fits', None, mask, noise_error=True,
            **UNCHANGED_SPECTRA | options)
        errors = fits.getdata(f'prep_{name}_error.fits')
        np.testing.assert_allclose(
            errors[np.isfinite(errors)], 0.05, rtol=0.1)


def test_noise_can_be_added_to_a_cube_without_it():
    # E.g. to a simulation: Gaussian noise of the dispersion given,
    # which is then the errors; of a seed, the same from run to run; the
    # errors come from one place at most
    write_cube('cube.fits')
    clean, _ = prep_pixel_spectra('cube.fits')
    noisy, _ = prep_pixel_spectra('cube.fits', add_noise=0.05, seed=1)
    errors = fits.getdata('prep_cube_error.fits')
    valid = np.isfinite(noisy)
    np.testing.assert_allclose(errors[valid], 0.05)
    assert np.std(noisy[valid] - clean[valid]) == pytest.approx(0.05, rel=0.1)
    again, _ = prep_pixel_spectra('cube.fits', add_noise=0.05, seed=1)
    np.testing.assert_array_equal(again, noisy)
    with pytest.raises(ConfigError, match="one of"):
        prep_pixel_spectra('cube.fits', add_noise=0.05, noise_error=True)
    with pytest.raises(ConfigError, match="above 0"):
        prep_pixel_spectra('cube.fits', add_noise=0)


def test_grown_masks_keep_faint_values_next_to_bright_ones():
    # From the seeds (S/N >= 5), the values of S/N >= 2 that touch them;
    # not those apart
    snr = np.zeros((7, 9))
    snr[3, 2] = 6
    snr[3, 3:6] = 3
    snr[0, 8] = 3
    mask = gbkfit.prep.grown_mask(snr, 5, 2)
    assert mask[3, 2:6].all() and mask.sum() == 4
    with pytest.raises(ValueError, match="at least the threshold"):
        gbkfit.prep.grown_mask(snr, 1, 2)


def test_the_continuum_of_spectra_is_subtracted():
    # A line on a linear continuum, different in each spectrum: fitted
    # outside the line, the continuum goes, the line stays
    z = np.arange(40)[:, None, None]
    rng = np.random.default_rng(3)
    slope, offset = rng.uniform(-1, 1, (2, 1, 3, 4))
    line = 5 * np.exp(-0.5 * ((z - 20) / 2) ** 2)
    cube = line + slope * z + offset
    cube[0, 1, 1] = np.nan
    channels = np.abs(np.arange(40) - 20) <= 12
    less, continuum = gbkfit.prep.subtract_continuum(cube, channels, 1)
    good = np.isfinite(cube)
    np.testing.assert_allclose(less[good], np.broadcast_to(line, cube.shape)[good],
                               atol=1e-6)


def test_the_continuum_checks_its_options_and_keeps_the_type():
    # Each check says what is wrong; a cube of float32 stays so
    cube = np.ones((10, 2, 2), np.float32)
    with pytest.raises(ValueError, match="10 channels; it has shape"):
        gbkfit.prep.subtract_continuum(cube, np.zeros(9, bool))
    with pytest.raises(ValueError, match="at least 0, not -1"):
        gbkfit.prep.subtract_continuum(cube, np.zeros(10, bool), -1)
    less, continuum = gbkfit.prep.subtract_continuum(
        cube, np.zeros(10, bool))
    assert less.dtype == continuum.dtype == np.float32
    np.testing.assert_allclose(continuum, 1)
