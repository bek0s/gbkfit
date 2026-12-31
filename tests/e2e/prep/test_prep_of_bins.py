"""
Tests for the preparation of maps and spectra of bins and regions
(gbkfit.tasks.prep).
"""

import astropy.io.fits as fits
import astropy.units as u
import astropy.wcs
import numpy as np
import pytest
import scipy.ndimage
from astropy.table import Table

import gbkfit.prep
from gbkfit.dataset import RegionsBins, dataset_parser
from gbkfit.io import read_data
from gbkfit.prep import bin_values
from gbkfit.tasks import prep
from support.prep import HEADER, SHAPE, write_cube, written


def test_binned_maps_to_one_value_per_bin():
    # Maps whose pixels hold the value of their bin (as DAP and GIST
    # write them) become a vector of one value per bin; the bins are
    # numbered from 0 in the order of their numbers
    bins = np.full((8, 10), -1)
    bins[1:4, 1:5] = 7
    bins[4:7, 2:9] = 3
    bins[0, 9] = 12
    velocity = np.where(bins == 7, 120.0, np.where(bins == 3, -40.0, 5.0))
    velocity[bins < 0] = np.nan
    error = np.where(bins == 7, 2.0, 3.0)
    mask = np.ones_like(velocity)
    mask[0, 9] = 0                          # bin 12 is masked
    header = {k: v for k, v in HEADER.items() if k[-1] in '12' or k == 'BUNIT'}
    fits.writeto('bins.fits', bins.astype(np.int32), fits.Header(header))
    fits.writeto('vel.fits', velocity.astype(np.float32))
    fits.writeto('evel.fits', error.astype(np.float32))
    fits.writeto('mvel.fits', mask.astype(np.float32))
    files = prep.prep_region_moments(
        'bins.fits', ['vel.fits'], ['evel.fits'], ['mvel.fits'], 'float32')
    assert files == written(
        file_bins='prep_bins.fits', file_d=['prep_vel.fits'],
        file_e=['prep_vel_error.fits'])
    np.testing.assert_array_equal(
        fits.getdata('prep_bins.fits'),
        np.searchsorted([3, 7, 12], bins) * (bins >= 0) - (bins < 0))
    np.testing.assert_array_equal(fits.getdata('prep_vel.fits'), [-40, 120, np.nan])
    dataset = dataset_parser.load(dict(
        type='region_moments',
        regions=dict(type='bins', file='prep_bins.fits'),
        moment1=dict(data='prep_vel.fits', error='prep_vel_error.fits')))
    assert dataset.regions().nregions() == 3
    np.testing.assert_array_equal(dataset['moment1'].mask(), [1, 1, 0])
    np.testing.assert_array_equal(dataset['moment1'].error()[:2], [3, 2])
    # The world coordinates of the bins are kept
    _, coords = read_data('prep_bins.fits')
    assert coords.rpix == (11.5, 9.5)


def test_binned_maps_keep_their_unit():
    # A moment 1 in m/s: without its unit, it would be read in km/s
    bins = np.array([[0, 0], [1, 1]])
    fits.writeto('bins.fits', bins.astype(np.int32))
    fits.writeto('vel.fits', np.array([[1e5, 1e5], [2e5, 2e5]]),
                 fits.Header(dict(BUNIT='m/s')))
    fits.writeto('evel.fits', np.full((2, 2), 5e3))
    prep.prep_region_moments(
        'bins.fits', ['vel.fits'], ['evel.fits'], None, 'float32')
    assert fits.getheader('prep_vel.fits')['BUNIT'] == 'm s-1'
    assert fits.getheader('prep_vel_error.fits')['BUNIT'] == 'm s-1'
    dataset = dataset_parser.load(dict(
        type='region_moments',
        regions=dict(type='bins', file='prep_bins.fits'),
        moment1=dict(data='prep_vel.fits', error='prep_vel_error.fits')))
    np.testing.assert_allclose(dataset['moment1'].data(), [100, 200])
    np.testing.assert_allclose(dataset['moment1'].error(), [5, 5])


def test_bins_of_a_plane_of_a_file_of_planes():
    # e.g. the BINID of the MAPS of MaNGA's DAP: the bins of each step
    # of its analysis, a plane each along the last axis
    sky = dict(
        CTYPE1='RA---TAN', CUNIT1='deg', CRVAL1=150.0, CRPIX1=5.0,
        CDELT1=-1 / 3600, CTYPE2='DEC--TAN', CUNIT2='deg', CRVAL2=2.0,
        CRPIX2=4.0, CDELT2=1 / 3600)
    halves = np.where(np.arange(10) < 5, 0, 1) * np.ones((8, 1), np.int32)
    fits.writeto('binid.fits', np.stack([np.zeros_like(halves), halves]),
                 fits.Header(sky | dict(WCSAXES=3, CRPIX3=1.0, CDELT3=1.0)))
    fits.writeto(
        'vel.fits', np.where(halves == 0, 100.0, 200.0), fits.Header(sky))
    prep.prep_region_moments(
        ('binid.fits', None, 1), ['vel.fits'], None, None, 'float64')
    np.testing.assert_array_equal(fits.getdata('prep_vel.fits'), [100, 200])
    with pytest.raises(ValueError, match="plane 2 is not one"):
        prep.prep_region_moments(
            ('binid.fits', None, 2), ['vel.fits'], None, None, 'float64')


@pytest.mark.parametrize('cdelt1', [-1 / 3600, 1 / 3600])
def test_bins_without_world_coordinates_are_on_the_pixels_of_the_file(
        cdelt1):
    # Bins without world coordinates (as vorbin often writes them) are
    # on the pixels of the file of the data: of a cube or a map with
    # east to the right of north too (CDELT1 > 0), which reading
    # mirrors, each bin takes its own pixels of the file, not those of
    # the mirrored bin
    sky = dict(
        CTYPE1='RA---TAN', CUNIT1='deg', CRVAL1=150.0, CRPIX1=5.0,
        CDELT1=cdelt1, CTYPE2='DEC--TAN', CUNIT2='deg', CRVAL2=2.0,
        CRPIX2=4.0, CDELT2=1 / 3600)
    bins = np.where(np.arange(10) < 5, 0, 1) * np.ones((8, 1), np.int32)
    fits.writeto('bins.fits', bins)
    cube = np.random.default_rng(2).uniform(0, 1, (6, 8, 10))
    fits.writeto('cube.fits', cube, fits.Header(sky | dict(
        CTYPE3='VRAD', CUNIT3='km/s', CRVAL3=1000.0, CRPIX3=1.0,
        CDELT3=10.0)))
    fits.writeto(
        'map.fits', np.where(bins == 0, 100.0, 200.0), fits.Header(sky))
    prep.prep_region_spectra(
        'bins.fits', 'cube.fits', None, None, None, 'float64')
    np.testing.assert_allclose(
        fits.getdata('prep_cube.fits'),
        np.stack([cube[:, bins == k].sum(axis=1) for k in (0, 1)], axis=1))
    prep.prep_region_moments('bins.fits', ['map.fits'], None, None, 'float64')
    np.testing.assert_array_equal(fits.getdata('prep_map.fits'), [100, 200])


def test_binned_maps_must_hold_one_value_per_bin():
    bins = np.zeros((4, 4))
    values = np.ones((4, 4))
    values[0, 0] = 2
    fits.writeto('bins.fits', bins)
    fits.writeto('vel.fits', values)
    with pytest.raises(Exception, match="bin 0 hold different values"):
        prep.prep_region_moments('bins.fits', ['vel.fits'], None, None, 'float32')


def test_the_moments_of_the_gauss_hermite_series_of_a_table():
    # The mean and the dispersion of the series of each row (e.g. of
    # pPXF), exactly those of the series (here by quadrature), and their
    # errors to first order (here by finite differences)
    rows = [(10.0, 143.22, 0.0, -0.0096), (-50.0, 120.0, 0.08, 0.05)]
    errors = [2.0, 3.0, 0.02, 0.03]
    kms = u.km / u.s
    v, sigma, h3, h4 = np.transpose(rows)
    Table(dict(
        V=v * kms, SIGMA=sigma * kms, H3=h3, H4=h4, EV=[2.0] * 2 * kms,
        ES=[3.0] * 2 * kms, EH3=[0.02] * 2, EH4=[0.03] * 2,
    )).write('kinematics.fits')
    prep.prep_gauss_hermite_moments(
        'kinematics.fits', ['V', 'SIGMA', 'H3', 'H4'],
        ['EV', 'ES', 'EH3', 'EH4'])
    table = Table.read('prep_kinematics.ecsv')
    assert table['dispersion'].unit == kms
    velocity = np.linspace(-3000, 3000, 600001)

    def moments(coefficients):
        v0, s, c3, c4 = coefficients
        w = (velocity - v0) / s
        series = np.exp(-w ** 2 / 2) * (
            1 + c3 * (2 * w ** 3 - 3 * w) / np.sqrt(3)
            + c4 * (4 * w ** 4 - 12 * w ** 2 + 3) / (2 * np.sqrt(6)))
        total = np.trapezoid(series, velocity)
        mean = np.trapezoid(series * velocity, velocity) / total
        return np.array([mean, np.sqrt(np.trapezoid(
            series * (velocity - mean) ** 2, velocity) / total)])

    for i, row in enumerate(rows):
        np.testing.assert_allclose(
            [table['mean'][i], table['dispersion'][i]], moments(row),
            rtol=1e-9, atol=1e-9)
        steps = np.diag([1e-5, 1e-5, 1e-7, 1e-7])
        partials = [
            (moments(row + step) - moments(row - step)) / (2 * step.sum())
            for step in steps]
        expected = np.sqrt(np.sum(
            (np.array(partials) * np.array(errors)[:, None]) ** 2, axis=0))
        np.testing.assert_allclose(
            [table['mean_error'][i], table['dispersion_error'][i]],
            expected, rtol=1e-4)


def test_region_spectra_keep_the_spectral_axis_of_the_cube():
    # Logarithmic wavelengths (e.g. MaNGA's LOGCUBE): the wavelengths of
    # the spectra are those of the channels of the cube, all of them
    # (not the linear axis of the first two), and the frame is kept
    sky = {k: v for k, v in HEADER.items() if k[-1] in '12'}
    nw = 400
    cube = sky | dict(
        CTYPE3='WAVE-LOG', CUNIT3='m', CRVAL3=6e-7, CDELT3=6e-7 * 1e-3,
        CRPIX3=1, SPECSYS='BARYCENT')
    fits.writeto('cube.fits', np.ones((nw, 20, 24)), fits.Header(cube))
    fits.writeto('bins.fits', np.zeros((20, 24)), fits.Header(sky))
    prep.prep_region_spectra(
        'bins.fits', 'cube.fits', None, None, None, 'float64')
    header = fits.getheader('prep_cube.fits')
    assert header['SPECSYS'] == 'BARYCENT'
    channels = np.arange(nw)
    out = astropy.wcs.WCS(header).sub([2]).pixel_to_world_values(channels)
    expected = astropy.wcs.WCS(fits.Header(cube)).sub([3]) \
        .pixel_to_world_values(channels)
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_region_spectra_are_the_sums_of_the_spectra_of_their_bins():
    # Bins 7 (left), 3 (right) and none (the first column): their
    # spectra are the sums of the fluxes of their valid pixels, with the
    # errors of the sums, and the velocities of the cube; in Jy/beam,
    # the flux of a pixel (of 1 arcsec^2) is its value over the beam (in
    # arcsec^2), whose sums are in Jy
    write_cube('cube.fits', HEADER | dict(BMAJ=4 / 3600, BMIN=2 / 3600))
    per_beam = 1 / (np.pi / (4 * np.log(2)) * 4 * 2)
    cube = fits.getdata('cube.fits')[0].astype(float) * per_beam
    error = np.full(SHAPE, 0.1)
    error[0, :, 2, 5] = np.nan  # An invalid pixel, left out
    fits.writeto('error.fits', error)
    bins = np.full(SHAPE[2:], 7.0)
    bins[:, 12:] = 3
    bins[:, 0] = -1
    header = {k: v for k, v in HEADER.items() if k[-1] in '12' or k == 'BUNIT'}
    fits.writeto('bins.fits', bins, fits.Header(header))
    files = prep.prep_region_spectra(
        'bins.fits', 'cube.fits', 'error.fits', None, None, 'float64')
    assert files == written(
        file_bins='prep_bins.fits', file_d='prep_cube.fits',
        file_e='prep_cube_error.fits', valid='prep_cube_valid.fits')
    index = fits.getdata('prep_bins.fits')
    assert set(np.unique(index)) == {-1, 0, 1}
    spectra = fits.getdata('prep_cube.fits')
    errors = fits.getdata('prep_cube_error.fits')
    assert spectra.shape == (SHAPE[1], 2)
    left = (bins == 7)
    left[2, 5] = False
    np.testing.assert_allclose(spectra[:, 1], cube[:, left].sum(axis=1))
    # The noise of two pixels has the correlation of the beam, whose
    # major axis is to the north, 30 degrees from the y axis
    y, x = np.nonzero(left)
    dy, dx, angle = y - y[:, None], x - x[:, None], np.radians(30)
    major = dy * np.cos(angle) - dx * np.sin(angle)
    minor = dx * np.cos(angle) + dy * np.sin(angle)
    correlation = np.exp(
        -4 * np.log(2) * ((major / 4) ** 2 + (minor / 2) ** 2))
    np.testing.assert_allclose(
        errors[:, 1], 0.1 * per_beam * np.sqrt(correlation.sum()), rtol=1e-3)
    np.testing.assert_allclose(spectra[:, 0], cube[:, bins == 3].sum(axis=1))
    assert fits.getheader('prep_cube.fits')['BUNIT'] == 'Jy'
    # The pixels valid in each channel, which the model then sums
    # alike
    valid = fits.getdata('prep_cube_valid.fits')
    assert valid.shape == cube.shape and valid[:, 2, 5].sum() == 0
    assert valid.sum() == valid.size - len(cube)

    _, coords = read_data('prep_cube.fits')
    np.testing.assert_allclose(
        coords.rval[1] + coords.step[1] * (np.arange(3) - coords.rpix[1]),
        1500 + 10 * (np.arange(3) - 5))


@pytest.mark.parametrize('tessellation', ['wvt', 'cvt'])
def test_voronoi_bins_are_of_the_target_sn(tessellation):
    # An exponential disk on noise, in a circle: each pixel of the
    # circle in one bin, of connected pixels, the bins of about the
    # target S/N (to some 10%: Cappellari & Copin 2003)
    rng = np.random.default_rng(4)
    y, x = np.indices((60, 60)) - 29.5
    r = np.hypot(x, 1.4 * y)
    signal = 100 * np.exp(-r / 6) + 2 * rng.standard_normal(r.shape)
    signal[r > 27] = np.nan
    noise = np.full(r.shape, 2.0)
    bins = gbkfit.prep.voronoi_bins(signal, noise, 20, tessellation)
    assert np.array_equal(bins >= 0, np.isfinite(signal))
    nbins = bins.max() + 1
    for i in range(nbins):
        assert scipy.ndimage.label(bins == i, np.ones((3, 3)))[1] == 1
    binned = bins >= 0
    sn = (np.bincount(bins[binned], signal[binned])
          / np.sqrt(np.bincount(bins[binned], noise[binned] ** 2)))
    assert np.median(sn) == pytest.approx(20, rel=0.1)
    assert sn.min() > 0.6 * 20
    with pytest.raises(ValueError, match="below the target"):
        gbkfit.prep.voronoi_bins(signal, noise, 1e6)


def test_voronoi_bins_are_the_regions_of_spectra():
    # Bins of the summed cube (of no unit: its spectra are sums),
    # written with its spatial coordinates: the bins of region spectra,
    # of every pixel
    write_cube('cube.fits', {k: v for k, v in HEADER.items() if k != 'BUNIT'})
    cube = fits.getdata('cube.fits')[0].astype(float)
    signal = cube.sum(axis=0)
    bins = gbkfit.prep.voronoi_bins(signal, np.full(signal.shape, 0.05), 30)
    header = {k: v for k, v in HEADER.items() if k[-1] in '12'}
    fits.writeto('bins.fits', bins, fits.Header(header))
    prep.prep_region_spectra(
        'bins.fits', 'cube.fits', None, None, None, 'float64')
    nbins = bins.max() + 1
    spectra = fits.getdata('prep_cube.fits')
    assert nbins > 1 and spectra.shape == (SHAPE[1], nbins)
    np.testing.assert_allclose(spectra.sum(axis=1), cube.sum(axis=(1, 2)))
    regions = RegionsBins.load(dict(file='prep_bins.fits'))
    assert regions.nregions() == nbins


def test_voronoi_bins_need_a_pixel_of_signal_and_noise():
    # Not "an S/N of nan, below the target"
    with pytest.raises(ValueError, match="no pixel has finite signal"):
        gbkfit.prep.voronoi_bins(
            np.full((4, 4), np.nan), np.ones((4, 4)), 5)


def test_the_values_of_bins_are_those_of_their_pixels():
    # NaN for a bin without finite pixels; pixels of a bin that differ
    # are an error that names the bin
    index = np.array([[0, 0, -1], [2, 2, 1]])
    data = np.array([[3.0, 3.0, 7.0], [5.0, 5.0, np.nan]])
    np.testing.assert_array_equal(
        bin_values(index, 3, data), [3, np.nan, 5])
    data[1, 1] = 6
    with pytest.raises(ValueError, match="bin 2 hold different values"):
        bin_values(index, 3, data)
