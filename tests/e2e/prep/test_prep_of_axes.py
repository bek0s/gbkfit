"""
Tests for the spectral axes of prepared data (gbkfit.tasks.prep): their
conversions, rests and media.
"""

import astropy.io.fits as fits
import astropy.wcs
import numpy as np
import pytest

from gbkfit.io import read_data
from gbkfit.prep import FitsArrays
from support.prep import (
    HEADER, SHAPE, assert_same_world, prep_pixel_spectra, write_cube)


def test_squeezed_axes_are_dropped_from_the_header():
    write_cube('cube.fits')
    data, header = prep_pixel_spectra('cube.fits')
    assert data.ndim == 3
    assert header['NAXIS'] == 3
    assert astropy.wcs.WCS(header).naxis == 3
    assert 'CTYPE4' not in header
    # The keywords that are not about coordinates are kept, and the unit
    # is written as gbkfit writes units
    assert header['BUNIT'] == 'Jy beam-1'
    assert_same_world(HEADER, header, offset=[0, 0, 0])


def with_cd(header):
    """
    The header with CDi_j (CDELTi times PCi_j) instead of PC and CDELT.
    """
    out = {
        k: v for k, v in header.items() if not k.startswith(('PC', 'CDELT'))}
    for i in range(1, 5):
        for j in range(1, 5):
            pc = header.get(f'PC{i}_{j}', float(i == j))
            if pc:
                out[f'CD{i}_{j}'] = header[f'CDELT{i}'] * pc
    return out


@pytest.mark.parametrize('header', [
    dict(HEADER, CDELT3=-10.0), with_cd(dict(HEADER, CDELT3=-10.0))],
    ids=['pc', 'cd'])
def test_decreasing_velocity_is_reversed(header):
    # The model needs increasing velocities; each channel keeps its
    # velocity (and each pixel its position on the sky)
    write_cube('cube.fits', header)
    data, header_out = prep_pixel_spectra('cube.fits')
    np.testing.assert_array_equal(data, fits.getdata('cube.fits')[0, ::-1])
    nz = SHAPE[1]
    pixel = np.array([[0, 0, 0], [3, 2, 4], [7, 5, nz - 1]], float).T
    flipped = pixel.copy()
    flipped[2] = nz - 1 - pixel[2]
    world_out = astropy.wcs.WCS(header_out).pixel_to_world_values(*pixel)
    world_in = astropy.wcs.WCS(fits.Header(header)).dropaxis(3) \
        .pixel_to_world_values(*flipped)
    np.testing.assert_allclose(world_out, world_in, rtol=0, atol=1e-9)
    # The model reads the prepared cube
    _, coords = read_data('prep_cube.fits')
    assert coords.step[2] == pytest.approx(10)


C = 299792.458


@pytest.mark.parametrize('cd', [False, True], ids=['pc', 'cd'])
def test_wavelength_axis_to_optical_velocities(cd):
    # Each channel of a linear wavelength axis gets the optical velocity
    # c (w / rest - 1) of its wavelength, exactly
    header = dict(
        HEADER, CTYPE3='WAVE', CUNIT3='Angstrom', CRVAL3=6500.0,
        CRPIX3=1.0, CDELT3=1.25)
    write_cube('cube.fits', with_cd(header) if cd else header)
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='6562.8 Angstrom'))
    assert header_out['CTYPE3'] == 'VOPT'
    data, coords = read_data('prep_cube.fits')
    np.testing.assert_allclose(coords.spectral.rest.to_value('Angstrom'), 6562.8)
    wavelength = 6500 + 1.25 * np.arange(SHAPE[1])
    velocity = coords.rval[2] + (np.arange(SHAPE[1]) - coords.rpix[2]) \
        * coords.step[2]
    np.testing.assert_allclose(
        velocity, C * (wavelength / 6562.8 - 1), rtol=0, atol=1e-6)


@pytest.mark.parametrize('ctype, medium', [
    ('WAVE', 'vacuum'), ('AWAV', 'air')])
def test_wavelength_axis_keeps_its_medium(ctype, medium):
    # The velocities and the rest of air wavelengths are in air
    header = dict(
        HEADER, CTYPE3=ctype, CUNIT3='Angstrom', CRVAL3=6500.0,
        CRPIX3=1.0, CDELT3=1.25)
    write_cube('cube.fits', header)
    prep_pixel_spectra('cube.fits', spectral=dict(rest='6562.8 Angstrom'))
    _, coords = read_data('prep_cube.fits')
    assert coords.spectral.medium == medium


@pytest.mark.parametrize('medium, airorvac', [
    ('vacuum', 'vac'), ('air', 'air')])
def test_optical_velocities_keep_the_medium_given(medium, airorvac):
    # An axis of optical velocities whose header does not state the
    # medium of its wavelengths (AIRORVAC) is in the medium given, which
    # the prepared file states
    write_cube('cube.fits', dict(HEADER, CTYPE3='VOPT', RESTWAV=6562.8e-10))
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(medium=medium))
    assert header_out['AIRORVAC'] == airorvac
    _, coords = read_data('prep_cube.fits')
    assert coords.spectral.medium == medium


def test_frequency_axis_to_radio_velocities():
    # A frequency that increases along the axis gives decreasing radio
    # velocities c (1 - f / rest), so the axis is reversed too
    header = dict(
        HEADER, CTYPE3='FREQ', CUNIT3='Hz', CRVAL3=1.419e9, CRPIX3=1.0,
        CDELT3=2e4)
    write_cube('cube.fits', header)
    data, _ = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='1420.405752 MHz'))
    np.testing.assert_array_equal(data, fits.getdata('cube.fits')[0, ::-1])
    _, coords = read_data('prep_cube.fits')
    np.testing.assert_allclose(coords.spectral.rest.to_value('Hz'), 1.420405752e9)
    frequency = (1.419e9 + 2e4 * np.arange(SHAPE[1]))[::-1]
    velocity = coords.rval[2] + (np.arange(SHAPE[1]) - coords.rpix[2]) \
        * coords.step[2]
    np.testing.assert_allclose(
        velocity, C * (1 - frequency / 1.420405752e9), rtol=0, atol=1e-6)


def test_channels_are_those_of_the_axis_in_velocities():
    # A frequency axis becomes radio velocities before the crop: the
    # channels (roi_spec) are those of the velocities, increasing, the
    # last ones of the frequencies
    header = dict(
        HEADER, CTYPE3='FREQ', CUNIT3='Hz', CRVAL3=1.419e9, CRPIX3=1.0,
        CDELT3=2e4)
    write_cube('cube.fits', header)
    data, _ = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='1420.405752 MHz'), roi_spec=[0, 3])
    np.testing.assert_array_equal(data, fits.getdata('cube.fits')[0, :-4:-1])


def test_velocity_axis_gets_the_rest():
    write_cube('cube.fits')
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='21.106 cm'))
    assert header_out['CTYPE3'] == 'VRAD'
    assert header_out['RESTFRQ'] == pytest.approx(
        C * 1e3 / 0.21106, rel=1e-9)
    _, coords = read_data('prep_cube.fits')
    assert coords.rval[2] == pytest.approx(HEADER['CRVAL3'])


def test_velocity_axis_takes_another_rest_exactly():
    # A velocity axis with a rest refers to it: the same one changes
    # nothing, and another one turns its velocities into those of the
    # new rest, at the same frequencies (relabelling would move every
    # line)
    write_cube('cube.fits', dict(HEADER, RESTFRQ=1.420405752e9))
    channels = np.arange(SHAPE[1])

    def velocities(header):
        # Km/s; astropy gives m/s
        spectral = astropy.wcs.WCS(fits.Header(header)).spectral
        return spectral.pixel_to_world_values(channels) / 1e3
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='1420.405752 MHz'))
    assert header_out['RESTFRQ'] == pytest.approx(1.420405752e9, rel=1e-9)
    np.testing.assert_allclose(velocities(header_out), velocities(HEADER))
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='115.271 GHz'))
    assert header_out['RESTFRQ'] == pytest.approx(115.271e9, rel=1e-9)
    np.testing.assert_allclose(
        115.271e9 * (1 - velocities(header_out) / C),
        1.420405752e9 * (1 - velocities(HEADER) / C), rtol=1e-12)


def test_converted_axis_keeps_no_old_rest():
    # The rest of the converted axis replaces the old rest keywords
    # (also in their old forms), which would otherwise be read instead
    header = dict(
        HEADER, CTYPE3='FREQ', CUNIT3='Hz', CRVAL3=1.15e11, CRPIX3=1.0,
        CDELT3=-1e6, RESTWAV=2.6e-3, RESTFREQ=1.42e9)
    write_cube('cube.fits', header)
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(rest='115.271 GHz'))
    assert 'RESTWAV' not in header_out and 'RESTFREQ' not in header_out
    _, coords = read_data('prep_cube.fits')
    np.testing.assert_allclose(coords.spectral.rest.to_value('GHz'), 115.271)


def test_rest_of_the_convention_of_the_axis_first():
    # A header with both rests gives that of the convention of its axis
    write_cube('cube.fits', dict(
        HEADER, CTYPE3='VRAD', RESTWAV=2.6e-3, RESTFRQ=1.420405752e9))
    _, coords = read_data('cube.fits')
    np.testing.assert_allclose(coords.spectral.rest.to_value('Hz'), 1.420405752e9)


@pytest.mark.parametrize('velocity, ctype', [
    ('radio', 'VRAD'), ('optical', 'VOPT')])
def test_aips_velocity_axes_need_their_convention(velocity, ctype):
    # VELO-HEL without VELREF is optical to AIPS (and astropy), radio to
    # MIRIAD (e.g. LVHIS): reading it is an error, and prep takes it (a
    # header that states its convention keeps it)
    header = dict(
        HEADER, CTYPE3='VELO-HEL', CUNIT3='m/s', CRVAL3=1.5e6, CDELT3=1e4,
        RESTFREQ=1.420405752e9)
    write_cube('cube.fits', header)
    for read in (read_data, prep_pixel_spectra):
        with pytest.raises(Exception, match="VELREF missing"):
            read('cube.fits')
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(convention=velocity))
    assert header_out['CTYPE3'] == ctype
    _, coords = read_data('prep_cube.fits')
    assert coords.step[2] == pytest.approx(10)


def test_an_axis_of_no_type_is_prepared_as_the_type_given():
    # CTYPE3 left out (and CUNIT3): refused, as nothing says what its
    # values are; of the type and the unit given, prepared with both in
    # the header of the prepared file, which reads as it is
    header = {
        key: value for key, value in HEADER.items()
        if key not in ('CTYPE3', 'CUNIT3')}
    write_cube('cube.fits', header)
    with pytest.raises(Exception, match='CTYPE3 missing'):
        prep_pixel_spectra('cube.fits')
    _, header_out = prep_pixel_spectra(
        'cube.fits', spectral=dict(kind='radio_velocity', unit='km/s'))
    assert header_out['CTYPE3'] == 'VRAD'
    _, coords = read_data('prep_cube.fits')
    assert coords.step[2] == pytest.approx(10)
    assert coords.rval[2] + (0 - coords.rpix[2]) * coords.step[2] == \
        pytest.approx(1450)


@pytest.mark.parametrize('header, message', [
    (dict(HEADER, CTYPE3='STOKES'), "no spectral axis"),
    (dict(HEADER, CTYPE3='VELO-F2V', RESTWAV=6.5628e-7), "not linear")])
def test_spectral_axes_that_cannot_be_converted(header, message):
    write_cube('cube.fits', header)
    with pytest.raises(Exception, match=message):
        prep_pixel_spectra('cube.fits', spectral=dict(rest='6562.8 Angstrom'))


def test_logarithmic_wavelengths_get_the_rest():
    # A WAVE-LOG axis keeps its type and gets the rest, which the
    # reading takes as the log velocities c ln(w / rest)
    header = {k: v for k, v in HEADER.items() if k[-1] != '4'} | dict(
        CTYPE3='WAVE-LOG', CUNIT3='m', CRVAL3=6600e-10, CRPIX3=6,
        CDELT3=1e-13)
    del header['BUNIT']
    fits.writeto('cube.fits', np.ones(SHAPE[1:], np.float32),
                 fits.Header(header))
    prep_pixel_spectra('cube.fits', spectral=dict(rest='6564.61 Angstrom'))
    out = fits.getheader('prep_cube.fits')
    assert out['CTYPE3'] == 'WAVE-LOG'
    assert out['RESTWAV'] == pytest.approx(6564.61e-10)
    _, coords = read_data('prep_cube.fits')
    assert coords.spectral.convention == 'log'
    assert coords.step[2] == pytest.approx(
        299792.458 * 1e-13 / 6600e-10, rel=1e-9)


def test_a_crop_takes_one_slice_of_step_1_for_each_axis():
    # One slice shifted the reference pixel of every axis by its start;
    # a step was ignored
    write_cube('cube.fits')
    cube = FitsArrays.read('cube.fits')
    with pytest.raises(ValueError, match="one slice for each of the 3 axes"):
        cube.crop((slice(1, 3),))
    with pytest.raises(ValueError, match="of step 1"):
        cube.crop((slice(None), slice(None, None, 2), slice(None)))
