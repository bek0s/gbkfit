"""
Tests for the preparation of the PSFs and LSFs of instruments, and of
the spectra of NIRSpec (gbkfit.tasks.prep).
"""

import os

import astropy.io.fits as fits
import astropy.table
import astropy.units as u
import numpy as np
import pytest

import gbkfit.prep
from gbkfit.config import InputError
from gbkfit.grid import VelocityConvention
from gbkfit.instrument import VelocityChannel, lsf_parser, psf_parser
from gbkfit.prep import (
    kmos3d_lsf_table, kmos3d_psf, muse_psf_table, resolving_power_lsf_table)
from gbkfit.tasks import prep
from gbkfit.units import parse_quantity


@pytest.mark.parametrize('keywords', [
    # FWHM = 0.8 - 2e-5 (w - 7000) arcsec, beta = 2.5 (of MPDAF: the
    # wavelength normalised to [-0.5, 0.5] from 5000 to 9000 Angstrom)
    dict(FSFMODE='MOFFAT1', FSF00BET=2.5, FSF00FWA=0.94, FSF00FWB=-2e-5),
    dict(FSFMODE='MOFFAT2', FSFLB1=5000, FSFLB2=9000, FSF00FNC=2,
         FSF00F00=-0.08, FSF00F01=0.8, FSF00BNC=1, FSF00B00=2.5),
    # As MPDAF writes its mode 2: the integer
    dict(FSFMODE=2, FSFLB1=5000, FSFLB2=9000, FSF00FNC=2,
         FSF00F00=-0.08, FSF00F01=0.8, FSF00BNC=1, FSF00B00=2.5)])
def test_psf_of_muse(tmp_path, keywords):
    # In the primary header of the cube, which has no array: its cube
    # is in the HDU after it
    path = tmp_path / 'cube.fits'
    fits.HDUList([
        fits.PrimaryHDU(header=fits.Header(keywords)),
        fits.ImageHDU(np.zeros((2, 2, 2)), name='DATA')]).writeto(path)
    prep.prep_psf_muse(str(path), str(tmp_path))
    table = str(tmp_path / 'prep_psf.ecsv')
    psf = psf_parser.load(dict(
        type='moffat',
        fwhm=dict(file=table, points='wavelength', column='fwhm'),
        beta=dict(file=table, points='wavelength', column='beta')))
    moffat, = psf.at([7000] * u.AA)
    assert moffat.dump()['beta'] == pytest.approx(2.5)
    assert moffat.dump()['fwhm'] == pytest.approx(0.8)


def test_lsf_of_muse(tmp_path):
    table = prep.prep_lsf_muse(str(tmp_path))
    assert table == str(tmp_path / 'prep_lsf.ecsv')
    lsf = lsf_parser.load(dict(
        type='gauss',
        fwhm=dict(file=table, points='wavelength', column='fwhm')))
    # A FWHM of 2.48 Angstrom at 7000 Angstrom, which spans c FWHM /
    # 7000 km/s of an axis of optical velocities of a rest of
    # 7000 Angstrom
    gauss, = lsf.at([7000] * u.AA)
    fwhm = 5.866e-8 * 7000 ** 2 - 9.187e-4 * 7000 + 6.040
    assert u.isclose(parse_quantity(gauss.dump()['fwhm']), fwhm * u.AA)
    channel = VelocityChannel(0.0, 10.0, VelocityConvention(7000 * u.AA))
    assert channel.span(gauss._scale) == pytest.approx(
        299792.458 * fwhm / 7000 / np.sqrt(8 * np.log(2)))


def test_beams_of_casa(tmp_path):
    header = fits.Header(dict(
        CTYPE1='RA---SIN', CDELT1=-1 / 3600, CUNIT1='deg',
        CTYPE2='DEC--SIN', CDELT2=1 / 3600, CUNIT2='deg',
        CTYPE3='FREQ', CRVAL3=1.42e9, CDELT3=1e5, CRPIX3=1, CUNIT3='Hz',
        CASAMBM=True))
    beams = fits.BinTableHDU.from_columns([
        fits.Column(name='BMAJ', format='E', unit='arcsec',
                    array=[10.0, 12.0, 14.0]),
        fits.Column(name='BMIN', format='E', unit='arcsec',
                    array=[8.0, 9.0, 10.0]),
        fits.Column(name='BPA', format='E', unit='deg',
                    array=[30.0, 31.0, 32.0]),
        fits.Column(name='CHAN', format='J', array=[0, 1, 2]),
        fits.Column(name='POL', format='J', array=[0, 0, 0])], name='BEAMS')
    path = tmp_path / 'cube.fits'
    fits.HDUList(
        [fits.PrimaryHDU(np.zeros((3, 2, 2)), header), beams]).writeto(path)
    prep.prep_psf_casa_beams(str(path), str(tmp_path))
    table = str(tmp_path / 'prep_psf.ecsv')
    psf = psf_parser.load(dict(type='gauss', **{
        name: dict(file=table, points='frequency', column=name)
        for name in ('bmaj', 'bmin', 'bpa')}))
    # The frequency of the second channel
    beam, = psf.at([1.4201e9] * u.Hz)
    assert beam.dump() == pytest.approx(
        dict(type='gauss', bmaj=12, bmin=9, bpa=31))


@pytest.mark.skipif(
    'GBKFIT_TEST_NIRSPEC_CAL' not in os.environ,
    reason="needs a cal file of a source of NIRSpec MSA (e.g. "
           "jw01210-o001_s000009382_nirspec_f290lp-g395m_cal.fits of MAST) "
           "in GBKFIT_TEST_NIRSPEC_CAL")
def test_nirspec_msa_spectra_of_a_source_in_a_slitlet():
    # A source in a slitlet of 3 shutters, observed at 3 nods, whose
    # background is the other nods: each exposure has the others, of the
    # sky moved by one or two pitches along the slit, of weights -1/2
    pytest.importorskip('stdatamodels')
    spectra = gbkfit.prep.nirspec_msa_spectra(
        os.environ['GBKFIT_TEST_NIRSPEC_CAL'])
    assert len(spectra) == 3
    for slitlet in spectra:
        shutters = slitlet.slit_mask.rectangles()
        pitch = shutters[1, 2] - shutters[0, 2]
        assert [e.weight() for e in slitlet.exposures] == [1, -0.5, -0.5]
        # Nods of about a pitch: the source within 1% of a pitch of the
        # same place in its shutters
        nods = np.array([e.sky_offset() for e in slitlet.exposures[1:]])
        np.testing.assert_allclose(
            np.round(nods[:, 1] / pitch), nods[:, 1] / pitch, atol=0.02)
        np.testing.assert_allclose(nods[:, 0], 0, atol=0.01)
        # The centre of the shutter of the source is the reference
        # pixel
        assert np.any(
            (shutters[:, 0] < 0) & (shutters[:, 1] > 0)
            & (shutters[:, 2] < 0) & (shutters[:, 3] > 0))
        # Light from across the shutter lands moved along the
        # dispersion, about a pixel of the detector for each pixel of
        # the image: as that of other wavelengths
        coords = slitlet.dataset.grid().coords
        x, y = coords.rpix
        wave = 4e-6
        dx, _ = slitlet.trace.offsets(wave, [x, x + 0.5], [y, y])
        assert (x + 0.5 + dx[1]) - (x + dx[0]) == pytest.approx(0.5, abs=0.02)


@pytest.mark.skipif(
    not {'GBKFIT_TEST_NIRSPEC_CAL', 'GBKFIT_TEST_NIRSPEC_S2D'} <= set(
        os.environ),
    reason="needs the cal and s2d files of a source of NIRSpec MSA in "
           "GBKFIT_TEST_NIRSPEC_CAL and GBKFIT_TEST_NIRSPEC_S2D")
def test_nirspec_msa_rectified_spectra_of_a_source_in_a_slitlet():
    # The s2d of 3 nods, each the background of the others, aligned on
    # the sky: each nod moved back to the sky, of weight 1/3, and the
    # others subtracted from it, of weights -1/6
    pytest.importorskip('stdatamodels')
    spectra = gbkfit.prep.nirspec_msa_rectified(
        os.environ['GBKFIT_TEST_NIRSPEC_S2D'],
        os.environ['GBKFIT_TEST_NIRSPEC_CAL'])
    assert spectra.resampled
    weights = [e.weight() for e in spectra.exposures]
    np.testing.assert_allclose(weights, [1 / 3, -1 / 6, -1 / 6] * 3)
    for exposure in spectra.exposures:
        if exposure.weight() > 0:
            np.testing.assert_allclose(
                exposure.image_offset(), np.negative(exposure.sky_offset()))


def test_lsf_of_resolving_powers(tmp_path):
    # A Gaussian of a FWHM of c / R km/s of the light, at the points of
    # the table (of a CSV file, whose points have no unit of their own)
    path = tmp_path / 'r.csv'
    path.write_text('wave,R\n1.0,2000\n2.0,3000\n')
    with pytest.raises(InputError, match="'wave', has no unit"):
        prep.prep_lsf_resolving_power(str(path), 'wave', 'R', None, None,
                                      str(tmp_path))
    prep.prep_lsf_resolving_power(
        str(path), 'wave', 'R', points_unit='um', output_dir=str(tmp_path))
    lsf = lsf_parser.load(dict(type='gauss', fwhm=dict(
        file=str(tmp_path / 'prep_lsf.ecsv'), points='wave',
        column='fwhm')))
    assert u.isclose(lsf.at([1.5] * u.um)[0]._scale * np.sqrt(8 * np.log(2)),
                     (299792.458 / 2000 + 299792.458 / 3000) / 2 * u.km / u.s)
    # A resolving power is a number
    wrong = tmp_path / 'r.ecsv'
    astropy.table.QTable(dict(
        wave=[1.0, 2.0] * u.um, R=[1.0, 2.0] * u.AA)).write(wrong)
    with pytest.raises(InputError, match="'R', has a unit"):
        prep.prep_lsf_resolving_power(
            str(wrong), 'wave', 'R', output_dir=str(tmp_path))


def test_resolving_powers_are_checked():
    # One at each point, each positive (the message says which is wrong,
    # not every power); the column of the points is named for their kind
    with pytest.raises(
            ValueError, match=r"\(1000,\), the resolving powers \(999,\)"):
        resolving_power_lsf_table(
            np.linspace(1, 2, 1000) * u.um, np.full(999, 3000.0))
    with pytest.raises(ValueError, match="positive; the lowest is -1$"):
        resolving_power_lsf_table([1, 2] * u.um, [3000, -1])
    assert resolving_power_lsf_table(
        [1, 2] * u.GHz, [10, 20]).colnames == ['frequency', 'fwhm']


def kmos3d_file(path):
    """
    A cube of KMOS3D: its keywords of the resolving power and the PSF.
    """
    primary = fits.PrimaryHDU(header=fits.Header({
        'ESO K3D RES ORDER': 1, 'ESO K3D RES COEFF0': 1000.0,
        'ESO K3D RES COEFF1': 1500.0}))
    cube = fits.ImageHDU(np.zeros((11, 3, 3)), fits.Header(dict(
        CTYPE3='WAVE', CUNIT3='um', CRVAL3=2.0, CDELT3=0.05, CRPIX3=1)),
        name='X flux')
    psf = fits.ImageHDU(np.zeros((5, 5)), fits.Header({
        'ESO K3D PSF MOFFAT FWHM_MAJ': 0.5, 'ESO K3D PSF MOFFAT FWHM_MIN': 0.4,
        'ESO K3D PSF MOFFAT BETA': 2.5, 'ESO K3D PSF MOFFAT PA': 30.0}),
        name='X PSF')
    fits.HDUList([primary, cube, psf]).writeto(path)


def test_psf_and_lsf_of_kmos3d(tmp_path):
    # The PSF: the Moffat its header fits, by its FWHM; the LSF: of the
    # resolving power, a polynomial of the wavelength in micron
    import ruamel.yaml
    path = tmp_path / 'cube.fits'
    kmos3d_file(path)
    prep.prep_psf_kmos3d(str(path), str(tmp_path / 'psf'))
    with open(tmp_path / 'psf' / 'prep_psf.yaml', encoding='utf-8') as f:
        options = dict(ruamel.yaml.YAML(typ='safe').load(f))
    assert options == dict(
        type='moffat', fwhm=0.5, beta=2.5, ratio=pytest.approx(0.8),
        posa=30.0)
    psf_parser.load(options)
    prep.prep_lsf_kmos3d(str(path), str(tmp_path / 'lsf'))
    lsf = lsf_parser.load(dict(type='gauss', fwhm=dict(
        file=str(tmp_path / 'lsf' / 'prep_lsf.ecsv'), points='wavelength',
        column='fwhm')))
    # R = 1000 + 1500 x 2.2 at 2.2 micron
    assert u.isclose(lsf.at([2.2] * u.um)[0]._scale * np.sqrt(8 * np.log(2)),
                     299792.458 / 4300 * u.km / u.s)


@pytest.mark.parametrize('keywords, message', [
    (dict(FSFMODE='MOFFAT3'), "MOFFAT1 or MOFFAT2; it is 'MOFFAT3'"),
    (dict(FSFMODE='MOFFAT1'), "FSFMODE MOFFAT1, but no field"),
    # A KeyError before
    (dict(FSFMODE='MOFFAT1', FSF00BET=2.5, FSF00FWA=0.9),
     "incomplete: .*FSF00FWB"),
    (dict(FSFMODE='MOFFAT1', FSF00FNC=2), "incomplete: .*FSF00FWA")])
def test_psf_of_muse_says_what_the_header_lacks(keywords, message):
    with pytest.raises(ValueError, match=message):
        muse_psf_table(fits.Header(keywords))


def test_keywords_that_kmos3d_lacks_are_named():
    # A KeyError before
    with pytest.raises(ValueError, match="lacks ESO K3D RES COEFF1$"):
        kmos3d_lsf_table(fits.Header({
            'ESO K3D RES ORDER': 1, 'ESO K3D RES COEFF0': 1000.0}),
            fits.Header())
    with pytest.raises(
            ValueError,
            match="lacks ESO K3D PSF MOFFAT BETA, ESO K3D PSF MOFFAT PA$"):
        kmos3d_psf(fits.Header({
            'ESO K3D PSF MOFFAT FWHM_MAJ': 0.5,
            'ESO K3D PSF MOFFAT FWHM_MIN': 0.4}))
