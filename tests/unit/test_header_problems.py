"""
Tests for the problems of headers of files of data: the steps and
references they leave out (see reference_errors), every independent
problem found together (see describe_fits), short messages of the
failures of wcslib and astropy, and the unit of the values, stated or of
the header (see data_unit).
"""

import re

import numpy as np
import pytest
from astropy.io import fits

from gbkfit.config import ConfigProblem, InputError
from gbkfit.dataset import Data, dataset_parser
from gbkfit.io import (
    SpectralReading, describe_fits, read_arrays, read_oriented)
from gbkfit.prep.arrays import FitsArrays


SKY = dict(
    CTYPE1='RA---SIN', CRVAL1=150.0, CDELT1=-1 / 3600, CRPIX1=4.0,
    CUNIT1='deg', CTYPE2='DEC--SIN', CRVAL2=2.0, CDELT2=1 / 3600,
    CRPIX2=3.0, CUNIT2='deg')
SPECTRAL = dict(
    CTYPE3='VRAD', CRVAL3=1000.0, CDELT3=10.0, CRPIX3=1.0, CUNIT3='km/s')


def write(path, header, shape=(5, 6, 7)):
    fits.writeto(path, np.ones(shape, np.float32), fits.Header(header))
    return str(path)


def problems(path, **options):
    """The problems of the first HDU of a file, as (path, message)."""
    return [(p.path, p.message) for p in describe_fits(path, **options)[0]
            .problems if p.severity == 'error']


def without(header, *keys):
    return {key: value for key, value in header.items() if key not in keys}


def raised(path, call):
    """The errors that a call raises, alone or together, as problems."""
    with pytest.raises(Exception) as e:
        call()
    errors = getattr(e.value, 'exceptions', [e.value])
    assert all(isinstance(error, InputError) for error in errors)
    return [(error.config_path, error.message.removeprefix(f"{path}: "))
            for error in errors]


@pytest.mark.parametrize('left_out, expected', [
    (('CDELT1',), [(['step'], 'CDELT1 missing')]),
    (('CRPIX2',), [(['rpix'], 'CRPIX2 missing')]),
    (('CRVAL1', 'CRVAL2'), [
        (['rval'], 'CRVAL1 missing'), (['rval'], 'CRVAL2 missing')]),
    (('CDELT3',), [(['spectral', 'step'], 'CDELT3 missing')]),
    (('CRPIX3',), [(['spectral', 'rpix'], 'CRPIX3 missing')]),
    (('CRVAL3',), [(['spectral', 'rval'], 'CRVAL3 missing')])])
def test_a_step_or_reference_left_out_is_an_error_at_its_option(
        tmp_path, left_out, expected):
    path = write(tmp_path / 'cube.fits', without(SKY | SPECTRAL, *left_out))
    assert problems(path) == expected
    assert describe_fits(path)[0].coords is None
    # Read as describe says it
    assert raised(path, lambda: Data.from_files(
        path, spectral_axis=2)) \
        == expected


def test_a_step_stated_is_no_error(tmp_path):
    path = write(tmp_path / 'cube.fits', without(SKY | SPECTRAL, 'CDELT1'))
    assert problems(path, stated={'step'}) == []
    path = write(tmp_path / 'other.fits', without(SKY | SPECTRAL, 'CDELT3'))
    assert problems(path, stated={'step'}) == [
        (['spectral', 'step'], 'CDELT3 missing')]
    assert problems(path, stated={'spectral.step'}) == []


def test_a_reference_stated_alone_needs_the_other_of_a_header_without_one(
        tmp_path):
    # The one stated alone takes the other from the header, which
    # cannot without both
    path = write(tmp_path / 'cube.fits', without(SKY | SPECTRAL, 'CRPIX1'))
    assert problems(path, stated={'rpix'}) == [(['rval'], 'CRPIX1 missing')]
    assert problems(path, stated={'rval'}) == [(['rpix'], 'CRPIX1 missing')]
    assert problems(path, stated={'rpix', 'rval'}) == []
    assert describe_fits(path, stated={'rpix', 'rval'})[0].coords is not None


def test_a_dataset_states_its_steps_and_references(tmp_path):
    path = write(tmp_path / 'cube.fits', without(
        SKY | SPECTRAL, 'CRPIX1', 'CRPIX2', 'CDELT3'))
    info = dict(type='pixel_spectra', data=path)
    assert raised(path, lambda: dataset_parser.load(info)) == [
        (['rpix'], 'CRPIX1 missing'), (['rpix'], 'CRPIX2 missing'),
        (['spectral', 'step'], 'CDELT3 missing')]
    dataset = dataset_parser.load(info | dict(
        rpix=[3, 2], rval=[150.0, 2.0], spectral=dict(step=10.0)))
    assert dataset.grid().coords.rpix[:2] == (3, 2)
    assert dataset.grid().coords.step[2] == 10.0


def test_a_cd_matrix_with_cdelt_is_an_error_unless_they_agree(tmp_path):
    # CDELTn of 1, or of CDn_n, agree with the matrix, as CALIFA writes
    # them; another is read by some tools, and left out by FITS
    cd = dict(CD1_1=-1 / 3600, CD2_2=1 / 3600, CD3_3=10.0)
    agreed = without(SKY | SPECTRAL, 'CDELT1', 'CDELT2', 'CDELT3') | cd \
        | dict(CDELT1=1.0, CDELT2=1.0, CDELT3=10.0)
    assert problems(write(tmp_path / 'califa.fits', agreed)) == []
    mixed = agreed | dict(CDELT3=4000.0)
    assert problems(write(tmp_path / 'mixed.fits', mixed)) == [
        (['spectral', 'step'], 'CDELT3 4000 with CD3_3 10')]
    missing = without(agreed, 'CD3_3', 'CDELT3')
    assert problems(write(tmp_path / 'missing.fits', missing)) == [
        (['spectral', 'step'], 'CD3_3 missing')]


def test_axes_of_length_1_are_not_looked_at(tmp_path):
    # E.g. the spectral axis of one pixel left in a moment map
    path = write(
        tmp_path / 'map.fits',
        without(SKY | SPECTRAL, 'CDELT3', 'CRVAL3', 'CRPIX3'), (1, 6, 7))
    assert problems(path) == []


def test_every_independent_problem_is_found_together(tmp_path):
    # Velocities of no convention (VELO-HEL without VELREF), a rest that
    # is not one, a skewed grid on the sky, and a BUNIT that is not a
    # unit: the convention does not hide the others
    header = SKY | SPECTRAL | dict(
        CTYPE3='VELO-HEL', PC1_2=0.5, BUNIT='JY/BEAM')
    path = write(tmp_path / 'cube.fits', header)
    found = problems(path, spectral=SpectralReading(rest='6562.8'))
    assert (['spectral', 'convention'], 'VELREF missing') in found
    assert (['spectral', 'rest'], "rest '6562.8' invalid") in found
    assert (['unit'], "BUNIT 'JY/BEAM' invalid") in found
    assert any('skewed' in message for _, message in found)


# A header as those of LVHIS: velocities without a unit or VELREF, and a
# unit of the values that is not of FITS
LVHIS = without(SKY | SPECTRAL, 'CUNIT1', 'CUNIT2', 'CUNIT3') | dict(
    CTYPE1='RA---NCP', CTYPE2='DEC--NCP', CTYPE3='VELO-HEL', CRVAL3=2e5,
    CDELT3=4000.0, RESTFREQ=1.420405752e9, SPECSYS='BARYCENT',
    BUNIT='JY/BEAM')


@pytest.mark.parametrize('header, expected', [
    (LVHIS | dict(CTYPE1='RA---XXX'), "CTYPE1 'RA---XXX' invalid"),
    (LVHIS | dict(CTYPE2='GLAT-NCP'), "CTYPE2 'GLAT-NCP' mismatched"),
    (without(LVHIS, 'CTYPE1'), "CTYPE2 'DEC--NCP' unpaired"),
    (LVHIS | dict(CUNIT1='DEGREES', CUNIT2='DEGREES'),
     "CUNIT1 'DEGREES' invalid"),
    (LVHIS | dict(CDELT1=0.0), 'CDELT/PC/CD matrix singular')])
def test_the_convention_does_not_hide_the_sky(tmp_path, header, expected):
    found = problems(write(tmp_path / 'cube.fits', header))
    assert (['spectral', 'convention'], 'VELREF missing') in found
    assert any(message.startswith(expected) for _, message in found)


# What no message says: where wcslib failed, or an absolute path
_RAW = re.compile(r'\.c:|line \d|ERROR \d|wcsset|/home')


@pytest.mark.parametrize('header', [
    LVHIS | dict(CTYPE1='RA---XXX'),
    LVHIS | dict(CTYPE2='GLAT-NCP'),
    without(LVHIS, 'CTYPE1'),
    without(LVHIS, 'CTYPE1', 'CTYPE2'),
    without(LVHIS, 'CTYPE3'),
    LVHIS | dict(CTYPE3='VELOCITY'),
    LVHIS | dict(CTYPE3='WAVELENGTH', CUNIT3='Angstroms'),
    LVHIS | dict(CTYPE3='WAVE', CUNIT3='Angstrom'),
    without(LVHIS, 'RESTFREQ') | dict(CTYPE3='FREQ', CUNIT3='Hz'),
    LVHIS | dict(CUNIT1='DEGREES', CUNIT2='DEGREES'),
    LVHIS | dict(CUNIT3='KMS'),
    LVHIS | dict(CDELT1=0.0),
    LVHIS | dict(CDELT3=0.0),
    LVHIS | dict(CD1_1=-1 / 3600, CD2_2=1 / 3600),
    LVHIS | dict(PC1_2=0.3),
    LVHIS | dict(PC3_1=0.1),
    LVHIS | dict(EQUINOX=1950.0, RADESYS='FK4'),
    LVHIS | dict(SPECSYS='HELIO'),
    LVHIS | dict(SPECSYS='LSRK', VELREF=2),
    LVHIS | dict(BMAJ='0.0157'),
    LVHIS | dict(BMAJ=0.0, BMIN=0.0)])
def test_no_problem_is_raw_text_of_wcslib_or_astropy(tmp_path, header):
    path = write(tmp_path / 'cube.fits', header)
    messages = [
        problem.message
        for options in ({}, dict(spectral=SpectralReading(convention='radio')))
        for hdu in describe_fits(path, **options) for problem in hdu.problems]
    assert messages and not [m for m in messages if _RAW.search(m)]


@pytest.mark.parametrize('content, message', [
    (b'', 'empty or truncated'),
    (b'# RA DEC V\n1 2 3\n', 'not FITS'),
    (b'\x89PNG\r\n\x1a\n' + bytes(5000), 'not FITS')])
def test_a_file_that_is_not_fits_is_said_so(tmp_path, content, message):
    path = tmp_path / 'cube.fits'
    path.write_bytes(content)
    with pytest.raises(OSError) as e:
        describe_fits(str(path))
    assert str(e.value) == f"{path}: {message}"


def test_the_data_of_a_truncated_file_are_an_error_of_the_file(tmp_path):
    path = tmp_path / 'cube.fits'
    write(path, SKY | SPECTRAL, (50, 60, 70))
    content = path.read_bytes()
    path.write_bytes(content[:len(content) // 2])
    with pytest.raises(OSError, match="truncated$"):
        read_oriented(str(path))


def test_a_unit_that_is_not_of_fits_is_refused_alike_everywhere(tmp_path):
    # No legacy spelling is read: 'JY/BEAM' is not Jy/beam
    header = SKY | SPECTRAL | dict(BUNIT='JY/BEAM')
    path = write(tmp_path / 'cube.fits', header)
    message = "BUNIT 'JY/BEAM' invalid"
    assert problems(path) == [(['unit'], message)]
    with pytest.raises(InputError, match=f"{message}$") as e:
        read_arrays(path)
    assert e.value.config_path == ['unit']


def test_a_stated_unit_replaces_bunit(tmp_path):
    header = SKY | SPECTRAL | dict(
        BUNIT='JY/BEAM', BMAJ=3 / 3600, BMIN=2 / 3600, BPA=0.0)
    path = write(tmp_path / 'cube.fits', header)
    assert problems(path, unit='Jy/beam') == []
    assert problems(path, unit='Jy/bm') == [(['unit'], "unit 'Jy/bm' invalid")]
    assert str(read_arrays(path, unit='Jy/beam').unit) == 'Jy / beam'
    with pytest.raises(InputError, match="^unit: unit 'Jy/bm' invalid$"):
        read_arrays(path, unit='Jy/bm')
    with pytest.raises(InputError, match="^unit: unit 'Jy/bm' invalid$"):
        read_oriented(path, unit='Jy/bm')
    assert read_oriented(path, unit='Jy/beam')[0].shape == (5, 6, 7)
    # The beam of a unit per beam stated
    path = write(tmp_path / 'nobeam.fits', SKY | SPECTRAL)
    assert describe_fits(path, unit='Jy/beam')[0].problems == (ConfigProblem(
        'error', ['beam'], 'BMAJ, BMIN missing (unit Jy/beam)'),)


def test_prep_reads_at_its_options(tmp_path):
    # The errors of reading are at the options of a dataset that fix
    # them; the prep tasks put them at theirs (velocity, not
    # spectral.convention), which the library did, for any caller
    from gbkfit.tasks.prep import prep_pixel_spectra
    header = SKY | SPECTRAL | dict(CTYPE3='VELO-HEL', BUNIT='JY/BEAM')
    path = write(tmp_path / 'cube.fits', header)
    with pytest.raises(ExceptionGroup) as e:
        FitsArrays.read(path)
    assert [error.config_path for error in e.value.exceptions] == [
        ['spectral', 'convention'], ['unit']]
    with pytest.raises(ExceptionGroup) as e:
        prep_pixel_spectra(
            path, None, None, **dict.fromkeys([
                'roi_spat', 'roi_spec', 'clip_min', 'clip_max',
                'ccl_lcount', 'ccl_pcount', 'ccl_lratio', 'sclip_sigma',
                'nanpad']), minify=False, dtype='float32')
    assert [error.config_path for error in e.value.exceptions] == [
        ['spectral', 'convention'], ['unit']]
    arrays = FitsArrays.read(
        path, spectral=SpectralReading(convention='radio'), unit='Jy/beam')
    assert str(arrays.unit) == 'Jy / beam'
