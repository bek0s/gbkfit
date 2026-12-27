"""
Tests for gbkfit-cli: it runs the tasks of the library with its options,
rejects invalid options, and reports errors in configurations without a
traceback.
"""

import json
import subprocess
import sys

import numpy as np
import pytest
from astropy.io import fits

from gbkfit import outputs


def run_cli(workdir, *args):
    """Run gbkfit-cli with the given arguments in a directory."""
    return subprocess.run(
        [sys.executable, '-m', 'gbkfit_cli', *args],
        cwd=workdir, capture_output=True, text=True)


def write_image(filename):
    """Write an image on the sky."""
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CRVAL1=150.0, CRPIX1=12.5, CDELT1=-1 / 3600,
        CTYPE2='DEC--TAN', CRVAL2=2.0, CRPIX2=10.5, CDELT2=1 / 3600))
    fits.writeto(filename, np.ones((20, 24), np.float32), header)


def test_eval_writes_a_run(tmp_path):
    from gbkfit.config import FORMAT_VERSION
    config = dict(
        version=FORMAT_VERSION,
        driver=dict(type='host'),
        galaxies=[dict(components=[dict(
            type='continuum_thin_disk', loose=False, tilted=False,
            rnodes=list(range(8)), rptraits=dict(type='exponential'))])],
        observations=[dict(type='pixel_brightness', size=[16, 12])],
        params=dict(properties=dict(
            xpos=0, ypos=0, posa=30, incl=45, rpt_a=1, rpt_s=3)))
    (tmp_path / 'config.json').write_text(json.dumps(config))
    result = run_cli(tmp_path, 'eval', 'model', 'config.json')
    assert result.returncode == 0, result.stderr
    run = outputs.open(tmp_path / 'output')
    assert (run.task, run.status) == ('eval', 'complete')
    assert run.product('model').shape == (12, 16)
    # With the extra outputs of the model only if asked for
    assert not run.products('extra')
    result = run_cli(
        tmp_path, 'eval', 'model', 'config.json', '--extra-outputs',
        '--output-dir', 'extras')
    assert result.returncode == 0, result.stderr
    assert outputs.open(tmp_path / 'extras').product(
        'extra', component='component0', name='bdata').shape == (12, 16)


def test_a_bootstrap_writes_no_extra_outputs(tmp_path):
    result = run_cli(
        tmp_path, 'fit', 'later.yaml', '--bootstrap', 'fit',
        '--extra-outputs')
    assert result.returncode == 2
    assert "--extra-outputs does not apply" in result.stderr


def test_prep_writes_to_the_output_directory(tmp_path):
    write_image(tmp_path / 'image.fits')
    result = run_cli(
        tmp_path, 'prep', 'pixel_brightness', '--data-d', 'image.fits',
        '--output-dir', 'prepared')
    assert result.returncode == 0
    assert fits.getdata(tmp_path / 'prepared/prep_image.fits').shape == (
        20, 24)
    assert "output will be stored" in result.stderr


def test_prep_adds_noise_to_data_without_it(tmp_path):
    # Of a seed, the same from run to run; its errors, its dispersion
    write_image(tmp_path / 'image.fits')
    runs = []
    for out in ('a', 'b'):
        result = run_cli(
            tmp_path, 'prep', 'pixel_brightness', '--data-d', 'image.fits',
            '--add-noise', '0.5', '--seed', '3', '--output-dir', out)
        assert result.returncode == 0, result.stderr
        runs.append(fits.getdata(tmp_path / out / 'prep_image.fits'))
    np.testing.assert_array_equal(runs[0], runs[1])
    errors = fits.getdata(tmp_path / 'a' / 'prep_image_error.fits')
    np.testing.assert_allclose(errors[np.isfinite(runs[0])], 0.5)


def test_prep_reads_the_hdu_in_brackets(tmp_path):
    # E.g. the errors of a MUSE cube, in its HDU STAT
    write_image(tmp_path / 'image.fits')
    with fits.open(tmp_path / 'image.fits', mode='append') as hdus:
        hdus.append(fits.ImageHDU(
            np.full((20, 24), 2, np.float32), hdus[0].header, name='STAT'))
    result = run_cli(
        tmp_path, 'prep', 'pixel_brightness', '--data-d', 'image.fits[0]',
        '--data-e', 'image.fits[STAT]', '--output-dir', 'prepared')
    assert result.returncode == 0, result.stderr
    error = fits.getdata(tmp_path / 'prepared/prep_image_0_error.fits')
    assert np.all(error == 2)


def test_prep_reads_the_plane_in_brackets(tmp_path):
    # E.g. one of the lines of the MAPS of MaNGA
    write_image(tmp_path / 'image.fits')
    planes = np.stack([np.full((20, 24), n, np.float32) for n in range(3)])
    fits.append(tmp_path / 'image.fits', planes, fits.Header(
        dict(EXTNAME='VEL')))
    result = run_cli(
        tmp_path, 'prep', 'pixel_brightness', '--data-d', 'image.fits[VEL,2]',
        '--output-dir', 'prepared')
    assert result.returncode == 0, result.stderr
    data = fits.getdata(tmp_path / 'prepared/prep_image_VEL_2.fits')
    assert np.all(data == 2)


def test_prep_takes_the_moments_of_a_table_of_kinematics(tmp_path):
    # A series without h3 and h4 is a Gaussian: its V and sigma
    from astropy.table import Table
    Table(dict(V=[10.0], S=[120.0], H3=[0.0], H4=[0.0])).write(
        tmp_path / 'kinematics.ecsv')
    result = run_cli(
        tmp_path, 'prep', 'gauss_hermite_moments', 'kinematics.ecsv',
        '--columns', 'V', 'S', 'H3', 'H4', '--output-dir', 'prepared')
    assert result.returncode == 0
    table = Table.read(tmp_path / 'prepared/prep_kinematics.ecsv')
    assert (table['mean'][0], table['dispersion'][0]) == (10, 120)


@pytest.mark.parametrize('args, message', [
    # One value for each moment order, also when the orders come last
    (['pixel_moments', '--data-d', 'image.fits', '--nanpad', '1', '0', '1'],
     "invalid length"),
    (['pixel_brightness', '--data-d', 'image.fits', '--ccl-lratio', 'nan'],
     "must be a number"),
    (['region_moments', '--bins', 'image.fits', '--data-d', 'image.fits',
      '--minify', '0'], "unrecognized arguments: --minify")])
def test_invalid_arguments_are_rejected(tmp_path, args, message):
    write_image(tmp_path / 'image.fits')
    result = run_cli(tmp_path, 'prep', *args)
    assert result.returncode != 0 and message in result.stderr


def test_configuration_errors_are_reported_without_a_traceback(tmp_path):
    result = run_cli(
        tmp_path, 'prep', 'pixel_spectra', '--data-d', 'cube.fits',
        '--data-e', 'errors.fits', '--noise-error')
    assert result.returncode == 1
    assert "error: the errors come from one of" in result.stderr
    assert 'Traceback' not in result.stderr


def test_project_create_makes_a_project_once(tmp_path):
    result = run_cli(tmp_path, 'project', 'create', 'study')
    assert result.returncode == 0
    assert (tmp_path / 'study' / 'gbkfit-project.yaml').is_file()
    assert (tmp_path / 'study' / 'galaxies').is_dir()
    result = run_cli(tmp_path, 'project', 'create', 'study')
    assert result.returncode == 1
    assert "error: study is a project already" in result.stderr
    assert 'Traceback' not in result.stderr


def bad_header(**cards):
    """
    A header of the sky without CRPIX1, of a BUNIT that is not a unit
    (as LVHIS writes it), and of the cards given.
    """
    return fits.Header(dict(
        CTYPE1='RA---TAN', CRVAL1=150.0, CDELT1=-1 / 3600, CUNIT1='deg',
        CTYPE2='DEC--TAN', CRVAL2=2.0, CRPIX2=10.5, CDELT2=1 / 3600,
        CUNIT2='deg', BUNIT='JY/BEAM', **cards))


def errors(result):
    """The lines of the errors of a run."""
    return [
        line[line.index('error: '):] for line in result.stderr.splitlines()
        if 'error: ' in line]


def test_a_bad_header_is_reported_one_line_per_problem(tmp_path):
    # Each at the option of prep that fixes it, without a traceback
    fits.writeto(
        tmp_path / 'cube.fits', np.ones((3, 20, 24), np.float32),
        bad_header(CTYPE3='VELO-HEL', CRVAL3=0.0, CRPIX3=1, CDELT3=1e4,
                   CUNIT3='m/s'))
    result = run_cli(
        tmp_path, 'prep', 'pixel_spectra', '--data-d', 'cube.fits')
    assert result.returncode == 1 and 'Traceback' not in result.stderr
    assert errors(result) == [
        "error: spectral.convention: cube.fits: VELREF missing",
        "error: rpix: cube.fits: CRPIX1 missing",
        "error: unit: cube.fits: BUNIT 'JY/BEAM' invalid"]
    # A unit stated replaces BUNIT
    result = run_cli(
        tmp_path, 'prep', 'pixel_spectra', '--data-d', 'cube.fits',
        '--spectral-convention', 'radio', '--unit', 'Jy/beam')
    assert errors(result) == ["error: rpix: cube.fits: CRPIX1 missing"]


def test_prep_reads_a_spectral_axis_as_stated(tmp_path):
    # An axis of a type FITS does not define (CALIFA's WAVELENGTH), of a
    # unit that is not one: refused until both are stated
    fits.writeto(
        tmp_path / 'cube.fits', np.ones((3, 20, 24), np.float32),
        bad_header(CRPIX1=12.5, CTYPE3='WAVELENGTH', CRVAL3=6560.0,
                   CRPIX3=1, CDELT3=2.0, CUNIT3='ANGSTROMS'))
    prep = (
        'prep', 'pixel_spectra', '--data-d', 'cube.fits',
        '--unit', 'Jy/beam')
    assert errors(run_cli(tmp_path, *prep)) == [
        "error: spectral.kind: cube.fits: CTYPE3 'WAVELENGTH' not FITS"]
    assert errors(run_cli(
        tmp_path, *prep, '--spectral-kind', 'air_wavelength')) == [
        "error: spectral.unit: cube.fits: CUNIT3 'ANGSTROMS' invalid"]
    # Then velocities of the rest given, of wavelengths in air
    result = run_cli(
        tmp_path, *prep, '--spectral-kind', 'air_wavelength',
        '--spectral-unit', 'Angstrom', '--spectral-rest', '6562.8 Angstrom',
        '--output-dir', 'out')
    assert result.returncode == 0, result.stderr
    header = fits.getheader(tmp_path / 'out/prep_cube.fits')
    assert (header['CTYPE3'], header['AIRORVAC']) == ('VOPT', 'air')


def test_a_bad_header_of_a_configuration_is_reported_at_its_options(
        tmp_path):
    from gbkfit.config import FORMAT_VERSION
    fits.writeto(
        tmp_path / 'image.fits', np.ones((20, 24), np.float32), bad_header())
    config = dict(
        version=FORMAT_VERSION,
        driver=dict(type='host'),
        galaxies=[dict(components=[dict(
            type='continuum_thin_disk', loose=False, tilted=False,
            rnodes=list(range(8)), rptraits=dict(type='exponential'))])],
        observations=[dict(type='pixel_brightness')],
        datasets=[dict(type='pixel_brightness', data='image.fits')],
        params=dict(properties=dict(
            xpos=0, ypos=0, posa=30, incl=45, rpt_a=1, rpt_s=3)))
    (tmp_path / 'config.json').write_text(json.dumps(config))
    result = run_cli(tmp_path, 'eval', 'model', 'config.json')
    assert result.returncode == 1 and 'Traceback' not in result.stderr
    image = str(tmp_path / 'image.fits')
    assert errors(result) == [
        f"error: datasets[0].rpix: {image}: CRPIX1 missing",
        f"error: datasets[0].unit: {image}: BUNIT 'JY/BEAM' invalid"]
