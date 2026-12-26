"""
Tests for the checks of the files of a dataset from their headers alone
(see check_files), and for the paths of the same errors as the files are
read.
"""

import numpy as np
import pytest
from astropy.io import fits

from gbkfit.config import ConfigProblem
from gbkfit.dataset import check_files, dataset_parser


SKY = dict(
    CTYPE1='RA---TAN', CUNIT1='deg', CDELT1=-1 / 3600, CRPIX1=3,
    CRVAL1=10.0, CTYPE2='DEC--TAN', CUNIT2='deg', CDELT2=1 / 3600,
    CRPIX2=2, CRVAL2=20.0)


def write(tmp_path, name, shape, header=None):
    path = tmp_path / f'{name}.fits'
    fits.writeto(path, np.ones(shape, np.float32), fits.Header(header or {}))
    return str(path)


def test_the_files_of_a_flux_map_are_on_the_pixels_of_its_data(tmp_path):
    # Each file that is not: its own problem, at its option
    config = dict(
        type='pixel_brightness', data=write(tmp_path, 'data', (4, 5)),
        error=write(tmp_path, 'error', (5, 6)),
        mask=write(tmp_path, 'mask', (4, 5)),
        footprint=write(tmp_path, 'footprint', (2, 2)))
    assert check_files(config) == (
        ConfigProblem(
            'error', ['error'], 'errors 6×5 · must match the data, 5×4'),
        ConfigProblem(
            'error', ['footprint'],
            'footprint 2×2 · must match the data, 5×4'))


def test_the_data_have_the_axes_of_their_type(tmp_path):
    config = dict(
        type='pixel_brightness', data=write(tmp_path, 'cube', (3, 4, 5)))
    assert check_files(config) == (
        ConfigProblem('error', ['data'], 'data of 3 axes · needs 2'),)


def test_maps_of_moments_are_on_the_pixels_of_the_first(tmp_path):
    # By their shape, and by their world coordinates; and the files of
    # each on the pixels of its own data
    config = dict(
        type='pixel_moments',
        moment0=dict(data=write(tmp_path, 'm0', (4, 5), SKY)),
        moment1=dict(data=write(tmp_path, 'm1', (5, 6), SKY)),
        moment2=dict(
            data=write(tmp_path, 'm2', (4, 5), SKY | dict(CRPIX1=3.5)),
            error=write(tmp_path, 'e2', (4, 4))))
    assert check_files(config) == (
        ConfigProblem(
            'error', ['moment1', 'data'],
            'map 6×5 · must match that of moment 0, 5×4'),
        ConfigProblem(
            'error', ['moment2', 'error'],
            'errors 4×4 · must match the data, 5×4'),
        ConfigProblem(
            'error', ['moment2', 'data'],
            'map off the pixels of that of moment 0 (by their world '
            'coordinates)'))


def test_errors_on_other_pixels_of_the_sky_are_found(tmp_path):
    # By their own world coordinates, as they are read
    config = dict(
        type='pixel_brightness', data=write(tmp_path, 'data', (4, 5), SKY),
        error=write(tmp_path, 'error', (4, 5), SKY | dict(CRVAL1=10.1)))
    assert check_files(config) == (ConfigProblem(
        'error', ['error'],
        'errors off the pixels of the data (by their world coordinates)'),)


def test_the_footprint_of_a_cube_can_be_of_its_sky(tmp_path):
    cube = SKY | dict(
        CTYPE3='VRAD', CUNIT3='km/s', CDELT3=10.0, CRPIX3=1, CRVAL3=0.0,
        SPECSYS='BARYCENT')
    config = dict(
        type='pixel_spectra', data=write(tmp_path, 'cube', (6, 4, 5), cube),
        footprint=write(tmp_path, 'sky', (4, 5), SKY))
    assert check_files(config) == ()


@pytest.mark.parametrize('unit, kind, path, message', [
    ('(km/s)^{-2}', 'inverse_variance', ['moment1', 'unit'],
     "errors in '(km/s)^{-2}', not a unit · give that of the data"),
    ('km/s', 'variance', ['moment1', 'error_kind'],
     "errors in 'km s-1' · the unit of 'sigma', not of 'variance'"),
    ('Jy', 'sigma', ['moment1', 'error'],
     "errors in 'Jy' · the data are in 'km s-1'")])
def test_the_errors_are_in_the_unit_of_their_kind(
        tmp_path, unit, kind, path, message):
    # As the files are read; and errors in no unit are in that of the
    # data once it is given
    config = dict(type='pixel_moments', moment1=dict(
        data=write(tmp_path, 'm1', (4, 5), dict(BUNIT='km/s')),
        error=write(tmp_path, 'e1', (4, 5), dict(BUNIT=unit)),
        error_kind=kind))
    assert check_files(config) == (ConfigProblem('error', path, message),)
    with pytest.raises(ValueError, match="errors in '") as error:
        dataset_parser.load(config)
    assert error.value.config_path == path
    if path[-1] == 'unit':
        config['moment1']['unit'] = 'km/s'
        assert check_files(config) == ()
        dataset_parser.load(config)


def test_the_unit_of_a_moment_is_checked(tmp_path):
    # Of the header, or given
    data = write(tmp_path, 'm1', (4, 5), dict(BUNIT='Jy'))
    config = dict(type='pixel_moments', moment1=dict(data=data))
    assert check_files(config) == (ConfigProblem(
        'error', ['moment1', 'unit'],
        "'Jy' · moment 1 is in a unit of velocity (e.g. 'km s-1')"),)
    config['moment1']['unit'] = 'm/s'
    assert check_files(config) == ()


def test_files_that_cannot_be_read_are_not_problems_of_the_check(tmp_path):
    # They are of the files themselves: see describe_fits
    config = dict(
        type='pixel_brightness', data=write(tmp_path, 'data', (4, 5)),
        error=str(tmp_path / 'none.fits'))
    assert check_files(config) == ()
    assert check_files(dict(
        type='pixel_brightness', data=str(tmp_path / 'none.fits'))) == ()


def test_a_type_without_a_check_of_its_files_has_none():
    # Its files are checked as they are read; the configuration itself
    # is checked
    assert check_files(dict(
        type='profile', file='none.ecsv',
        radius=dict(column='r', unit='kpc'))) == ()
    assert [(p.path, p.message) for p in check_files(dict(
        type='profile', file='none.ecsv'))] == [
        (['radius'], "required; give it")]


def test_the_errors_of_reading_the_files_are_at_their_options(tmp_path):
    # As the check finds them
    config = dict(
        type='pixel_moments',
        moment0=dict(data=write(tmp_path, 'm0', (4, 5))),
        moment1=dict(
            data=write(tmp_path, 'm1', (4, 5)),
            mask=write(tmp_path, 'mask', (5, 5))))
    with pytest.raises(ValueError, match="mask 5×5 · must match") as error:
        dataset_parser.load(config)
    assert error.value.config_path == ['moment1', 'mask']


def test_the_shapes_are_checked_before_the_velocities_are_stated(tmp_path):
    # They do not depend on how the velocities of the data are read: of
    # a cube of MIRIAD without VELREF, the shapes of its errors and its
    # footprint are checked, from the types of the axes; their world
    # coordinates are once the convention of the data is stated; that it
    # is not stated is a problem of the data, not of the check
    cube = SKY | dict(
        CTYPE3='VELO-HEL', CRVAL3=1e6, CDELT3=1e4, CRPIX3=1, CUNIT3='m/s')
    config = dict(
        type='pixel_spectra', data=write(tmp_path, 'cube', (6, 4, 5), cube),
        error=write(tmp_path, 'error', (6, 4, 4), cube),
        footprint=write(tmp_path, 'sky', (3, 5), SKY))
    assert check_files(config) == (
        ConfigProblem(
            'error', ['error'], 'errors 4×4×6 · must match the data, 5×4×6'),
        ConfigProblem(
            'error', ['footprint'], 'footprint 5×3 · must match the data, 5×4'))
    shifted = cube | dict(CRVAL1=10.1)
    fixed = config | dict(
        error=write(tmp_path, 'shifted', (6, 4, 5), shifted),
        footprint=write(tmp_path, 'sky-of-the-cube', (4, 5), SKY))
    assert check_files(fixed) == ()
    assert check_files(fixed | dict(spectral=dict(convention='radio'))) == (
        ConfigProblem(
            'error', ['error'],
            'errors off the pixels of the data (by their world '
            'coordinates)'),)


def test_the_shape_of_an_array_in_the_model_needs_nothing_stated():
    # The axes of a cube of MIRIAD without VELREF, in the order of the
    # model: the sky first, whatever the order of the file
    from gbkfit.io import model_shape
    header = fits.Header(SKY | dict(
        CTYPE3='VELO-HEL', CRVAL3=1e6, CDELT3=1e4, CRPIX3=1, CUNIT3='m/s'))
    assert model_shape('cube', header, (6, 4, 5)) == (6, 4, 5)
    swapped = fits.Header(dict(
        CTYPE1='VELO-HEL', CRVAL1=1e6, CDELT1=1e4, CRPIX1=1, CUNIT1='m/s',
        CTYPE2='RA---TAN', CUNIT2='deg', CDELT2=-1 / 3600, CRPIX2=3,
        CRVAL2=10.0, CTYPE3='DEC--TAN', CUNIT3='deg', CDELT3=1 / 3600,
        CRPIX3=2, CRVAL3=20.0))
    assert model_shape('cube', swapped, (4, 5, 6)) == (6, 4, 5)
    assert model_shape('map', fits.Header(), (1, 4, 5)) == (4, 5)


SLIT = dict(
    CTYPE1='OFFSET', CUNIT1='arcsec', CDELT1=1.0, CRPIX1=1, CRVAL1=0.0,
    CTYPE2='VRAD', CUNIT2='km/s', CDELT2=10.0, CRPIX2=1, CRVAL2=0.0,
    SPECSYS='BARYCENT')


@pytest.mark.parametrize('kind, header', [
    ('slit_spectra', SLIT), ('slitless_spectra', None)])
def test_the_files_of_every_grid_of_one_item_are_checked(
        tmp_path, kind, header):
    config = dict(
        type=kind, data=write(tmp_path, 'data', (3, 5), header),
        mask=write(tmp_path, 'mask', (3, 6), header))
    assert check_files(config) == (
        ConfigProblem(
            'error', ['mask'], 'mask 6×3 · must match the data, 5×3'),)


def test_the_files_of_region_spectra_are_of_their_regions(tmp_path):
    # One spectrum for each region, of the channels of their valid
    # pixels, from the headers alone
    spectra = dict(
        CTYPE2='VRAD', CUNIT2='km/s', CDELT2=10.0, CRPIX2=1, CRVAL2=0.0,
        SPECSYS='BARYCENT')
    fits.writeto(tmp_path / 'bins.fits', np.array([[0, 1], [1, 2]]))
    write(tmp_path, 'valid', (4, 2, 2))
    config = dict(
        type='region_spectra', data=write(tmp_path, 'data', (6, 2), spectra),
        regions=dict(type='bins', file=str(tmp_path / 'bins.fits')))
    assert check_files(config) == (
        ConfigProblem('error', ['regions'], '3 regions · the spectra are of 2'),)
    config |= dict(
        data=write(tmp_path, 'data3', (6, 3), spectra),
        regions=config['regions'] | dict(valid=str(tmp_path / 'valid.fits')))
    assert check_files(config) == (
        ConfigProblem(
            'error', ['regions', 'valid'],
            'valid pixels of 4 channels · the spectra have 6'),)


def test_the_files_of_region_moments_are_of_their_regions(tmp_path):
    regions = dict(
        type='apertures', apertures=[
            dict(type='circle', x=0, y=0, radius=1),
            dict(type='circle', x=2, y=0, radius=1)])
    config = dict(
        type='region_moments', regions=regions,
        moment1=dict(data=write(tmp_path, 'm1', (3,))))
    assert check_files(config) == (
        ConfigProblem('error', ['regions'], '2 regions · the moments have 3 '
                      'values'),)


def test_the_size_of_the_spectral_axis_is_given_by_the_data(tmp_path):
    config = dict(
        type='pixel_spectra', data=write(tmp_path, 'cube', (6, 4, 5)),
        spectral=dict(size=6))
    assert [(p.path, p.message) for p in check_files(config)] == [
        (['spectral', 'size'], "given by the data; remove it")]



def test_a_file_that_is_missing_is_at_its_option(tmp_path):
    # The file of the data was at the dataset as a whole, with the
    # "[Errno 2]" of the system
    from gbkfit.config import user_problems
    missing = str(tmp_path / 'missing.fits')
    for config, path in [
            (dict(type='pixel_brightness', data=missing), ['data']),
            (dict(type='pixel_brightness',
                  data=write(tmp_path, 'data', (4, 5)), error=missing),
             ['error'])]:
        with pytest.raises(OSError) as caught:
            dataset_parser.load(config)
        assert user_problems(caught.value) == [ConfigProblem(
            'error', path, f'{missing}: no such file or directory')]
