"""
Tests for the reading of data with their errors and mask.
"""

import astropy.units
import astropy.wcs
import numpy as np
import pytest
from astropy.io import fits

from gbkfit.config import ConfigError
from gbkfit.io import (
    SpectralReading, coords_from_header, describe_fits, read_arrays,
    read_data, read_footprint, read_oriented, spectral_points)


# A cube of 5 channels of radio velocities that decrease along the file,
# from 1000 to 960 km/s
CUBE = {
    'CTYPE1': 'RA---TAN', 'CRVAL1': 150.0, 'CRPIX1': 3.0,
    'CDELT1': -1 / 3600, 'CUNIT1': 'deg',
    'CTYPE2': 'DEC--TAN', 'CRVAL2': 2.0, 'CRPIX2': 2.0,
    'CDELT2': 1 / 3600, 'CUNIT2': 'deg',
    'CTYPE3': 'VRAD', 'CRVAL3': 1000.0, 'CRPIX3': 1.0,
    'CDELT3': -10.0, 'CUNIT3': 'km/s', 'BUNIT': 'Jy/beam'}
SHAPE = (5, 3, 4)


def write(filename, data, header=None):
    fits.writeto(
        filename, np.asarray(data, np.float32), fits.Header(header or {}))


@pytest.mark.parametrize('kind, values, unit', [
    ('sigma', 2.0, None),
    ('variance', 4.0, None),
    ('inverse_variance', 0.25, None),
    ('sigma', 2000.0, 'mJy/beam'),
    ('variance', 4e6, 'mJy2 / beam2')])
def test_errors_of_each_kind_become_standard_deviations(
        tmp_path, kind, values, unit):
    # In the unit of the data, whatever theirs
    write(tmp_path / 'data.fits', np.ones(SHAPE), CUBE)
    write(tmp_path / 'error.fits', np.full(SHAPE, values),
          {} if unit is None else dict(BUNIT=unit))
    arrays = read_arrays(
        str(tmp_path / 'data.fits'), str(tmp_path / 'error.fits'),
        error_kind=kind)
    np.testing.assert_allclose(arrays.error, 2.0, rtol=1e-6)


def test_errors_in_the_unit_of_another_kind_are_an_error(tmp_path):
    write(tmp_path / 'data.fits', np.ones(SHAPE), CUBE)
    write(tmp_path / 'error.fits', np.full(SHAPE, 4.0),
          dict(BUNIT='Jy2 / beam2'))
    with pytest.raises(ValueError, match="the unit of 'variance', not of"):
        read_arrays(
            str(tmp_path / 'data.fits'), str(tmp_path / 'error.fits'))


def test_inverse_variances_of_zero_are_values_without_data(tmp_path):
    write(tmp_path / 'data.fits', np.ones(SHAPE), CUBE)
    inverse = np.full(SHAPE, 4.0)
    inverse[0, 0, 0] = 0
    write(tmp_path / 'error.fits', inverse)
    arrays = read_arrays(
        str(tmp_path / 'data.fits'), str(tmp_path / 'error.fits'),
        error_kind='inverse_variance')
    assert arrays.mask.sum() == arrays.mask.size - 1
    assert np.isnan(arrays.data[-1, 0, 0])


@pytest.mark.parametrize('kind, marks, valid', [
    ('valid', [1, 0], [True, False]),
    ('invalid', [1, 0], [False, True]),
    ('invalid', [4, 0], [False, True])])
def test_a_mask_marks_the_valid_or_the_invalid_values(
        tmp_path, kind, marks, valid):
    # e.g. a mask of SoFiA (nonzero: valid), or of bad pixels or of bits
    # of flags (nonzero: invalid; CALIFA's BADPIX, the masks of MaNGA)
    write(tmp_path / 'data.fits', np.ones(SHAPE), CUBE)
    mask = np.full(SHAPE, marks[1])
    mask[0, 0, 0] = marks[0]
    write(tmp_path / 'mask.fits', mask)
    arrays = read_arrays(
        str(tmp_path / 'data.fits'), mask=str(tmp_path / 'mask.fits'),
        mask_kind=kind)
    # The first channel of the file is the last of the model
    assert bool(arrays.mask[-1, 0, 0]) == valid[0]
    assert bool(arrays.mask[0, 0, 0]) == valid[1]
    assert np.isnan(arrays.data[-1, 0, 0]) != valid[0]


def test_errors_follow_their_own_world_coordinates(tmp_path):
    # The data decrease in velocity along their file, the errors (each
    # the velocity of its channel) increase along theirs: both read in
    # increasing velocity, each channel keeps its error; without world
    # coordinates, the errors follow the axes of the file of the data
    velocities = 1000 - 10 * np.arange(SHAPE[0])
    write(tmp_path / 'data.fits',
          np.broadcast_to(velocities[:, None, None], SHAPE), CUBE)
    write(tmp_path / 'error.fits',
          np.broadcast_to(velocities[::-1, None, None], SHAPE),
          CUBE | dict(CRVAL3=960.0, CDELT3=10.0))
    write(tmp_path / 'plain.fits',
          np.broadcast_to(velocities[:, None, None], SHAPE))
    for error in ('error.fits', 'plain.fits'):
        arrays = read_arrays(
            str(tmp_path / 'data.fits'), str(tmp_path / error))
        np.testing.assert_array_equal(arrays.data[:, 0, 0], velocities[::-1])
        np.testing.assert_array_equal(arrays.error, arrays.data)


def test_a_footprint_follows_the_data(tmp_path):
    # Without world coordinates, in the axes of the file of the data,
    # whose velocities decrease along it: read in increasing velocity,
    # as the data (here observed in the first channel of the file only)
    write(tmp_path / 'data.fits', np.ones(SHAPE), CUBE)
    footprint = np.zeros(SHAPE)
    footprint[0] = 1
    write(tmp_path / 'footprint.fits', footprint)
    read = read_footprint(
        str(tmp_path / 'footprint.fits'), str(tmp_path / 'data.fits'))
    np.testing.assert_array_equal(read, footprint[::-1])


def test_a_footprint_is_inside_where_it_is_finite_and_not_0(tmp_path):
    # E.g. the number of fibres on each pixel; NaN where none
    write(tmp_path / 'data.fits', np.ones((3, 4)))
    write(tmp_path / 'fibres.fits', [[0] * 4, [0.5, 1, 2, 9], [np.nan] * 4])
    read = read_footprint(
        str(tmp_path / 'fibres.fits'), str(tmp_path / 'data.fits'))
    np.testing.assert_array_equal(read, [[0] * 4, [1] * 4, [0] * 4])


def test_the_footprint_of_a_cube_can_be_of_its_sky(tmp_path):
    # Of every channel: as that of the cube of it in each, on the
    # pixels of the data
    write(tmp_path / 'data.fits', np.ones(SHAPE), CUBE)
    sky = np.zeros(SHAPE[1:])
    sky[0, :2] = 1
    write(tmp_path / 'sky.fits', sky)
    write(tmp_path / 'cube.fits', np.broadcast_to(sky, SHAPE))
    data = str(tmp_path / 'data.fits')
    of_sky = read_footprint(str(tmp_path / 'sky.fits'), data)
    of_cube = read_footprint(str(tmp_path / 'cube.fits'), data)
    assert of_sky.shape == SHAPE[1:]
    np.testing.assert_array_equal(np.broadcast_to(of_sky, SHAPE), of_cube)


def test_a_footprint_of_another_shape_is_an_error(tmp_path):
    write(tmp_path / 'data.fits', np.ones(SHAPE), CUBE)
    write(tmp_path / 'footprint.fits', np.ones((2, 2, 2, 2)))
    with pytest.raises(
            ValueError,
            match=r"footprint 2×2×2×2 · must match the data, 4×3×5 or 4×3"):
        read_footprint(
            str(tmp_path / 'footprint.fits'), str(tmp_path / 'data.fits'))


def test_errors_on_other_pixels_are_an_error(tmp_path):
    write(tmp_path / 'data.fits', np.ones(SHAPE), CUBE)
    write(tmp_path / 'error.fits', np.ones(SHAPE), CUBE | dict(CRVAL3=990.0))
    with pytest.raises(ValueError, match="pixels"):
        read_arrays(
            str(tmp_path / 'data.fits'), str(tmp_path / 'error.fits'))


def test_the_beams_of_the_channels_follow_them(tmp_path):
    # A cube of CASA with a beam for each channel (its table BEAMS, and
    # no BMAJ), whose velocities decrease along the file: read with its
    # channels reversed, its beams are in the order of its channels, as
    # a dataset, and for the fluxes of its pixels (of 1 arcsec^2, over
    # the area of the beam of their channel); it is described
    from gbkfit.dataset import Data
    from gbkfit.prep import FitsArrays, pixel_fluxes
    bmaj = np.array([10.0, 11, 12, 13, 14])
    beams = fits.BinTableHDU.from_columns([
        fits.Column(name='BMAJ', format='E', unit='arcsec', array=bmaj),
        fits.Column(name='BMIN', format='E', unit='arcsec', array=[5] * 5),
        fits.Column(name='BPA', format='E', unit='deg', array=[0] * 5),
        fits.Column(name='CHAN', format='J', array=range(5)),
        fits.Column(name='POL', format='J', array=[0] * 5)], name='BEAMS')
    path = str(tmp_path / 'cube.fits')
    fits.HDUList([
        fits.PrimaryHDU(
            (np.arange(5.0)[:, None, None] * np.ones(SHAPE)).astype(
                np.float32), fits.Header(CUBE | dict(CASAMBM=True))),
        beams]).writeto(path)
    arrays = read_arrays(path)
    np.testing.assert_array_equal(arrays.data[:, 0, 0], [4, 3, 2, 1, 0])
    np.testing.assert_allclose(arrays.beam.bmaj, bmaj[::-1])
    np.testing.assert_allclose(
        arrays.beam.spectral.to_value('km/s'), [960, 970, 980, 990, 1000])
    data, _ = Data.from_files(path)
    np.testing.assert_allclose(data.beam().bmaj, bmaj[::-1])
    cube = FitsArrays.read(path).crop(
        (slice(1, 4), slice(None), slice(None)))
    np.testing.assert_allclose(cube.beam.bmaj, [13, 12, 11])
    factors, _ = pixel_fluxes(cube.header, cube.unit, cube.beam, path)
    np.testing.assert_allclose(
        factors, 1 / (np.pi / (4 * np.log(2)) * np.array([13, 12, 11]) * 5),
        rtol=1e-6)
    assert describe_fits(path)[0].beam is not None


def test_the_beams_follow_the_channels_past_an_axis_of_stokes(tmp_path):
    # The axes of a cube of CASA: RA, Dec, Stokes (of 1) and increasing
    # frequency, whose radio velocities of a rest decrease, so its
    # channels are reversed; the spectral axis is the third of the
    # model, the fourth of the file
    header = fits.Header(dict(
        CTYPE1='RA---SIN', CRVAL1=10.0, CDELT1=-1 / 3600, CRPIX1=3.0,
        CUNIT1='deg', CTYPE2='DEC--SIN', CRVAL2=-30.0, CDELT2=1 / 3600,
        CRPIX2=3.0, CUNIT2='deg', CTYPE3='STOKES', CRVAL3=1.0, CDELT3=1.0,
        CRPIX3=1.0, CTYPE4='FREQ', CRVAL4=1.42e9, CDELT4=1e5, CRPIX4=1.0,
        CUNIT4='Hz', SPECSYS='LSRK'))
    values = np.arange(4.0)[:, None, None, None] * np.ones((4, 1, 5, 6))
    beams = fits.BinTableHDU.from_columns([
        fits.Column(name='BMAJ', format='E', unit='arcsec',
                    array=[1, 2, 3, 4]),
        fits.Column(name='BMIN', format='E', unit='arcsec', array=[1] * 4),
        fits.Column(name='BPA', format='E', unit='deg', array=[0] * 4),
        fits.Column(name='CHAN', format='J', array=range(4)),
        fits.Column(name='POL', format='J', array=[0] * 4)], name='BEAMS')
    path = str(tmp_path / 'cube.fits')
    fits.HDUList([
        fits.PrimaryHDU(values.astype(np.float32), header), beams
    ]).writeto(path)
    arrays = read_arrays(
        path, spectral=SpectralReading(rest='1.420405752 GHz'))
    np.testing.assert_array_equal(arrays.data[:, 0, 0], [3, 2, 1, 0])
    np.testing.assert_allclose(arrays.beam.bmaj, [4, 3, 2, 1])


def test_a_bunit_that_is_not_a_unit_is_an_error_unless_a_unit_is_given(
        tmp_path):
    # The errors are then in the unit given, as without BUNIT
    for name in ('data', 'error'):
        write(tmp_path / f'{name}.fits', np.ones(SHAPE),
              CUBE | dict(BUNIT='Jy/bm'))
    data, error = str(tmp_path / 'data.fits'), str(tmp_path / 'error.fits')
    with pytest.raises(ValueError, match="BUNIT 'Jy/bm' invalid$"):
        read_arrays(data)
    arrays = read_arrays(data, error, unit='Jy/beam')
    assert arrays.unit == astropy.units.Jy / astropy.units.beam
    np.testing.assert_allclose(arrays.error, 1)


def test_world_axes_beyond_the_array_are_flat(tmp_path):
    # A moment map written with the header of its cube (astropy keeps
    # its spectral axis) reads as a map
    filename = str(tmp_path / 'moment.fits')
    write(filename, np.ones(SHAPE[1:]), CUBE | dict(BMAJ=1e-3, BMIN=1e-3))
    data, coords = read_data(filename)
    assert data.shape == SHAPE[1:] and len(coords.step) == 2
    assert read_oriented(filename)[0].shape == SHAPE[1:]
    description, = describe_fits(filename)
    assert description.problems == ()


def test_an_array_to_look_at_reads_its_spectral_axis_as_given(tmp_path):
    # Frequencies that rise along the file: as they are without a rest;
    # of a rest, radio velocities, reversed to increase as read_data
    # reverses them, and the values with them
    rest = 1420.405752e6
    filename = str(tmp_path / 'frequencies.fits')
    header = CUBE | dict(
        CTYPE3='FREQ', CRVAL3=rest, CRPIX3=3.0, CDELT3=1e5, CUNIT3='Hz')
    write(filename, np.arange(5.0)[:, None, None] * np.ones(SHAPE), header)
    values, wcs = read_oriented(filename)
    np.testing.assert_allclose(
        spectral_points(wcs, 5).to_value('Hz'), rest + 1e5 * np.arange(-2, 3))
    assert values[:, 0, 0].tolist() == [0, 1, 2, 3, 4]
    values, wcs = read_oriented(
        filename, spectral=SpectralReading(rest=f'{rest} Hz'))
    width = 299792.458 * 1e5 / rest
    np.testing.assert_allclose(
        spectral_points(wcs, 5).to_value('km/s'), width * np.arange(-2, 3),
        rtol=1e-6)
    assert values[:, 0, 0].tolist() == [4, 3, 2, 1, 0]
    # Velocities in km/s without a unit in the header: in m/s (SI) as
    # FITS reads them, or in the unit given
    filename = str(tmp_path / 'no-unit.fits')
    write(filename, np.ones(SHAPE), {
        key: value for key, value in CUBE.items() if key != 'CUNIT3'})
    _, wcs = read_oriented(filename)
    np.testing.assert_allclose(
        spectral_points(wcs, 5).to_value('km/s'), [0.96, 0.97, 0.98, 0.99, 1])
    _, wcs = read_oriented(filename, spectral=SpectralReading(unit='km/s'))
    np.testing.assert_allclose(
        spectral_points(wcs, 5).to_value('km/s'), [960, 970, 980, 990, 1000])
    with pytest.raises(ValueError, match='Jy'):
        read_oriented(filename, spectral=SpectralReading(unit='Jy'))
    # A unit given of another kind than the axis: refused, at its
    # option
    with pytest.raises(ValueError, match="not of VRAD") as caught:
        read_oriented(filename, spectral=SpectralReading(unit='Angstrom'))
    assert caught.value.config_path == ['spectral', 'unit']
    # An axis of a type FITS does not define: not spectral, unless its
    # type is given (unlike read_data, which refuses it without one)
    filename = str(tmp_path / 'wavelengths.fits')
    write(filename, np.ones(SHAPE), CUBE | dict(
        CTYPE3='WAVELENGTH', CRVAL3=6563.0, CDELT3=1.0, CUNIT3='Angstrom'))
    assert read_oriented(filename)[1].wcs.spec < 0
    _, wcs = read_oriented(
        filename, spectral=SpectralReading(kind='air_wavelength'))
    np.testing.assert_allclose(
        spectral_points(wcs, 5).to(astropy.units.Angstrom).value,
        6563 + np.arange(5))
    # An axis of no type (CTYPE3 left out): not spectral, unless its
    # type is given, then in the unit given
    filename = str(tmp_path / 'untyped.fits')
    write(filename, np.ones(SHAPE), {
        key: value for key, value in CUBE.items()
        if key not in ('CTYPE3', 'CUNIT3')})
    assert read_oriented(filename)[1].wcs.spec < 0
    _, wcs = read_oriented(
        filename, spectral=SpectralReading(kind='radio_velocity', unit='km/s'))
    np.testing.assert_allclose(
        spectral_points(wcs, 5).to_value('km/s'), [960, 970, 980, 990, 1000])
    # An array without a spectral axis (e.g. errors without world
    # coordinates): as it is, whatever is given of one
    filename = str(tmp_path / 'plain.fits')
    write(filename, np.ones(SHAPE))
    values, wcs = read_oriented(
        filename, spectral=SpectralReading(rest='6563 Angstrom', unit='km/s'))
    assert values.shape == SHAPE and wcs is None


# A cube of the sky (0.1 arcsec pixels, rotated by 30 degrees) and of
# wavelengths about Halpha at z = 1.5 (micron)
TWIN_SHAPE = (6, 5, 7)
TWIN_CD = 0.1 / 3600 * np.array([
    [-np.cos(np.radians(30)), np.sin(np.radians(30))],
    [np.sin(np.radians(30)), np.cos(np.radians(30))]])


def twin_files(tmp_path, kind):
    """
    Write a cube in a FITS file and in an ASDF file, whose world
    coordinates are a gwcs: the wavelengths linear (WAVE) or exponential
    (WAVE-LOG) in the pixels; or, of the ASDF file only, quadratic
    ('curved').
    """
    import asdf
    import astropy.units as u
    from astropy.coordinates import ICRS
    from astropy.modeling import models
    from gwcs import WCS, coordinate_frames as cf
    cube = np.random.default_rng(1).random(TWIN_SHAPE)
    header = dict(
        CTYPE1='RA---TAN', CUNIT1='deg', CRVAL1=150.0, CRPIX1=4.0,
        CTYPE2='DEC--TAN', CUNIT2='deg', CRVAL2=2.0, CRPIX2=3.0,
        CD1_1=TWIN_CD[0, 0], CD1_2=TWIN_CD[0, 1],
        CD2_1=TWIN_CD[1, 0], CD2_2=TWIN_CD[1, 1],
        CTYPE3='WAVE-LOG' if kind == 'WAVE-LOG' else 'WAVE', CUNIT3='um',
        CRVAL3=1.641, CRPIX3=3.0, CD3_3=2e-4,
        BUNIT='Jy')
    fits.writeto(tmp_path / 'cube.fits', cube, fits.Header(header))
    sky = ((models.Shift(-3) & models.Shift(-2))
           | models.AffineTransformation2D(matrix=TWIN_CD * 1.0)
           | models.Pix2Sky_TAN()
           | models.RotateNative2Celestial(150, 2, 180))
    spectral = models.Shift(-2) | dict(
        WAVE=models.Scale(2e-4) | models.Shift(1.641),
        curved=models.Polynomial1D(2, c0=1.641, c1=2e-4, c2=2e-5),
        **{'WAVE-LOG': models.Scale(2e-4) | models.Exponential1D(
            amplitude=1.641, tau=1.641)})[kind]
    wcs = WCS([
        (cf.CoordinateFrame(
            naxes=3, axes_type=('SPATIAL', 'SPATIAL', 'SPECTRAL'),
            axes_order=(0, 1, 2), name='detector', unit=(u.pix,) * 3),
         sky & spectral),
        (cf.CompositeFrame([
            cf.CelestialFrame(
                reference_frame=ICRS(), axes_order=(0, 1),
                unit=(u.deg, u.deg)),
            cf.SpectralFrame(
                axes_order=(2,), unit=(u.um,),
                axes_names=('wavelength',))]), None)])
    asdf.AsdfFile(dict(roman=dict(
        data=cube * u.Jy, err=np.full(TWIN_SHAPE, 0.1) * u.Jy,
        meta=dict(wcs=wcs)))).write_to(tmp_path / 'cube.asdf')
    return str(tmp_path / 'cube.fits'), str(tmp_path / 'cube.asdf')


@pytest.mark.parametrize('kind', ['WAVE', 'WAVE-LOG'])
def test_asdf_files_read_as_their_fits_twins(tmp_path, kind):
    # One reader past the file: the same values, unit and world
    # coordinates (here as the velocities of the rest of Halpha)
    fits_file, asdf_file = twin_files(tmp_path, kind)
    rest = '6564.61 Angstrom'
    from_fits = read_arrays(fits_file, spectral=SpectralReading(rest=rest))
    from_asdf = read_arrays(
        (asdf_file, 'roman/data'), (asdf_file, 'roman/err'),
        spectral=SpectralReading(rest=rest))
    np.testing.assert_array_equal(from_asdf.data, from_fits.data)
    np.testing.assert_allclose(from_asdf.error, 0.1)
    assert from_asdf.unit == from_fits.unit
    pixels = np.array(np.meshgrid(
        [0, 6], [0, 4], [0, 5])).reshape(3, -1)
    world = [
        fits_wcs.pixel_to_world_values(*pixels)
        for fits_wcs in (
            astropy.wcs.WCS(from_fits.header),
            astropy.wcs.WCS(from_asdf.header))]
    np.testing.assert_allclose(world[1], world[0], rtol=1e-9)
    coords = [
        coords_from_header('cube', arrays.header)
        for arrays in (from_fits, from_asdf)]
    np.testing.assert_allclose(coords[1].step, coords[0].step, rtol=1e-6)
    assert coords[1].rota == pytest.approx(coords[0].rota)
    assert coords[1].spectral.convention == coords[0].spectral.convention


def test_asdf_files_off_a_grid_are_refused(tmp_path):
    # Wavelengths of a curved axis: no linear header stands for them
    _, asdf_file = twin_files(tmp_path, 'curved')
    with pytest.raises(ValueError, match="resample"):
        read_arrays((asdf_file, 'roman/data'))


def test_an_asdf_path_must_be_that_of_an_array(tmp_path):
    _, asdf_file = twin_files(tmp_path, 'WAVE')
    with pytest.raises(ValueError, match="'roman' of its tree is not an"):
        read_arrays((asdf_file, 'roman'))


@pytest.mark.parametrize('physical, ctype', [
    ('spect.dopplerVeloc.radio', 'VRAD'), ('spect.dopplerVeloc.opt', 'VOPT'),
    ('spect.dopplerVeloc', 'VELO'), ('custom:velocity', None)])
def test_the_velocities_of_a_gwcs_are_of_the_convention_of_their_type(
        physical, ctype):
    # As astropy maps the types of FITS to physical types; another type
    # says no convention, which is not guessed
    import astropy.units as u
    from astropy.modeling import models
    from gwcs import WCS, coordinate_frames as cf
    from gbkfit.io.formats._linear_wcs import linear_header
    wcs = WCS([
        (cf.CoordinateFrame(
            naxes=1, axes_type=('SPECTRAL',), axes_order=(0,),
            name='detector', unit=(u.pix,)),
         models.Shift(-2) | models.Scale(10.0) | models.Shift(1000.0)),
        (cf.SpectralFrame(
            axes_order=(0,), unit=(u.km / u.s,), axes_names=('velocity',),
            axis_physical_types=(physical,)), None)])
    if ctype is None:
        with pytest.raises(ValueError, match="does not say their convention"):
            linear_header('velocities.asdf', wcs, (5,))
    else:
        assert linear_header('velocities.asdf', wcs, (5,))['CTYPE1'] == ctype


def test_an_array_to_look_at_refuses_a_medium_that_is_none(tmp_path):
    # Whatever its world coordinates, which the array is read without if
    # they cannot be read
    filename = str(tmp_path / 'cube.fits')
    write(filename, np.ones(SHAPE), CUBE)
    with pytest.raises(ValueError, match="the medium must be one of"):
        read_oriented(filename, spectral=SpectralReading(medium='vac'))


def test_a_description_has_the_coordinates_that_reading_gives(tmp_path):
    # Of optical velocities whose wavelengths are in the medium given:
    # their rest is that of the medium
    filename = str(tmp_path / 'optical.fits')
    write(filename, np.ones(SHAPE), CUBE | dict(
        CTYPE3='VOPT', CUNIT3='km/s', RESTWAV=6564.61e-10))
    for medium in (None, 'air'):
        description, = describe_fits(
            filename, spectral=SpectralReading(medium=medium))
        assert description.coords == read_data(
            filename, spectral=SpectralReading(medium=medium))[1]
    assert description.coords.spectral.medium == 'air'


def test_datasets_read_asdf_files(tmp_path):
    from gbkfit.dataset import dataset_parser
    _, asdf_file = twin_files(tmp_path, 'WAVE')
    dataset = dataset_parser.load(dict(
        type='pixel_spectra',
        data=dict(file=asdf_file, path='roman/data'),
        error=dict(file=asdf_file, path='roman/err'),
        spectral=dict(rest='6564.61 Angstrom')))
    assert dataset['spectra'].shape() == TWIN_SHAPE
    with pytest.raises(ConfigError, match="by its path"):
        dataset_parser.load(dict(
            type='pixel_spectra', data=dict(file=asdf_file, hdu=1)))
