"""
Tests for the grids of pixels with world coordinates.
"""

import astropy.io.fits as fits
import astropy.units as u
import astropy.wcs
import numpy as np
import pytest

from gbkfit.config import InputError
from gbkfit.grid import (
    DopplerConvention, Grid, VelocityConvention, check_overlap,
    frame_to_frame, frame_to_pixels, make_convention, make_grid, make_rest,
    pixels_on, positions_to_pixels, sky_positions, x_axis_pa, x_axis_rota)
from gbkfit.io import coords_from_header, read_data, write_data


def celestial_wcs(crval, crpix, rota):
    """A celestial WCS of 1 arcsec pixels, east to the left, rotated."""
    wcs = astropy.wcs.WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = crval
    wcs.wcs.crpix = crpix
    wcs.wcs.cdelt = [-1 / 3600, 1 / 3600]
    angle = np.radians(rota)
    wcs.wcs.pc = [
        [np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    return wcs


def test_grids_are_placed_by_their_sky_positions():
    # Two grids of different reference positions and rotations: the
    # pixel on the second of each pixel of the first is that of astropy
    wcs_a = celestial_wcs([150.0, 50.0], [20, 15], 30)
    wcs_b = celestial_wcs([150.004, 50.002], [5, 8], -10)
    grid_a = Grid(
        (40, 30), coords_from_header('a', wcs_a.to_header()), None)
    grid_b = Grid(
        (25, 20), coords_from_header('b', wcs_b.to_header()), None)
    j, i = np.mgrid[0:30, 0:40]
    expected = wcs_b.world_to_pixel(wcs_a.pixel_to_world(i, j))
    np.testing.assert_allclose(
        pixels_on(grid_a, grid_b), expected, atol=1e-6)


@pytest.mark.parametrize('position_angle', [-90, 0, 30, 135])
def test_the_x_axis_of_a_grid_is_90_degrees_from_its_rotation(
        position_angle):
    # The rotation of a grid (rota) is the position angle of its +y
    # axis; its +x axis (e.g. along a slit, whose position angle is
    # quoted) is 90 degrees clockwise of it, on the sky of north up and
    # east to the left: astropy finds the position angle of +x of the
    # WCS of the rotation of x_axis_rota
    rota = x_axis_rota(position_angle)
    wcs = celestial_wcs([150.0, 50.0], [1, 1], rota)
    coords = coords_from_header('a', wcs.to_header())
    assert (coords.rota - rota + 180) % 360 - 180 == pytest.approx(
        0, abs=1e-6)
    centre, ahead = wcs.pixel_to_world([0, 1], [0, 0])
    assert (centre.position_angle(ahead).deg - position_angle + 180) \
        % 360 - 180 == pytest.approx(0, abs=1e-6)
    assert x_axis_pa(rota) == position_angle


def test_grids_must_overlap():
    grid = make_grid((10, 10), rval=(150.0, 2.0))
    check_overlap(grid, grid, 'the image')
    far = make_grid((10, 10), rval=(150.0, 2.1))
    with pytest.raises(ValueError, match="the image does not cover"):
        check_overlap(grid, far, 'the image')


@pytest.mark.parametrize('options, message', [
    (dict(size=(10, 0)), "positive integers"),
    (dict(size=(10, 2.5)), "positive integers"),
    (dict(size=(10, 10), step=(1, 1, 1)), "step: must have one"),
    (dict(size=(10, 10), step=-1), "step must be positive"),
    (dict(size=(10, 10, 5), spectral_axis=3), "spectral axis cannot be 3"),
    (dict(size=(10, 10), rest='1 GHz'), "has no rest")])
def test_make_grid_errors(options, message):
    with pytest.raises(ValueError, match=message):
        make_grid(**options)


def test_velocity_conventions_follow_the_rest():
    # Of a rest wavelength, optical by default, log or relativistic; of
    # a frequency, radio by default or relativistic; without a rest,
    # any, none by default
    wave = make_rest('6563 Angstrom')
    freq = make_rest('1420 MHz')
    assert make_convention(None, wave) == 'optical'
    assert make_convention('log', wave) == 'log'
    assert make_convention(None, freq) == 'radio'
    for rest in (wave, freq):
        assert make_convention('relativistic', rest) == 'relativistic'
    assert make_convention(None, None) is None
    for convention in DopplerConvention:
        assert make_convention(convention, None) == convention
    for convention, rest in (
            ('radio', wave), ('log', freq), ('fast', None)):
        with pytest.raises(ValueError, match="convention"):
            make_convention(convention, rest)


@pytest.mark.parametrize('rest, convention', [
    ('6563 Angstrom', None), ('6563 Angstrom', 'log'), ('1420 MHz', None),
    ('6563 Angstrom', 'relativistic'), ('1420 MHz', 'relativistic'),
    (None, None), (None, 'optical'), (None, 'log'), (None, 'radio')])
def test_velocity_conventions_place_light(rest, convention):
    # Each convention turns velocities into the 1 + z of their light and
    # back, and a km/s of motion (which changes 1 + z by D / c) moves
    # the light by its stretch in velocity of the axis
    c = 299792.458
    rest = None if rest is None else make_rest(rest)
    velocities = VelocityConvention(rest, None, convention)
    v = np.array([-3000.0, 0.0, 12000.0])
    d = velocities.factor(v)
    np.testing.assert_allclose(velocities.velocity(d), v, atol=1e-8)
    moved = (velocities.velocity(d * (1 + 1e-3 / c)) - v) / 1e-3
    np.testing.assert_allclose(velocities.stretch(v), moved, rtol=1e-6)


def test_log_velocities_are_of_logarithmic_wavelengths():
    # On an axis uniform in ln w, the light of the velocity v is at the
    # wavelength rest exp(v / c), in its frequencies and in the
    # equivalency of the points of tables (e.g. of a varying LSF) too
    c = 299792.458
    rest = make_rest('6564.61 Angstrom')
    velocities = VelocityConvention(rest, None, 'log')
    wavelength = 6564.61e-10 * np.exp(3000 / c)
    assert velocities.wavelength(3000) == pytest.approx(wavelength, rel=1e-12)
    assert velocities.frequency(3000) == pytest.approx(
        c * 1e3 / wavelength, rel=1e-12)
    assert velocities.velocity_at(c * 1e3 / wavelength) == pytest.approx(3000)
    assert (3000 * u.km / u.s).to_value(
        u.m, velocities.equivalency()) == pytest.approx(wavelength, rel=1e-12)


def test_logarithmic_wavelengths_are_log_velocities(tmp_path):
    # An axis of WAVE-LOG, w = S exp(x / S), is linear in c ln(w /
    # rest): of step c CDELT / S and value c ln(S / rest) at the
    # reference pixel; written back as it was
    c = 299792.458
    rest, crval, cdelt = 6564.61e-10, 6600e-10, 0.8e-10 * 6600 / 6564.61
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CRVAL1=150, CRPIX1=3, CDELT1=-1 / 3600,
        CTYPE2='DEC--TAN', CRVAL2=2, CRPIX2=3, CDELT2=1 / 3600,
        CTYPE3='WAVE-LOG', CUNIT3='m', CRVAL3=crval, CRPIX3=5,
        CDELT3=cdelt, RESTWAV=rest))
    fits.writeto(tmp_path / 'cube.fits', np.zeros((9, 5, 5)), header)
    data, coords = read_data(str(tmp_path / 'cube.fits'))
    assert coords.spectral.convention == 'log'
    assert coords.step[2] == pytest.approx(c * cdelt / crval, rel=1e-12)
    assert coords.rpix[2] == pytest.approx(4)
    assert coords.rval[2] == pytest.approx(c * np.log(crval / rest),
                                           rel=1e-12)
    write_data(str(tmp_path / 'out.fits'), data, coords, 2)
    out = fits.getheader(tmp_path / 'out.fits')
    assert out['CTYPE3'] == 'WAVE-LOG'
    # In air, AWAV-LOG, as FITS has it
    write_data(
        str(tmp_path / 'air.fits'), data,
        coords._replace(spectral=coords.spectral._replace(medium='air')), 2)
    assert fits.getheader(tmp_path / 'air.fits')['CTYPE3'] == 'AWAV-LOG'
    _, air = read_data(str(tmp_path / 'air.fits'))
    assert (air.spectral.convention, air.spectral.medium) == ('log', 'air')
    assert air.rval[2] == pytest.approx(coords.rval[2], rel=1e-12)
    assert out['CRVAL3'] == pytest.approx(crval, rel=1e-12)
    assert out['CDELT3'] == pytest.approx(cdelt, rel=1e-12)


@pytest.mark.parametrize('reference, other', [
    ((150.0, 2.0), (150.01, 2.005)),
    # (across RA 0, and near the poles)
    ((359.999, -30.0), (0.002, -30.001)),
    ((10.0, 89.99), (190.0, 89.995)),
    ((45.0, -89.9), (50.0, -89.91))],
    ids=['near', 'ra wrap', 'north pole', 'south pole'])
def test_positions_are_placed_by_the_gnomonic_projection_of_astropy(
        reference, other):
    # Positions in the frame of one RA and Dec (arcsec, +x to the west),
    # on the pixels of a grid of another (1 arcsec, rota 0): those of
    # the TAN projection of astropy.wcs
    def frame_wcs(rval):
        wcs = astropy.wcs.WCS(naxis=2)
        wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        wcs.wcs.crval = rval
        wcs.wcs.crpix = [1, 1]
        wcs.wcs.cdelt = [-1 / 3600, 1 / 3600]
        return wcs
    x, y = np.random.default_rng(1).uniform(-600, 600, (2, 20, 30))
    grid = make_grid((1, 1), step=1, rpix=0, rval=other)
    pixels = frame_to_pixels(x, y, reference, grid)
    ra, dec = frame_wcs(reference).wcs_pix2world(x, y, 0)
    expected = frame_wcs(other).wcs_world2pix(ra, dec, 0)
    np.testing.assert_allclose(pixels, expected, rtol=0, atol=1e-8)


def test_positions_to_pixels_inverts_sky_positions():
    grid = make_grid((7, 5), (0.3, 0.2), (2.5, 1.5), (150.0, 2.0), 30)
    j, i = np.mgrid[0:5, 0:7]
    np.testing.assert_allclose(
        positions_to_pixels(*sky_positions(grid), grid), [i, j], atol=1e-12)


def test_frame_to_frame_and_back():
    x, y = np.array([-30.0, 0.0, 45.0]), np.array([20.0, 0.0, -10.0])
    reference, other = (150.0, 2.0), (150.02, 1.99)
    moved = frame_to_frame(x, y, reference, other)
    assert not np.allclose(moved, [x, y])
    np.testing.assert_allclose(
        frame_to_frame(*moved, other, reference), [x, y], atol=1e-9)


# Code review 2026-12 (grid pass)

def test_a_medium_without_a_rest_is_that_of_the_rest_of_the_data():
    # The rest comes from the header; a rest frequency has no medium
    from gbkfit.grid import SpectralAxis
    assert SpectralAxis(medium='air').dump() == dict(medium='air')
    with pytest.raises(ValueError, match="rest wavelength have a medium"):
        SpectralAxis(medium='air', rest='1420.405752 MHz')


def test_a_medium_or_convention_a_rest_refuses_is_at_its_option():
    # Both were at the spectral axis as a whole
    from gbkfit.config import config_path
    from gbkfit.grid import SpectralAxis
    for options, option in [
            (dict(convention='radio', rest='6563 Angstrom'), 'convention'),
            (dict(medium='air', rest='1420.405752 MHz'), 'medium')]:
        with pytest.raises(ValueError) as caught, config_path('spectral'):
            SpectralAxis(**options)
        assert caught.value.config_path == ['spectral', option]


def test_a_rest_wavelength_in_any_unit_has_a_medium():
    # Angstrom were refused a medium, and the convention of one was
    # another than that of the same rest in m
    from gbkfit.grid import Medium, make_medium
    assert make_medium('air', 6562.8 * u.AA) == Medium.AIR
    air = VelocityConvention(6562.8 * u.AA, 'air')
    assert air == VelocityConvention('656.28 nm', 'air')
    assert hash(air) == hash(VelocityConvention('656.28 nm', 'air'))
    assert VelocityConvention(6562.8 * u.AA) == VelocityConvention(
        make_rest('6562.8 Angstrom'))


def test_the_frequency_of_an_air_rest_is_of_its_vacuum_wavelength():
    # The refractive index of air at the vacuum wavelength (it was taken
    # at the air wavelength: 2e-9 off at Halpha, 4e-8 near 2100 A)
    from gbkfit.grid import rest_frequency, rest_of_convention
    for air in (6562.8e-10, 2100e-10):
        vacuum = vacuum_of(air)
        rest = air * u.m
        expected = 299792458 / vacuum
        assert VelocityConvention(rest, 'air').frequency(0) == (
            pytest.approx(expected, rel=1e-14))
        assert rest_frequency(rest, 'air') == pytest.approx(
            expected, rel=1e-14)
        frequency, _ = rest_of_convention(rest, 'air', 'radio')
        assert frequency.to_value(u.Hz) == pytest.approx(expected, rel=1e-14)


def vacuum_of(air):
    """The vacuum wavelength of an air one, by bisection."""
    from gbkfit.grid import air_refractive_index
    low, high = air, air * 1.001
    for _ in range(200):
        middle = (low + high) / 2
        if middle / air_refractive_index(middle) < air:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def test_frequencies_on_an_air_axis_are_in_vacuum():
    # A width in GHz and the equivalency of frequencies took the air
    # wavelength as one in vacuum (82.8 km/s at v = 0)
    from gbkfit.grid import rest_frequency
    air = VelocityConvention('6562.8 Angstrom', 'air')
    frequency = rest_frequency(make_rest('6562.8 Angstrom'), 'air')
    assert (frequency * u.Hz).to_value(
        u.km / u.s, air.equivalency()) == pytest.approx(0, abs=1e-6)
    assert (6562.8 * u.AA).to_value(
        u.km / u.s, air.equivalency()) == pytest.approx(0, abs=1e-6)
    width = 1e-3 * frequency * u.Hz
    assert air.span(width, 0.0) == pytest.approx(
        299792.458 * 1e-3, rel=1e-12)


def test_the_refractive_index_of_air_says_what_is_below_2000_A():
    from gbkfit.grid import air_refractive_index
    with pytest.raises(
            ValueError, match="above 2000 Angstrom only; this one is 1500.0"):
        air_refractive_index(1500e-10)


def test_grids_that_do_not_overlap_say_where_without_minus_0():
    far = make_grid((10, 10), rval=(150.0, 2.1))
    with pytest.raises(ValueError, match=r"x = 0, y = 360 arcsec"):
        check_overlap(make_grid((10, 10), rval=(150.0, 2.0)), far, 'it')


def test_cube_grids_take_a_default_for_each_axis_not_given():
    # Of the axes on the sky as make_grid, and of the spectral axis; one
    # call of make_grid
    from gbkfit.grid import SpectralAxis, make_cube_grid
    grid = make_cube_grid(
        (4, 3), None, (None, 0.0), None, None,
        SpectralAxis(size=5, step=10.0))
    assert grid.coords.step == (1.0, 1.0, 10.0)
    assert grid.coords.rpix == (1.5, 0.0, 2.0)
    assert grid.coords.rval == (0.0, 0.0, 0.0)
    assert grid.spectral_axis == 2


@pytest.mark.parametrize('convention', ['radio', 'relativistic'])
def test_an_axis_of_velocities_that_no_light_has_is_refused(convention):
    # Typed in m/s for km/s
    from gbkfit.grid import SpectralAxis, make_cube_grid
    axis = SpectralAxis(
        size=115, step=4000, rpix=0, rval=200000, convention=convention)
    with pytest.raises(InputError, match='656000 km/s: faster') as error:
        make_cube_grid((4, 3), None, None, None, None, axis)
    assert error.value.config_path == ['spectral', 'rval']


@pytest.mark.parametrize('convention', ['optical', 'log', None])
def test_an_axis_of_optical_velocities_goes_beyond_the_speed_of_light(
        convention):
    # Of a line at 1 + z > 2, from its rest at redshift 0; without a
    # convention, those of a rest wavelength are optical
    from gbkfit.grid import SpectralAxis, make_cube_grid
    axis = SpectralAxis(
        size=115, step=40, rpix=0, rval=660000, convention=convention,
        rest='6562.8 Angstrom')
    grid = make_cube_grid((4, 3), None, None, None, None, axis)
    assert grid.coords.rval[2] == 660000


def test_a_rest_keeps_the_unit_it_is_given():
    # A dump shows the rest as written, not as '6.562800000000002e-07 m'
    from gbkfit.grid import SpectralAxis
    rest = make_rest('6562.8 Angstrom')
    assert (rest.value, rest.unit) == (6562.8, u.AA)
    assert make_rest('1420.405752 MHz').unit == u.MHz
    axis = SpectralAxis(size=10, step=5.0, rest='6562.8 Angstrom')
    assert axis.dump()['rest'] == '6562.8 Angstrom'


def test_a_grid_gives_the_centres_and_edges_of_its_pixels():
    grid = make_grid((4, 3, 6), (1, 2, 10), spectral_axis=2)
    for axis, step in enumerate((1, 2, 10)):
        centres = grid.centres(axis)
        np.testing.assert_allclose(
            centres, grid.zero()[axis] + step * np.arange(grid.size[axis]))
        np.testing.assert_allclose(
            grid.edges(axis), np.append(centres - step / 2,
                                        centres[-1] + step / 2))
