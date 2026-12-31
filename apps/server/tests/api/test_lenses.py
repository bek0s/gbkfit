"""The routes that describe and draw lenses."""

import math
import pathlib

import numpy as np
import pytest
from astropy.io import fits

import pieces
from answers import described, read_arrays, rendered


# A lens with an SIE and a shear. Their strengths are quoted for a
# source at redshift 1.5.
LENS = dict(name='lens', redshift=0.5, source_redshift=1.5, pieces=[
    dict(type='sie'), dict(type='shear')])
VALUES = dict(
    sie_theta_e=1.2, sie_q=1, sie_posa=0, sie_xpos=0, sie_ypos=0,
    shear_gamma=0, shear_posa=0)


def test_the_parameters_of_a_lens_are_described(client):
    # Each parameter has the piece of the lens that owns it. Its key is
    # its name within this piece.
    info = described(client, 'lens', LENS)
    owners = {p['name']: (p['owner'], p['key']) for p in info['parameters']}
    assert owners['sie_theta_e'] == (['pieces', 0], 'theta_e')
    assert owners['shear_gamma'] == (['pieces', 1], 'gamma')
    assert info['problems'] == []
    info = described(client, 'lens', LENS | dict(source_redshift=None))
    assert info['parameters'] == []
    assert info['problems'][0]['path'] == ['source_redshift']
    # Several problems are reported together, each at its path
    lens = {key: value for key, value in LENS.items()
            if key not in ('name', 'redshift')}
    info = described(client, 'lens', lens)
    assert [(p['path'], p['severity']) for p in info['problems']] == [
        (['name'], 'error'), (['redshift'], 'error')]
    # A name that the library does not accept is a problem of the piece
    lens = LENS | dict(pieces=[dict(type='sie', name='main lens')])
    info = described(client, 'lens', lens)
    assert [p['path'] for p in info['problems']] == [['pieces', 0]]
    assert 'main lens' in info['problems'][0]['message']


def test_the_maps_of_a_lens_are_found_in_its_project(client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CRVAL1=10, CRPIX1=4.5, CDELT1=-1 / 3600,
        CTYPE2='DEC--TAN', CRVAL2=-30, CRPIX2=4.5, CDELT2=1 / 3600,
        BUNIT='arcsec'))
    for name in ('x.fits', 'y.fits'):
        fits.writeto(
            pathlib.Path(root, 'study', name), np.zeros((8, 8)), header)
    info = described(client, 'lens', dict(
        name='lens', redshift=0.5, pieces=[dict(
            type='deflection_map', alpha_x='x.fits', alpha_y='y.fits')]))
    assert info['problems'] == []


def test_the_field_of_a_lens_is_fitted_to_it(client):
    # The centre of the field is the middle of the centres of the
    # pieces, and its half-width is a round number. Without an Einstein
    # radius the field is 4 arcsec wide. A given field is used as it is.
    def view(lens, values, **field):
        view, _ = read_arrays(rendered(
            client, 'lens', lens, values=values, size=32, **field))
        return view
    moved = view(LENS, VALUES | dict(sie_xpos=3, sie_ypos=-1))
    assert (moved['half_width'], moved['centre']) == (4, [3, -1])
    wider = view(LENS, VALUES | dict(sie_theta_e=5))
    assert wider['half_width'] == 15
    sheared = view(
        LENS | dict(pieces=[dict(type='shear')]),
        dict(shear_gamma=0.05, shear_posa=0))
    assert (sheared['half_width'], sheared['centre']) == (2, [0, 0])
    assert sheared['critical'] == []
    given = view(LENS, VALUES, half_width=1.5, centre=[0.5, 0])
    assert (given['half_width'], given['centre']) == (1.5, [0.5, 0])


def test_a_lens_is_drawn_without_its_hidden_pieces(client):
    # Hidden pieces deflect nothing, but the lens is still checked as a
    # whole. Only the hidden shear uses the source_redshift of the lens,
    # and that is not a problem.
    lens = LENS | dict(pieces=[
        dict(type='sie', source_redshift=3.0), dict(type='shear')])

    def view(values, hidden):
        view, deflection = read_arrays(rendered(
            client, 'lens', lens, values=values, size=32, half_width=3,
            centre=[0, 0], hidden=hidden))
        return view['critical'], deflection['alpha_x']
    sheared = VALUES | dict(shear_gamma=0.1)
    alone, alone_x = view(VALUES, [])
    hidden, hidden_x = view(sheared, [1])
    assert hidden == alone
    np.testing.assert_array_equal(hidden_x, alone_x)
    assert np.any(view(sheared, [])[1] != alone_x)


def test_a_lens_is_drawn_without_the_masses_of_galaxies(client):
    # The mass of a galaxy is only known in a setup. The lens is drawn
    # without it, and the response says so.
    def view(pieces):
        return read_arrays(rendered(
            client, 'lens', LENS | dict(pieces=pieces), values=VALUES,
            size=32, half_width=3, centre=[0, 0]))
    _, alone = view(LENS['pieces'])
    header, with_mass = view([
        *LENS['pieces'], dict(type='mass', galaxy='ngc')])
    np.testing.assert_array_equal(with_mass['alpha_x'], alone['alpha_x'])
    assert header['left_out'] == ['mass']


def test_a_lens_is_drawn_for_one_source(client):
    # The source is that of the lens. The strength of each piece is
    # scaled to it, so an SIE quoted for a more distant source gives a
    # smaller ring. If the lens names no source, the first piece with a
    # source gives it.
    def ring(lens):
        view, _ = read_arrays(rendered(
            client, 'lens', lens, values=VALUES, size=96))
        curve = max(view['critical'], key=len)
        return sum(math.hypot(x, y) for x, y in curve) / len(curve)
    farther = LENS | dict(pieces=[
        dict(type='sie', source_redshift=3.0), dict(type='shear')])
    assert ring(farther) < 0.9 * ring(LENS)
    own = dict(name='lens', redshift=0.5, pieces=[
        dict(type='sie', source_redshift=3.0),
        dict(type='shear', source_redshift=1.5)])
    assert ring(own) == pytest.approx(1.2, rel=0.02)


def test_a_lens_shows_its_critical_curves_and_caustics(client):
    # The critical curve of a singular isothermal sphere is its Einstein
    # ring, and its caustic is a point at the centre. The half-width of
    # the field is 2.5 Einstein radii, rounded up to 4 arcsec.
    view, deflection = read_arrays(rendered(
        client, 'lens', LENS, values=VALUES, size=96))
    assert view['half_width'] == 4
    assert view['centre'] == [0, 0]
    assert view['source_redshift'] == 1.5
    assert deflection['alpha_y'].shape == (96, 96)
    # The deflection points away from the centre, and y is up
    assert deflection['alpha_x'][-1, -1] > 0
    assert deflection['alpha_y'][-1, -1] > 0
    assert deflection['alpha_y'][0, -1] < 0
    ring = max(view['critical'], key=len)
    radii = [math.hypot(x, y) for x, y in ring]
    assert sum(radii) / len(radii) == pytest.approx(1.2, rel=0.02)
    caustic = view['caustics'][view['critical'].index(ring)]
    assert max(math.hypot(x, y) for x, y in caustic) < 0.05
    assert view['left_out'] == []


def test_a_lens_of_maps_is_drawn_from_the_files_of_its_project(client, root):
    # The maps describe a sheet of mass that halves all distances from
    # the origin. Their pixels are 0.5 arcsec wide.
    y, x = np.mgrid[-20:21, -20:21] * 0.5
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CTYPE2='DEC--TAN', CRPIX1=21, CRPIX2=21,
        CDELT1=-0.5 / 3600, CDELT2=0.5 / 3600, CUNIT1='deg', CUNIT2='deg'))
    data = pathlib.Path(root, 'study/data')
    data.mkdir(exist_ok=True)
    fits.writeto(data / 'alpha_x.fits', x / 2, header)
    fits.writeto(data / 'alpha_y.fits', y / 2, header)
    lens = dict(name='lens', redshift=0.5, pieces=[dict(
        type='deflection_map', alpha_x='data/alpha_x.fits',
        alpha_y='data/alpha_y.fits', rval=[0, 0])])
    _, deflection = read_arrays(rendered(
        client, 'lens', lens, size=17, half_width=4, centre=[0, 0]))
    y, x = np.mgrid[-4:4:17j, -4:4:17j]
    np.testing.assert_allclose(deflection['alpha_x'], x / 2, atol=1e-9)
    np.testing.assert_allclose(deflection['alpha_y'], y / 2, atol=1e-9)


def test_a_lens_by_its_name_has_the_values_it_is_saved_with(client):
    # The ring has the saved Einstein radius and the saved centre.
    # Parameters that were not saved have their defaults.
    pieces.create(client, 'lenses', 'ring', LENS, dict(
        sie_theta_e=2.5, sie_q=1, sie_xpos=3, sie_ypos=-1))

    def ring(**values):
        view, _ = read_arrays(rendered(
            client, 'lens', 'ring', values=values, size=32))
        points = np.array(max(view['critical'], key=len))
        centre = (points.max(axis=0) + points.min(axis=0)) / 2
        return *centre, np.hypot(*(points - centre).T).mean()
    assert ring() == pytest.approx((3, -1, 2.5), abs=0.05)
    assert ring(sie_theta_e=1) == pytest.approx((3, -1, 1), abs=0.05)
