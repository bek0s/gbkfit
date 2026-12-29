"""The routes that describe and draw lenses."""

import math
import pathlib

import numpy as np
import pytest
from astropy.io import fits

import pieces
from answers import described, read_arrays, rendered


# A lens of an SIE and a shear, its strengths quoted for a source at 1.5
LENS = dict(name='lens', redshift=0.5, source_redshift=1.5, pieces=[
    dict(type='sie'), dict(type='shear')])
VALUES = dict(
    sie_theta_e=1.2, sie_q=1, sie_posa=0, sie_xpos=0, sie_ypos=0,
    shear_gamma=0, shear_posa=0)


def test_the_parameters_of_a_lens_are_described(client):
    # By the names of the lens: of each piece, by its name; each with
    # its piece; a lens with a problem has none
    info = described(client, 'lens', LENS)
    owners = {p['name']: (p['owner'], p['key']) for p in info['parameters']}
    assert owners['sie_theta_e'] == (['pieces', 0], 'theta_e')
    assert owners['shear_gamma'] == (['pieces', 1], 'gamma')
    assert info['problems'] == []
    info = described(client, 'lens', LENS | dict(source_redshift=None))
    assert info['parameters'] == []
    assert info['problems'][0]['path'] == ['source_redshift']
    # Each problem at its path, of several at once too
    lens = {key: value for key, value in LENS.items()
            if key not in ('name', 'redshift')}
    info = described(client, 'lens', lens)
    assert [(p['path'], p['severity']) for p in info['problems']] == [
        (['name'], 'error'), (['redshift'], 'error')]
    # A name the library refuses, at its piece
    lens = LENS | dict(pieces=[dict(type='sie', name='main lens')])
    info = described(client, 'lens', lens)
    assert [p['path'] for p in info['problems']] == [['pieces', 0]]
    assert 'main lens' in info['problems'][0]['message']


def test_the_field_of_a_lens_is_fitted_to_it(client):
    # About the middle of the centres of its pieces, round; one of no
    # Einstein radius, of 4 arcsec; a field given is kept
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
    # As if they deflected nothing, the lens still the whole of it: its
    # source_redshift, which only its hidden shear takes, is no problem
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
    # Which their setups lay out: drawn as if they bent nothing, and
    # said to be left out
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
    # That of the lens, each piece scaled to it from its own: an SIE
    # quoted for a farther source makes a smaller ring for the nearer
    # source of the lens; of the first quoted piece, if the lens has
    # none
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
    # Of a singular isothermal sphere: the Einstein ring, of the
    # Einstein radius, whose caustic is a point at its centre; the field
    # of the view fitted to it: 2.5 Einstein radii, rounded up to
    # 8 arcsec across
    view, deflection = read_arrays(rendered(
        client, 'lens', LENS, values=VALUES, size=96))
    assert view['half_width'] == 4
    assert view['centre'] == [0, 0]
    assert view['source_redshift'] == 1.5
    assert deflection['alpha_y'].shape == (96, 96)
    # At its top right, it points away from its centre: y is up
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
    # Those of a sheet that halves the distances, on pixels of 0.5
    # arcsec about the origin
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
    # The ring of a lens is as large as its Einstein radius, about its
    # centre; what it is saved without has its default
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
