"""The routes that describe and draw lenses."""

import math

import pytest


# A lens of an SIE and a shear, its strengths quoted for a source at 1.5
LENS = dict(name='lens', redshift=0.5, source_redshift=1.5, pieces=[
    dict(type='sie'), dict(type='shear')])
LENS_PROPERTIES = dict(
    sie_theta_e=1.2, sie_q=1, sie_posa=0, sie_xpos=0, sie_ypos=0,
    shear_gamma=0, shear_posa=0)


def test_the_parameters_of_a_lens_are_described(client):
    # By the names of the lens: of each piece, by its name; each with
    # its piece; a lens with a problem has none
    info = client.post('/api/v1/lenses/describe', json=dict(
        project='study', lens=LENS)).json()
    owners = {p['name']: (p['owner'], p['key']) for p in info['parameters']}
    assert owners['sie_theta_e'] == (['pieces', 0], 'theta_e')
    assert owners['shear_gamma'] == (['pieces', 1], 'gamma')
    assert info['problems'] == []
    info = client.post('/api/v1/lenses/describe', json=dict(
        project='study', lens=LENS | dict(source_redshift=None))).json()
    assert info['parameters'] == []
    assert info['problems'][0]['path'] == ['source_redshift']
    # Each problem at its path, of several at once too
    lens = {key: value for key, value in LENS.items()
            if key not in ('name', 'redshift')}
    info = client.post('/api/v1/lenses/describe', json=dict(
        project='study', lens=lens)).json()
    assert [(p['path'], p['severity']) for p in info['problems']] == [
        (['name'], 'error'), (['redshift'], 'error')]
    # A name the library refuses, at its piece
    lens = LENS | dict(pieces=[dict(type='sie', name='main lens')])
    info = client.post('/api/v1/lenses/describe', json=dict(
        project='study', lens=lens)).json()
    assert [p['path'] for p in info['problems']] == [['pieces', 0]]
    assert 'main lens' in info['problems'][0]['message']


def test_the_field_of_a_lens_is_fitted_to_it(client):
    # About the middle of the centres of its pieces, round; one of no
    # Einstein radius, of 4 arcsec; a field given is kept
    def view(lens, properties, **field):
        return client.post('/api/v1/views/lens', json=dict(
            project='study', lens=lens, properties=properties, size=32,
            **field)).json()
    moved = view(LENS, LENS_PROPERTIES | dict(sie_xpos=3, sie_ypos=-1))
    assert (moved['half'], moved['centre']) == (4, [3, -1])
    wider = view(LENS, LENS_PROPERTIES | dict(sie_theta_e=5))
    assert wider['half'] == 15
    sheared = view(
        LENS | dict(pieces=[dict(type='shear')]),
        dict(shear_gamma=0.05, shear_posa=0))
    assert (sheared['half'], sheared['centre']) == (2, [0, 0])
    assert sheared['critical'] == []
    given = view(LENS, LENS_PROPERTIES, half=1.5, centre=[0.5, 0])
    assert (given['half'], given['centre']) == (1.5, [0.5, 0])


def test_a_lens_is_drawn_without_its_hidden_pieces(client):
    # As if they deflected nothing, the lens still the whole of it: its
    # source_redshift, which only its hidden shear takes, is no problem
    lens = LENS | dict(pieces=[
        dict(type='sie', source_redshift=3.0), dict(type='shear')])

    def view(properties, hidden):
        response = client.post('/api/v1/views/lens', json=dict(
            project='study', lens=lens, properties=properties, size=32,
            half=3, centre=[0, 0], hidden=hidden))
        assert response.status_code == 200, response.text
        return response.json()
    sheared = LENS_PROPERTIES | dict(shear_gamma=0.1)
    alone = view(LENS_PROPERTIES, [])
    hidden = view(sheared, [1])
    assert hidden['alpha_x'] == alone['alpha_x']
    assert hidden['critical'] == alone['critical']
    assert view(sheared, [])['alpha_x'] != alone['alpha_x']


def test_a_lens_is_drawn_without_the_masses_of_galaxies(client):
    # Which their setups lay out: drawn as if they bent nothing, and
    # said to be left out
    def view(pieces):
        response = client.post('/api/v1/views/lens', json=dict(
            project='study', lens=LENS | dict(pieces=pieces),
            properties=LENS_PROPERTIES, size=32, half=3, centre=[0, 0]))
        assert response.status_code == 200, response.text
        return response.json()
    alone = view(LENS['pieces'])
    with_mass = view([*LENS['pieces'], dict(type='mass', galaxy='ngc')])
    assert with_mass['alpha_x'] == alone['alpha_x']
    assert with_mass['left_out'] == ['mass']


def test_a_lens_is_drawn_for_one_source(client):
    # That of the lens, each piece scaled to it from its own: an SIE
    # quoted for a farther source makes a smaller ring for the nearer
    # source of the lens; of the first quoted piece, if the lens has
    # none
    def ring(lens):
        view = client.post('/api/v1/views/lens', json=dict(
            project='study', lens=lens, properties=LENS_PROPERTIES,
            size=96)).json()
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
    view = client.post('/api/v1/views/lens', json=dict(
        project='study', lens=LENS, properties=LENS_PROPERTIES,
        size=96)).json()
    assert view['half'] == 4
    assert view['centre'] == [0, 0]
    assert view['source_redshift'] == 1.5
    assert len(view['alpha_x']) == 96 * 96
    ring = max(view['critical'], key=len)
    radii = [math.hypot(x, y) for x, y in ring]
    assert sum(radii) / len(radii) == pytest.approx(1.2, rel=0.02)
    caustic = view['caustics'][view['critical'].index(ring)]
    assert max(math.hypot(x, y) for x, y in caustic) < 0.05
    assert view['left_out'] == []
    response = client.post('/api/v1/views/lens', json=dict(
        project='study', lens=LENS, properties=dict(sie_theta_e=1),
        size=32))
    assert response.status_code in (400, 422)
