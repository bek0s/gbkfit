"""
The routes that render galaxies through ideal observations: their maps,
their curves, their masses, their light in 3d and their cubes.
"""

import copy

import numpy as np
import pytest

from gbkfit_server.processes import frames

from builders import RENDERED


def render(client, galaxy, **request):
    """The header and the maps (by name) of a render of a galaxy."""
    response = client.post('/api/v1/views/galaxy', json=dict(
        project='study', galaxy=galaxy) | request)
    assert response.status_code == 200, response.text
    header, data = frames.decode(response.content)
    maps = dict(zip(
        [info['name'] for info in header['arrays']],
        frames.arrays(header, data), strict=True))
    return header, maps


def test_dust_dims_a_galaxy_in_its_band(client):
    # Of an extinction law, stars of a continuum are dimmed at V, or in
    # the first of their bands: less in the infrared
    shape = dict(
        loose=False, tilted=False, rnodes=[0, 2, 4, 6, 8],
        rptraits=dict(type='exponential'),
        rhtraits=dict(type='gauss', zmax=2))
    stars = shape | dict(type='continuum_thick_disk', name='stars')
    dust = shape | dict(
        type='dust_thick_disk', name='dust', law=dict(type='ccm'))
    properties = {
        f'{name}_{key}': value for name in ('stars', 'dust')
        for key, value in dict(
            xpos=0, ypos=0, posa=0, incl=80, rpt_a=1, rpt_s=2,
            rht_s=0.3).items()}

    def light(**bands):
        _, maps = render(client, dict(
            components=[stars | bands, dust]), properties=properties, size=32)
        return np.nansum(maps['light'])
    red = dict(name='K', wavelength='2.2 um')
    green = dict(name='V', wavelength='0.55 um')
    assert light() == pytest.approx(light(bands=[green, red]))
    assert light(bands=[red, green]) > 1.2 * light()


def test_a_galaxy_gives_the_scales_of_its_halos(client):
    galaxy = dict(distance=dict(type='parameter'), mass=[dict(
        type='halo', name='dark', profile=dict(
            type='nfw', parameterisation='velocity_concentration'))])
    header, _ = render(client, galaxy, properties=dict(
        distance=10, mass_dark_v=150, mass_dark_c=10), size=64)
    scales = {scale['name']: scale for scale in header['masses']}
    assert scales['v200c_dark']['value'] == pytest.approx(150)
    assert scales['v200c_dark']['component'] == 'dark'
    assert scales['v200c_dark']['within'] is None
    assert scales['r200c_dark']['value'] \
        == pytest.approx(10 * scales['rs_dark']['value'])
    assert scales['m200c_dark']['unit'] == 'solMass'


def test_a_galaxy_gives_the_masses_that_follow_its_components(client):
    # Of gas of a density 5 exp(-R / 2) (R in arcsec, to 8) in the units
    # of the data, 1e6 Msun/kpc^2 for each: within its last ring, its
    # largest radius
    galaxy = dict(
        components=[dict(
            type='line_thin_disk', name='gas', loose=False, tilted=False,
            rnodes=dict(max=8, sep=0.05),
            rptraits=dict(type='exponential'),
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'))],
        distance=dict(type='parameter'),
        mass=[dict(
            type='traced_disk', name='hi', component='gas',
            vertical=dict(type='thin'))])
    gas = dict(
        xpos=0, ypos=0, posa=0, incl=40, vsys=0, rpt_a=5, rpt_s=2, vpt_rt=1,
        vpt_vt=100, dpt_a=10)
    header, _ = render(client, galaxy, size=64, properties=dict(
        distance=10, mass_hi_upsilon=1e6,
        **{f'gas_{name}': value for name, value in gas.items()}))
    (scale,) = header['masses']
    assert (scale['component'], scale['name'], scale['within']) == (
        'hi', 'mass_hi', 8)
    kpc = 10e3 * np.radians(1 / 3600)
    assert scale['unit'] == 'solMass'
    assert scale['value'] == pytest.approx(
        5e6 * 2 * np.pi * (2 * kpc) ** 2 * (1 - 5 * np.exp(-4)), rel=1e-3)


def test_a_galaxy_of_mass_alone_is_described_and_drawn(client):
    # Its rotation curve is fitted; it emits no light
    galaxy = dict(distance=dict(type='parameter'), mass=[dict(
        type='disk', name='disk', surface=dict(type='exponential'),
        vertical=dict(type='thin'))])
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=galaxy)).json()
    assert {p['name'] for p in info['parameters']} == {
        'distance', 'mass_disk_log_m', 'mass_disk_rd'}
    assert info['problems'] == [] and info['whole']
    # Its curves, those of its mass, to 30 kpc; no maps
    header, maps = render(client, galaxy, properties=dict(
        distance=10, mass_disk_log_m=10, mass_disk_rd=3), size=64)
    assert maps == {}
    curves = header['curves']
    assert {'vcirc', 'vcirc_disk', 'mass'} <= set(curves)
    kpc = 10e3 * np.pi / 648000
    assert np.isclose(curves['radius'][-1] * kpc, 30)
    assert max(curves['vcirc']) > 50
    # Its light, in 3d, is nothing to see
    response = client.post('/api/v1/views/galaxy-volume', json=dict(
        project='study', galaxy=galaxy, size=32))
    assert response.status_code == 400
    assert 'no component that emits light' in response.text


def test_a_render_takes_keys_that_select_elements(client):
    # A warp whose inner rings are tied to another disk (keys with
    # slices and ties, as in parameter files), the elements of a vector
    # each given once
    warped = copy.deepcopy(RENDERED)
    warped['components'][0]['tilted'] = True
    _, sliced = render(client, warped, properties={
        'gas_vpt_vt': 200, 'stars_posa': 30, 'gas_posa[0:3]': 'stars_posa',
        'gas_posa[3:]': 40}, size=32)
    _, plain = render(client, warped, properties=dict(
        gas_vpt_vt=200, stars_posa=30, gas_posa=[30, 30, 30, 40, 40, 40]),
        size=32)
    for name in plain:
        np.testing.assert_array_equal(sliced[name], plain[name])


def test_a_galaxy_is_rendered_as_it_is_built(client):
    header, maps = render(
        client, RENDERED, properties=dict(gas_vpt_vt=200, gas_posa=0),
        size=64)
    assert {'light', 'velocity', 'dispersion', 'gas/light', 'gas/velocity',
            'stars/light'} <= set(maps)
    assert 'stars/velocity' not in maps
    assert maps['light'].shape == (64, 64)
    # The field holds the largest radius (10 arcsec, with a margin)
    assert header['size'] * header['step'] > 20
    # Its light is that of both disks, and it rotates about its centre
    np.testing.assert_allclose(
        maps['light'], maps['gas/light'] + maps['stars/light'], rtol=1e-5)
    velocity = maps['velocity']
    assert np.nanmax(velocity) > 50
    np.testing.assert_allclose(
        np.nanmax(velocity), -np.nanmin(velocity), rtol=0.05)
    # Its curves: the rotation and the dispersion of the gas disk
    curves = header['curves']
    assert len(curves['rotation_gas']) == len(curves['radius'])
    assert curves['rotation_gas'][-1] > 100
    assert header['problems'] == []


# A rotating spheroid of stars in a band
BULGE = dict(
    type='continuum_spheroid', name='bulge', profile=dict(type='sersic'),
    rmax=6, rnodes=[0, 6], vptraits=dict(type='uniform', direction='tan'),
    dptraits=dict(type='uniform'))


@pytest.mark.parametrize('galaxy, name', [
    (dict(components=RENDERED['components'] + [BULGE]), 'bulge'),
    (dict(components=[{k: v for k, v in BULGE.items() if k != 'name'}]),
     'component0')])
def test_moving_stars_are_rendered_with_their_velocities(
        client, galaxy, name):
    # Of a cube of the velocities of the stars, LOSVD; beside gas and
    # still stars, or alone, without a name
    prefix = '' if name == 'component0' else f'{name}_'
    _, maps = render(
        client, galaxy, properties={
            f'{prefix}vpt_vt': 150, f'{prefix}dpt_a': 40,
            f'{prefix}posa': 0, f'{prefix}incl': 60}, size=48)
    velocity = maps[f'{name}/velocity']
    assert np.nanmax(velocity) > 50
    np.testing.assert_allclose(
        np.nanmax(velocity), -np.nanmin(velocity), rtol=0.05)
    assert np.nanmin(maps[f'{name}/dispersion']) > 0
    if name == 'bulge':
        assert 'stars/velocity' not in maps
        np.testing.assert_allclose(
            maps['light'], maps['gas/light'] + maps['stars/light']
            + maps['bulge/light'], rtol=1e-5)


def test_a_galaxy_of_a_named_line_is_rendered(client):
    # Its cube at the rest of the line, given as text
    gas = dict(RENDERED['components'][0], lines='hi21')
    _, maps = render(
        client, dict(components=[gas]), properties=dict(gas_vpt_vt=200),
        size=32)
    assert np.nanmax(maps['gas/velocity']) > 0


def test_the_curves_of_a_disk_are_along_each_direction(client):
    # Its speeds along each direction it has traits along, and its
    # density
    gas = dict(RENDERED['components'][0], vptraits=[
        dict(type='arctan', direction='tan'),
        dict(type='uniform', direction='rad')])
    header, _ = render(
        client, dict(components=[gas]),
        properties=dict(gas_vpt_vt=200, gas_vpt2_vr=-8), size=32)
    curves = header['curves']
    assert {'speed_gas:tan', 'speed_gas:rad', 'density_gas',
            'rotation_gas'} <= set(curves)
    assert 'speed_gas:ver' not in curves
    assert curves['speed_gas:rad'] \
        == pytest.approx([-8] * len(curves['radius']))
    assert curves['speed_gas:tan'] == pytest.approx(curves['rotation_gas'])
    # And its position angle and inclination
    assert curves['orientation_gas:incl'] == pytest.approx(
        [curves['orientation_gas:incl'][0]] * len(curves['radius']))
    assert 'orientation_gas:posa' in curves


def test_a_galaxy_is_rendered_in_3d(client):
    # Face-on: its light is thickest at its plane, along z
    thick = dict(
        RENDERED['components'][0], type='line_thick_disk',
        rhtraits=dict(type='sech2', zmax=4))
    response = client.post('/api/v1/views/galaxy-volume', json=dict(
        project='study', galaxy=dict(components=[thick]),
        properties=dict(gas_vpt_vt=200), size=24))
    assert response.status_code == 200, response.text
    header, data = frames.decode(response.content)
    light, = frames.arrays(header, data)
    assert light.ndim == 3 and light.shape[1:] == (24, 24)
    profile = light.sum(axis=(1, 2))
    assert abs(int(profile.argmax()) - header['zero']) <= 1
    assert header['depth_step'] > 0 and header['step'] > 0


def test_a_dusty_galaxy_is_rendered_as_its_dust_dims_it(client):
    # Edge-on, the dust hides the light behind it, most in the middle
    disk = dict(rnodes=dict(max=10, sep=2),
                rptraits=dict(type='exponential'),
                rhtraits=dict(type='sech2', zmax=4))
    stars = dict(disk, type='continuum_thick_disk', name='stars')
    dust = dict(disk, type='dust_thick_disk', name='dust')
    values = dict(stars_rpt_s=4, stars_rht_s=1)
    _, bare = render(
        client, dict(components=[stars]), view='edge-on', size=32,
        properties=values)
    _, dusty = render(
        client, dict(components=[stars, dust]), view='edge-on', size=32,
        properties=values | dict(dust_rpt_a=1, dust_rpt_s=4, dust_rht_s=0.5))
    passed = dusty['light'][16] / bare['light'][16]
    assert np.all(passed < 0.95) and passed[16] < 0.7
    assert passed[16] < passed[1]
    np.testing.assert_array_equal(dusty['light'], dusty['stars/light'])


def test_the_extra_outputs_of_a_galaxy_are_listed_and_rendered(client):
    header, _ = render(
        client, RENDERED, properties=dict(gas_vpt_vt=200), size=32)
    velocity = next(
        x for x in header['extras']
        if x['name'] == 'vdata' and x['ids'].get('component') == 'gas')
    assert velocity['title'] and velocity['ndim'] == 2
    response = client.post('/api/v1/views/galaxy-extra', json=dict(
        project='study', galaxy=RENDERED, properties=dict(gas_vpt_vt=200),
        size=32, name='vdata', ids=velocity['ids']))
    assert response.status_code == 200, response.text
    extra_header, data = frames.decode(response.content)
    values, = frames.arrays(extra_header, data)
    assert values.shape == (32, 32)
    assert extra_header['title'] == velocity['title']
    response = client.post('/api/v1/views/galaxy-extra', json=dict(
        project='study', galaxy=RENDERED, size=32, name='none'))
    assert response.status_code == 400


def test_a_galaxy_is_rendered_face_on_and_edge_on(client):
    _, face_on = render(
        client, RENDERED, properties=dict(gas_vpt_vt=200), view='face-on',
        size=64)
    # No motion along the line of sight, and its motion in the plane of
    # the sky (vx, vy)
    assert np.nanmax(np.abs(face_on['velocity'])) < 1e-3
    assert np.nanmax(np.hypot(face_on['vx'], face_on['vy'])) > 100
    _, edge_on = render(client, RENDERED, view='edge-on', size=64)
    # A thin disk edge-on has no light
    assert np.all(edge_on['gas/light'] == 0)


def test_a_warped_disk_keeps_its_warp_face_on_and_edge_on(client):
    # The galaxy turns as a whole, by its inner ring: its outer rings,
    # tilted from it, stay tilted (light edge-on, motion along the line
    # of sight face-on), and its volume is that of the sky turned
    # face-on
    warped = copy.deepcopy(RENDERED)
    warped['components'][0]['tilted'] = True
    properties = dict(
        gas_vpt_vt=200, gas_posa=[30, 30, 30, 40, 50, 60],
        gas_incl=[60, 60, 60, 70, 80, 85])
    _, edge_on = render(
        client, warped, properties=properties, view='edge-on', size=64)
    assert edge_on['gas/light'].max() > 0
    _, face_on = render(
        client, warped, properties=properties, view='face-on', size=64)
    assert np.nanmax(np.abs(face_on['velocity'])) > 10


def test_a_galaxy_away_from_the_origin_is_rendered_about_it(client):
    # Its maps, its light in 3d, its extra outputs and its cube are
    # those of one at the origin
    thick = dict(
        RENDERED['components'][0], type='line_thick_disk',
        rhtraits=dict(type='sech2', zmax=4))
    seen = {}
    for x, y in ((0, 0), (343, -294)):
        request = dict(
            project='study', galaxy=dict(components=[thick]), size=32,
            properties=dict(gas_vpt_vt=200, gas_xpos=x, gas_ypos=y))
        header, maps = render(client, request['galaxy'], **{
            key: request[key] for key in ('size', 'properties')})
        assert header['centre'] == [x, y]
        views = [maps['light'], maps['velocity']]
        velocity = next(x for x in header['extras'] if x['name'] == 'vdata')
        for view, more in (
                ('volume', {}),
                ('extra', dict(name='vdata', ids=velocity['ids']))):
            response = client.post(
                f'/api/v1/views/galaxy-{view}', json=request | more)
            assert response.status_code == 200, response.text
            header, data = frames.decode(response.content)
            views.extend(frames.arrays(header, data))
        assert header['centre'] == [x, y]
        cube = client.post('/api/v1/views/galaxy-cube', json=request).json()
        assert cube['placement']['centre'] == [x, y]
        views.append(np.array(client.get(
            f"/api/v1/views/spectrum/{cube['path']}", params=dict(hdu=0)
        ).json()['values']))
        seen[x] = views
    for origin, away in zip(seen[0], seen[343], strict=True):
        assert np.nanmax(origin) > 0
        np.testing.assert_allclose(away, origin, rtol=2e-3, atol=2e-2)


def test_a_render_gives_the_systemic_velocity(client):
    # Of the gas: stars alone, of no velocities, have none
    header, _ = render(client, RENDERED, properties=dict(gas_vsys=30))
    assert header['vsys'] == 30
    header, _ = render(client, dict(components=RENDERED['components'][1:]))
    assert header['vsys'] is None


def test_a_galaxy_is_rendered_over_a_field_given(client):
    # A field 40 arcsec wide about (100, 0): the disk at the origin is
    # out of it, and one at (100, 0) is in the middle
    header, maps = render(
        client, RENDERED, size=32, field=40, centre=[100, 0])
    assert header['step'] == pytest.approx(40 / 32)
    assert np.nansum(maps['light']) == 0
    _, maps = render(
        client, RENDERED, size=32, field=40, centre=[100, 0],
        properties=dict(gas_xpos=100, stars_xpos=100))
    light = np.nan_to_num(maps['light'])
    assert np.unravel_index(light.argmax(), light.shape) in (
        (15, 15), (15, 16), (16, 15), (16, 16))


def test_the_cube_of_a_galaxy_is_rendered_and_viewed(client):
    info = client.post('/api/v1/views/galaxy-cube', json=dict(
        project='study', galaxy=RENDERED,
        properties=dict(gas_vpt_vt=200, gas_posa=0), size=48)).json()
    nx, ny, nchannels = info['shape']
    assert (nx, ny) == (48, 48) and 2 < nchannels <= 128
    assert info['unit'] == 'km/s'
    # Its channels hold the light of the gas: none at their ends, and
    # its total spectrum of two horns about 0
    spectrum = client.get(
        f"/api/v1/views/spectrum/{info['path']}", params=dict(hdu=0)).json()
    values = np.array(spectrum['values'])
    velocities = np.array(spectrum['spectral'])
    assert values[0] < 1e-3 * values.max() and values[-1] < 1e-3 * values.max()
    assert velocities[0] < -200 < 200 < velocities[-1]
    # Each horn the brightest channel on its side of 0
    below, above = velocities < 0, velocities > 0
    np.testing.assert_allclose(
        velocities[below][np.argmax(values[below])],
        -velocities[above][np.argmax(values[above])],
        atol=2 * (velocities[1] - velocities[0]))
    # Its channels and moments, as those of a cube of a file
    response = client.get(
        f"/api/v1/views/channel/{info['path']}",
        params=dict(hdu=0, channel=nchannels // 2))
    assert response.status_code == 200
    response = client.get(
        f"/api/v1/views/moments/{info['path']}", params=dict(hdu=0, snr=0))
    assert response.status_code == 200
    # Its position-velocity diagram along its major axis: the light of
    # the receding side (towards its position angle) at positive
    # velocities, that of the other at negative ones
    response = client.get(
        f"/api/v1/views/pv/{info['path']}", params=dict(hdu=0, pa=0))
    assert response.status_code == 200, response.text
    header, data = frames.decode(response.content)
    pv, = frames.arrays(header, data)
    positions = np.array(header['positions'])
    spectral = np.array(header['spectral'])
    assert pv.shape == (nchannels, len(positions))
    assert header['unit'] == 'km/s' and header['step'] == info['step'] > 0
    far = np.argmin(np.abs(positions - 12)), np.argmin(np.abs(positions + 12))
    assert spectral[np.nanargmax(pv[:, far[0]])] > 50
    assert spectral[np.nanargmax(pv[:, far[1]])] < -50
    # Where the galaxy is for it, and its rotation along that axis,
    # projected: as the light, positive on the receding side
    placement, rotation = info['placement'], info['rotation']
    assert placement['centre'] == [0, 0] and placement['posa'] == 0
    positions, velocities = (
        np.array(rotation[key]) for key in ('positions', 'velocities'))
    np.testing.assert_allclose(positions, -positions[::-1])
    assert velocities[-1] > 50 and velocities[0] < -50
    # At a redshift, its light is in its channels all the same: at the
    # velocities where its lines land (here of a frequency, radio ones)
    for line in (None, 'hi21'):
        gas = dict(RENDERED['components'][0])
        if line:
            gas['lines'] = line
        info = client.post('/api/v1/views/galaxy-cube', json=dict(
            project='study', galaxy=dict(components=[gas], redshift=0.002),
            properties=dict(gas_vpt_vt=200, gas_posa=0), size=32)).json()
        spectrum = client.get(
            f"/api/v1/views/spectrum/{info['path']}", params=dict(hdu=0)
        ).json()
        values, velocities = (
            np.array(spectrum[key]) for key in ('values', 'spectral'))
        assert max(values[0], values[-1]) < 1e-3 * values.max()
        # Its rotation lands where its light is: about the middle of
        # its spectrum, as its systemic velocity does
        middle = np.sum(values * velocities) / np.sum(values)
        width = velocities[1] - velocities[0]
        assert abs(np.mean(info['rotation']['velocities']) - middle) < width
        assert abs(info['placement']['velocity'] - middle) < width
    # A galaxy without lines has no cube
    stars = dict(components=[RENDERED['components'][1]])
    response = client.post('/api/v1/views/galaxy-cube', json=dict(
        project='study', galaxy=stars))
    assert response.status_code == 400 and 'emits lines' in response.text
    # A cube no longer kept is asked for again
    response = client.get(
        '/api/v1/views/spectrum/@render/999', params=dict(hdu=0))
    assert response.status_code == 410 and 'try again' in response.text


@pytest.mark.parametrize('galaxy, request_, message', [
    (dict(components=[]), {}, "at least one component"),
    (RENDERED, dict(properties=dict(nonsense=1)), "unknown parameters"),
    (RENDERED, dict(view='sideways'), None)])
def test_invalid_renders_are_refused(client, galaxy, request_, message):
    response = client.post('/api/v1/views/galaxy', json=dict(
        project='study', galaxy=galaxy) | request_)
    assert response.status_code in (400, 422)
    if message is not None:
        assert message in response.text
