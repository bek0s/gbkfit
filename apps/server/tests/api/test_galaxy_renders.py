"""
The routes that draw galaxies through ideal observations: maps, curves,
masses, and extra outputs. The light in 3D and its slices are in
test_galaxy_light.py.
"""

import copy

import numpy as np
import pytest

from gbkfit_server.api import openapi
from gbkfit_server.drawing import pixels

import pieces
from answers import described, evaluated, read_arrays, rendered
from builders import RENDERED


def drawn(client, galaxy, **more):
    """Return the header and the maps of a galaxy."""
    return read_arrays(rendered(client, 'galaxy-maps', galaxy, **more))


def light_of(maps, *components):
    """Return the sum of the light of some components."""
    return sum(maps[f'{name}/surface_brightness'] for name in components)


def drawn_curves(client, galaxy, **values):
    """
    Return the curves of a galaxy, and the values of each curve by
    family, component and direction.
    """
    response = rendered(client, 'galaxy-curves', galaxy, values=values)
    assert response.status_code == 200, response.text
    drawn = response.json()
    return drawn, {
        (curve['family'], curve['component'], curve['direction']):
            curve['values'] for curve in drawn['curves']}


def test_dust_dims_a_galaxy_in_its_band(client):
    # Dust dims stars in the first of their bands, or in V if they have
    # no bands. It dims them less in the infrared.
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
        _, maps = drawn(client, dict(
            components=[stars | bands, dust]), values=properties, size=32)
        return np.nansum(maps['surface_brightness'])
    red = dict(name='K', wavelength='2.2 um')
    green = dict(name='V', wavelength='0.55 um')
    assert light() == pytest.approx(light(bands=[green, red]))
    assert light(bands=[red, green]) > 1.2 * light()


def test_a_galaxy_gives_the_scales_of_its_halos(client):
    galaxy = dict(distance=dict(type='parameter'), mass=[dict(
        type='halo', name='dark', profile=dict(
            type='nfw', parameterisation='velocity_concentration'))])
    curves, _ = drawn_curves(
        client, galaxy, distance=10, mass_dark_v=150, mass_dark_c=10)
    scales = {scale['name']: scale for scale in curves['mass_scales']}
    assert scales['v200c_dark']['value'] == pytest.approx(150)
    assert scales['v200c_dark']['component'] == 'dark'
    assert scales['v200c_dark']['radius'] is None
    assert scales['v200c_dark']['error'] is None
    assert scales['r200c_dark']['value'] \
        == pytest.approx(10 * scales['rs_dark']['value'])
    assert scales['m200c_dark']['unit'] == 'solMass'


def test_a_galaxy_gives_the_masses_that_follow_its_components(client):
    # The gas has the density 5 exp(-R / 2) in the units of the data,
    # with R in arcsec and a last ring at 8. One unit is 1e6 Msun/kpc^2.
    # The mass counts up to the last ring.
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
    curves, _ = drawn_curves(
        client, galaxy, distance=10, mass_hi_upsilon=1e6,
        **{f'gas_{name}': value for name, value in gas.items()})
    (scale,) = curves['mass_scales']
    assert (scale['component'], scale['name'], scale['radius']) == (
        'hi', 'mass_hi', 8)
    kpc = 10e3 * np.radians(1 / 3600)
    assert scale['unit'] == 'solMass'
    assert scale['value'] == pytest.approx(
        5e6 * 2 * np.pi * (2 * kpc) ** 2 * (1 - 5 * np.exp(-4)), rel=1e-3)


def test_a_galaxy_of_mass_alone_is_described_and_drawn(client):
    # A galaxy whose rotation curve is fitted. It emits no light.
    galaxy = dict(distance=dict(type='parameter'), mass=[dict(
        type='disk', name='disk', surface=dict(type='exponential'),
        vertical=dict(type='thin'))])
    info = described(client, 'galaxy', galaxy)
    assert {p['name'] for p in info['parameters']} == {
        'distance', 'mass_disk_log_m', 'mass_disk_rd'}
    assert info['problems'] == [] and info['is_whole']
    # The curves of the mass reach 30 kpc. There are no maps.
    values = dict(distance=10, mass_disk_log_m=10, mass_disk_rd=3)
    header, maps = drawn(client, galaxy, values=values, size=64)
    assert maps == {} and header['maps'] == header['extras'] == []
    curves, by_name = drawn_curves(client, galaxy, **values)
    assert {('vcirc', None, None), ('vcirc', 'disk', None),
            ('mass', None, None)} <= set(by_name)
    # They come with the length of an arcsec at the distance
    kpc = 10e3 * np.pi / 648000
    assert np.isclose(curves['kpc_per_arcsec'], kpc)
    assert np.isclose(curves['radii'][-1] * kpc, 30)
    assert max(by_name['vcirc', None, None]) > 50
    # There is no light to draw in 3D
    for kind in ('light', 'slices'):
        response = rendered(client, f'galaxy-{kind}', galaxy, size=32)
        assert response.status_code == 422
        assert 'no component that emits light' in response.text


def test_a_render_takes_keys_that_select_elements(client):
    # The keys can have slices and ties, as in parameter files. Here the
    # inner rings of a warp are tied to another disk.
    warped = copy.deepcopy(RENDERED)
    warped['components'][0]['tilted'] = True
    _, sliced = drawn(client, warped, values={
        'gas_vpt_vt': 200, 'stars_posa': 30, 'gas_posa[0:3]': 'stars_posa',
        'gas_posa[3:]': 40}, size=32)
    _, plain = drawn(client, warped, values=dict(
        gas_vpt_vt=200, stars_posa=30, gas_posa=[30, 30, 30, 40, 40, 40]),
        size=32)
    for name in plain:
        np.testing.assert_array_equal(sliced[name], plain[name])


def test_a_galaxy_is_rendered_as_it_is_built(client):
    values = dict(gas_vpt_vt=200, gas_posa=0)
    header, maps = drawn(client, RENDERED, values=values, size=64)
    still = dict(surface_brightness=None)
    moving = still | dict.fromkeys(
        ('velocity', 'velocity_x', 'velocity_y', 'dispersion'), 'km s-1')
    assert {(map_['component'], map_['quantity'], map_['unit'])
            for map_ in header['maps']} == {
        (component, quantity, unit) for component, own in (
            (None, moving), ('gas', moving), ('stars', still))
        for quantity, unit in own.items()}
    assert 'stars/velocity' not in maps
    assert maps['surface_brightness'].shape == (64, 64)
    # The field has a margin around the largest radius of 10 arcsec
    assert header['size'] * header['pixel_scale'] > 20
    # The total light is the sum of both disks, and the rotation is
    # symmetric about the centre
    np.testing.assert_allclose(
        maps['surface_brightness'], light_of(maps, 'gas', 'stars'),
        rtol=1e-5)
    velocity = maps['velocity']
    assert np.nanmax(velocity) > 50
    np.testing.assert_allclose(
        np.nanmax(velocity), -np.nanmin(velocity), rtol=0.05)
    # The gas disk has curves of its rotation and its dispersion
    curves, by_name = drawn_curves(client, RENDERED, **values)
    rotation = by_name['rotation', 'gas', None]
    assert len(rotation) == len(curves['radii']) and rotation[-1] > 100
    assert curves['problems'] == []
    assert curves['kpc_per_arcsec'] is None


# A rotating spheroid of stars, seen in a band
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
    # The velocities of stars come from a cube of their velocity
    # distribution (LOSVD). The spheroid is drawn beside gas and stars
    # without velocities, or alone and without a name.
    prefix = '' if name == 'component0' else f'{name}_'
    _, maps = drawn(
        client, galaxy, values={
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
            maps['surface_brightness'],
            light_of(maps, 'gas', 'stars', 'bulge'), rtol=1e-5)


def test_a_galaxy_of_a_named_line_is_rendered(client):
    # The name of the line gives the rest frequency of the cube
    gas = dict(RENDERED['components'][0], lines='hi21')
    _, maps = drawn(
        client, dict(components=[gas]), values=dict(gas_vpt_vt=200),
        size=32)
    assert np.nanmax(maps['gas/velocity']) > 0


def test_the_curves_of_a_disk_are_along_each_direction(client):
    # A disk has a curve of its speed for each direction of its velocity
    # traits, and a curve of its density
    gas = dict(RENDERED['components'][0], vptraits=[
        dict(type='arctan', direction='tan'),
        dict(type='uniform', direction='rad')])
    drawn, curves = drawn_curves(
        client, dict(components=[gas]), gas_vpt_vt=200, gas_vpt2_vr=-8)
    assert set(curves) == {
        ('rotation', 'gas', None), ('density', 'gas', None),
        ('dispersion', 'gas', None), ('speed', 'gas', 'tan'),
        ('speed', 'gas', 'rad'), ('orientation', 'gas', 'posa'),
        ('orientation', 'gas', 'incl')}
    assert {curve['family']: curve['unit'] for curve in drawn['curves']} \
        == dict(rotation='km s-1', speed='km s-1', dispersion='km s-1',
                density=None, orientation='deg')
    radial = curves['speed', 'gas', 'rad']
    assert radial == pytest.approx([-8] * len(drawn['radii']))
    assert curves['speed', 'gas', 'tan'] == pytest.approx(
        curves['rotation', 'gas', None])
    # The position angle and the inclination are curves too
    incl = curves['orientation', 'gas', 'incl']
    assert incl == pytest.approx([incl[0]] * len(incl))


def test_the_contract_says_what_every_curve_is(client):
    galaxy = RENDERED | dict(distance=dict(type='parameter'), mass=[dict(
        type='halo', name='dark', profile=dict(
            type='nfw', parameterisation='velocity_concentration'))])
    _, curves = drawn_curves(
        client, galaxy, distance=10, mass_dark_v=150, mass_dark_c=10)
    text = openapi()['info']['description']
    [table] = [part for part in text.split('\n\n') if '| `family`' in part]
    assert {family for family, *_ in curves} == {
        line.split('`')[1] for line in table.splitlines()[2:]}


def test_a_dusty_galaxy_is_rendered_as_its_dust_dims_it(client):
    # Seen edge-on, the dust hides the light behind it, most of all in
    # the middle
    disk = dict(rnodes=dict(max=10, sep=2),
                rptraits=dict(type='exponential'),
                rhtraits=dict(type='sech2', zmax=4))
    stars = dict(disk, type='continuum_thick_disk', name='stars')
    dust = dict(disk, type='dust_thick_disk', name='dust')
    values = dict(stars_rpt_s=4, stars_rht_s=1)
    _, bare = drawn(
        client, dict(components=[stars]), view='edge-on', size=32,
        values=values)
    _, dusty = drawn(
        client, dict(components=[stars, dust]), view='edge-on', size=32,
        values=values | dict(dust_rpt_a=1, dust_rpt_s=4, dust_rht_s=0.5))
    passed = dusty['surface_brightness'][16] / bare['surface_brightness'][16]
    assert np.all(passed < 0.95) and passed[16] < 0.7
    assert passed[16] < passed[1]
    np.testing.assert_array_equal(dusty['surface_brightness'], dusty['stars/surface_brightness'])


def test_the_extra_outputs_of_a_galaxy_are_listed_and_rendered(client):
    header, _ = drawn(
        client, RENDERED, values=dict(gas_vpt_vt=200), size=32)
    velocity = next(
        x for x in header['extras']
        if x['name'] == 'vdata' and x['ids'].get('component') == 'gas')
    assert velocity['title'] and velocity['ndim'] == 2
    extra, arrays = read_arrays(rendered(
        client, 'galaxy-extra', RENDERED, values=dict(gas_vpt_vt=200),
        size=32, name='vdata', ids=velocity['ids']))
    assert arrays['values'].shape == (32, 32)
    assert extra['output'] == velocity
    assert velocity['quantity'] == 'velocity'
    # A component that was removed or renamed
    response = rendered(
        client, 'galaxy-extra', RENDERED, size=32, name='vdata',
        ids=velocity['ids'] | dict(component='other'))
    assert response.status_code == 422
    assert response.json()['detail'] == (
        "the galaxy has no output vdata of other")


def test_a_galaxy_with_a_name_is_drawn_as_one_without(client):
    def arrays_of(name):
        """The arrays of all the drawings of the galaxy."""
        of = dict(size=32, values=dict(gas_vpt_vt=200))
        galaxy = RENDERED | name
        header, maps = drawn(client, galaxy, **of)
        _, turned = drawn(client, galaxy, view='face-on', **of)
        _, light = read_arrays(rendered(client, 'galaxy-light', galaxy, **of))
        _, slices = read_arrays(rendered(
            client, 'galaxy-slices', galaxy, **of))
        # The extra outputs say the name of the galaxy in their ids
        velocity = next(x for x in header['extras'] if x['name'] == 'vdata')
        _, extra = read_arrays(rendered(
            client, 'galaxy-extra', galaxy, name='vdata',
            ids=velocity['ids'], **of))
        return [
            (name, array)
            for arrays in (maps, turned, light, slices, extra)
            for name, array in arrays.items()]
    plain = arrays_of({})
    named = arrays_of(dict(name='north'))
    assert [name for name, _ in named] == [name for name, _ in plain]
    for (_, array), (_, other) in zip(named, plain, strict=True):
        np.testing.assert_array_equal(array, other)


# A galaxy of a thick disk, 20 arcsec wide
THICK = dict(components=[RENDERED['components'][0] | dict(
    type='line_thick_disk', rhtraits=dict(type='sech2', zmax=4))])


@pytest.mark.parametrize('clouds', [
    {}, dict(clouds=dict(type='fixed_count', nclouds=5000))])
def test_the_maps_of_a_galaxy_do_not_depend_on_the_strips(
        client, monkeypatch, clouds):
    # Each strip is as deep as the whole field, and has the same clouds
    galaxy = dict(components=[THICK['components'][0] | clouds])
    of = dict(size=32, values=dict(gas_vpt_vt=200, gas_incl=70))

    def arrays():
        header, maps = drawn(client, galaxy, **of)
        ids = header['extras'][0]['ids']
        _, extra = read_arrays(rendered(
            client, 'galaxy-extra', galaxy, name='vzdata', ids=ids, **of))
        return maps | extra
    whole = arrays()
    # Strips of 5 rows, and one of the last 2
    monkeypatch.setattr(pixels, '_STRIP_VOXELS', 5.5 * 32 * 32 * 2 ** 0.5)
    strips = arrays()
    assert list(strips) == list(whole)
    for name, values in whole.items():
        np.testing.assert_allclose(
            strips[name], values, rtol=1e-4,
            atol=1e-5 * np.nanmax(np.abs(values)), err_msg=name)


def test_a_part_of_an_inclined_galaxy_has_all_its_light(client):
    # The disk reaches far in front of a small field and behind it
    of = dict(values=dict(gas_rpt_s=5, gas_rht_s=1, gas_incl=80))
    header, whole = drawn(client, THICK, size=92, **of)
    width = header['size'] * header['pixel_scale']
    _, part = drawn(client, THICK, size=23, field_width=width / 4, **of)
    # The pixels of both have the same size
    middle = slice(92 // 2 - 23 // 2, 92 // 2 + 23 // 2)
    light = whole['surface_brightness'][middle, middle].sum()
    assert part['surface_brightness'].sum() == pytest.approx(light, rel=0.1)


def test_an_extra_output_with_depth_is_projected_as_the_maps_are(client):
    # Two disks of gas behind dust. Light is summed along the line of
    # sight. Velocities and dispersions are means.
    thick = dict(rhtraits=dict(type='sech2', zmax=4))
    gas = RENDERED['components'][0] | thick | dict(
        type='line_thick_disk', lines=['halpha'])
    galaxy = dict(components=[gas, gas | dict(name='outer'), dict(
        type='dust_thick_disk', name='dust', law=dict(type='ccm'),
        loose=False, tilted=False, rnodes=[0, 2, 4, 6, 8],
        rptraits=dict(type='exponential')) | thick])
    of = dict(size=32, values=dict(
        gas_vpt_vt=200, outer_vpt_vt=100, outer_rpt_s=4, dust_xpos=0,
        dust_ypos=0, dust_posa=0, dust_incl=60, dust_rpt_a=1, dust_rpt_s=2,
        dust_rht_s=0.3))
    header, maps = drawn(client, galaxy, **of)
    outputs = {
        (output['ids'].get('component'), output['name']): output
        for output in header['extras']}
    assert {output['ndim'] for output in outputs.values()} == {2}

    def extra(component, name):
        output = outputs[component, name]
        answer, arrays = read_arrays(rendered(
            client, 'galaxy-extra', galaxy, **of, name=name,
            ids=output['ids']))
        assert answer['output'] == output
        return output['quantity'], arrays['values']
    for (component, name), (quantity, map_) in {
            ('gas', 'obdata'): ('light', 'gas/surface_brightness'),
            ('gas', 'vdata'): ('velocity', 'gas/velocity'),
            ('outer', 'vxdata'): ('velocity', 'outer/velocity_x'),
            ('gas', 'ddata'): ('dispersion', 'gas/dispersion'),
            (None, 'total_obdata'): ('light', 'surface_brightness'),
            (None, 'total_vydata'): ('velocity', 'velocity_y')}.items():
        told, values = extra(component, name)
        assert told == quantity
        np.testing.assert_allclose(
            values, maps[map_], rtol=1e-2, atol=1e-2, err_msg=name)
    assert np.nanmax(maps['gas/velocity']) > 50
    told, depth = extra('dust', 'odata')
    assert told == 'optical_depth' and depth.shape == (32, 32)
    assert depth.max() > 0


def test_a_galaxy_is_rendered_face_on_and_edge_on(client):
    _, face_on = drawn(
        client, RENDERED, values=dict(gas_vpt_vt=200), view='face-on',
        size=64)
    # Seen face-on, the gas moves in the plane of the sky and not along
    # the line of sight
    assert np.nanmax(np.abs(face_on['velocity'])) < 1e-3
    assert np.nanmax(np.hypot(face_on['velocity_x'], face_on['velocity_y'])) > 100
    _, edge_on = drawn(client, RENDERED, view='edge-on', size=64)
    # A thin disk seen edge-on has no light
    assert np.all(edge_on['gas/surface_brightness'] == 0)


def test_a_warped_disk_keeps_its_warp_face_on_and_edge_on(client):
    # The view turns the galaxy as a whole, so that its inner ring is
    # face-on or edge-on. The outer rings stay tilted relative to the
    # inner ring. Edge-on they still have light, and face-on they still
    # move along the line of sight.
    warped = copy.deepcopy(RENDERED)
    warped['components'][0]['tilted'] = True
    properties = dict(
        gas_vpt_vt=200, gas_posa=[30, 30, 30, 40, 50, 60],
        gas_incl=[60, 60, 60, 70, 80, 85])
    _, edge_on = drawn(
        client, warped, values=properties, view='edge-on', size=64)
    assert edge_on['gas/surface_brightness'].max() > 0
    _, face_on = drawn(
        client, warped, values=properties, view='face-on', size=64)
    assert np.nanmax(np.abs(face_on['velocity'])) > 10


def test_a_galaxy_away_from_the_origin_is_rendered_about_it(client):
    # The maps, the slices, the extra outputs and the cube are the
    # same as for a galaxy at the origin
    thick = dict(
        RENDERED['components'][0], type='line_thick_disk',
        rhtraits=dict(type='sech2', zmax=4))
    seen = {}
    for x, y in ((0, 0), (343, -294)):
        galaxy = dict(components=[thick])
        of = dict(
            size=32, values=dict(gas_vpt_vt=200, gas_xpos=x, gas_ypos=y))
        header, maps = drawn(client, galaxy, **of)
        assert header['centre'] == [x, y]
        views = [maps['surface_brightness'], maps['velocity']]
        velocity = next(x for x in header['extras'] if x['name'] == 'vdata')
        for view, more in (
                ('slices', {}),
                ('extra', dict(name='vdata', ids=velocity['ids']))):
            header, arrays = read_arrays(rendered(
                client, f'galaxy-{view}', galaxy, **of, **more))
            views.extend(arrays.values())
        assert header['centre'] == [x, y]
        cube, _ = evaluated(client, dict(
            kind='galaxy', project='study', content=galaxy, **of), dict(
            view='spectra', kinds=['model'], region=dict(kind='field')))
        assert cube['placement']['centre'] == [x, y]
        views.append(np.array(cube['views'][0]['spectra'][0]['values']))
        seen[x] = views
    for origin, away in zip(seen[0], seen[343], strict=True):
        assert np.nanmax(origin) > 0
        np.testing.assert_allclose(away, origin, rtol=2e-3, atol=2e-2)


def test_a_galaxy_by_its_name_has_the_values_it_is_saved_with(client):
    # The systemic velocity is a free parameter, whose value is the
    # start of a fit. The position angle is measured from north through
    # east to the receding side.
    disk = dict(components=[
        {k: v for k, v in RENDERED['components'][0].items() if k != 'name'}])
    assert pieces.create(client, 'galaxies', 'spun', disk, dict(
        vsys=dict(value=513, min=400, max=600), posa=226, incl=60,
        rpt_s=2, vpt_vt=100)).status_code == 201

    def receding(**values):
        # Return the systemic velocity and the direction on the sky in
        # which the receding light lies. x is to the west and y to the
        # north.
        view, maps = drawn(client, 'spun', values=values, size=64)
        y, x = np.mgrid[:64, :64] - 31.5
        fast = np.nan_to_num(
            maps['velocity'] - view['systemic_velocity']).clip(0)
        return view['systemic_velocity'], np.degrees(np.arctan2(
            -(fast * x).sum(), (fast * y).sum())) % 360
    assert receding() == pytest.approx((513, 226), abs=2)
    # A given value replaces only the saved value of the same parameter
    assert receding(posa=30) == pytest.approx((513, 30), abs=2)
    # The curves use the saved values too
    _, curves = drawn_curves(client, 'spun')
    assert set(curves['orientation', None, 'posa']) == {226}


def test_a_render_gives_the_systemic_velocity(client):
    # The gas gives the systemic velocity. Stars without velocities have
    # none.
    header, _ = drawn(client, RENDERED, values=dict(gas_vsys=30))
    assert header['systemic_velocity'] == 30
    header, _ = drawn(client, dict(components=RENDERED['components'][1:]))
    assert header['systemic_velocity'] is None


def test_a_galaxy_is_rendered_over_a_field_given(client):
    # The field is 40 arcsec wide and centred at (100, 0). A disk at the
    # origin lies outside it, and a disk at (100, 0) in its middle.
    header, maps = drawn(
        client, RENDERED, size=32, field_width=40, centre=[100, 0])
    assert header['pixel_scale'] == pytest.approx(40 / 32)
    assert np.nansum(maps['surface_brightness']) == 0
    _, maps = drawn(
        client, RENDERED, size=32, field_width=40, centre=[100, 0],
        values=dict(gas_xpos=100, stars_xpos=100))
    light = np.nan_to_num(maps['surface_brightness'])
    assert np.unravel_index(light.argmax(), light.shape) in (
        (15, 15), (15, 16), (16, 15), (16, 16))


@pytest.mark.parametrize('galaxy, request_, message', [
    (dict(components=[]), {}, "at least one component"),
    (RENDERED, dict(values=dict(nonsense=1)), "unknown parameters"),
    (RENDERED, dict(view='sideways'), None)])
def test_invalid_renders_are_refused(client, galaxy, request_, message):
    response = rendered(client, 'galaxy-maps', galaxy, **request_)
    assert response.status_code == 422
    if message is not None:
        assert message in response.text
