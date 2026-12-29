"""The routes that describe and check galaxies."""

import pathlib

import pytest

from gbkfit.cosmology import DEFAULT
from gbkfit.model.distance import KPC_PER_ARCSEC_MPC


def test_the_parameters_of_a_galaxy_are_described(client):
    disk = dict(
        type='line_thin_disk', rnodes=[0, 2, 4],
        rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=dict(components=[disk]))).json()
    names = [p['name'] for p in info['parameters']]
    assert {'xpos', 'ypos', 'vsys', 'posa', 'incl', 'vpt_vt'} <= set(names)
    vsys = next(p for p in info['parameters'] if p['name'] == 'vsys')
    assert vsys['unit'] == 'km / s' and vsys['size'] == 1
    # Each with the option that makes it (see Galaxy.param_owners)
    owners = {p['name']: p['owner'] for p in info['parameters']}
    assert owners['vsys'] == ['components', 0]
    assert owners['vpt_vt'] == ['components', 0, 'vptraits', 0]
    assert info['problems'] == []
    # And its valid range, with the ends it leaves out
    rpt_s = next(p for p in info['parameters'] if p['name'] == 'rpt_s')
    assert rpt_s['range'] == dict(
        min=0, max=None, min_exclusive=True, max_exclusive=False)
    # The length of an arcsec at a distance of no parameters: from the
    # redshift, in the default cosmology (of a galaxy drawn alone); a
    # broken galaxy keeps it
    assert info['kpc_per_arcsec'] is None
    cosmological = dict(
        components=[disk], distance=dict(type='cosmological'), redshift=0.01)
    scale = DEFAULT.angular_diameter_distance(0.01) * KPC_PER_ARCSEC_MPC
    for galaxy in (cosmological, dict(cosmological, components=[
            dict(disk, name='gas'),
            dict(disk, name='stars', rnodes=[1, 2, 4])])):
        info = client.post('/api/v1/parameters', json=dict(
            project='study', galaxy=galaxy)).json()
        assert info['kpc_per_arcsec'] == pytest.approx(scale)
    # A galaxy of a band, seen in an image; one with problems
    band = dict(
        disk, type='continuum_thin_disk', vptraits=None, dptraits=None)
    assert client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=dict(components=[band]))).json()['parameters']
    # A thick disk, which needs a line of sight with a depth axis
    thick = dict(
        disk, type='line_thick_disk', rptraits=dict(type='exponential'),
        rhtraits=dict(type='sech2', zmax=6))
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=dict(components=[thick]))).json()
    assert 'rht_s' in [p['name'] for p in info['parameters']]
    assert info['problems'] == []
    info = client.post('/api/v1/parameters', json=dict(
        project='study',
        galaxy=dict(components=[dict(disk, rnodes=[1, 2, 4])])
    )).json()
    assert info['parameters'] == []
    assert info['problems'][0]['path'] == ['components', 0, 'rnodes']


def test_a_problem_in_a_part_of_a_galaxy_keeps_the_parameters_of_the_others(
        client):
    disk = dict(
        type='line_thin_disk', rnodes=[0, 2, 4],
        rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))
    galaxy = dict(
        components=[dict(disk, name='gas'), dict(disk, name='stars')],
        distance=dict(type='parameter'),
        mass=[dict(type='halo', name='halo', profile=dict(type='nfw')),
              dict(type='traced_disk', name='gas', component='gas')])
    whole = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=galaxy)).json()
    assert whole['problems'] == []
    # A part of the mass that follows no component: the galaxy is not
    # made, but its other parts are, each on its own, with the same
    # names and the paths of their options in the whole galaxy
    broken = dict(galaxy, mass=[galaxy['mass'][0], dict(
        galaxy['mass'][1], component='nowhere')])
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=broken)).json()
    assert [p['path'][:2] for p in info['problems']] == [['mass', 1]]
    assert info['parameters'] == [
        p for p in whole['parameters'] if p['owner'] != ['mass', 1]]
    # A component with a problem: the other one, the distance and the
    # halo
    bad = dict(disk, name='stars', rnodes=[1, 2, 4])
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=dict(galaxy, components=[
            galaxy['components'][0], bad]))).json()
    owners = {p['name']: p['owner'] for p in info['parameters']}
    assert owners['gas_vpt_vt'] == ['components', 0, 'vptraits', 0]
    assert owners['mass_halo_c'] == ['mass', 0]
    assert 'distance' in owners
    assert not any(name.startswith('stars_') for name in owners)


def test_a_galaxy_with_two_problems_in_its_mass_keeps_its_distance(client):
    # Only the problem of the halo is told; that of the traced disk is
    # found when it is made with its component. The bulge needs the
    # mass, so the distance is made with the mass that works.
    disk = dict(
        type='line_thin_disk', name='gas', rnodes=[0, 2, 4],
        rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))
    bulge = dict(
        type='continuum_jeans_spheroid', name='bulge', rmax=3,
        profile=dict(type='sersic'), shape=dict(type='flattened'),
        alignment='cylindrical')
    galaxy = dict(
        components=[disk, bulge], distance=dict(type='parameter'),
        mass=[
            dict(type='halo', name='halo', profile=dict(type='nfw'),
                 baryons=['gas']),
            dict(type='traced_disk', name='gas', component='gas',
                 vertical=dict(type='component', component='gas')),
            dict(type='traced_spheroid', name='bulge',
                 component='bulge')])
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=galaxy)).json()
    assert [p['path'][:2] for p in info['problems']] == [['mass', 0]]
    owners = {p['name']: p['owner'] for p in info['parameters']}
    assert owners['distance'] == ['distance']
    assert owners['gas_vpt_vt'] == ['components', 0, 'vptraits', 0]
    assert any(owner[:2] == ['components', 1] for owner in owners.values())


def test_a_galaxy_is_checked_at_the_values_of_its_parameters(client):
    # A Gaussian layer of a dispersion of 4 arcsec, cut at 4
    galaxy = dict(components=[dict(
        type='line_thick_disk', rnodes=[0, 5, 10],
        rptraits=[dict(type='exponential')],
        rhtraits=[dict(type='gauss', zmax=4)],
        vptraits=[dict(type='arctan', direction='tan')],
        dptraits=[dict(type='uniform')])])

    def problems(**properties):
        response = client.post('/api/v1/galaxies/check-values', json=dict(
            project='study', galaxy=galaxy, properties=properties))
        return response.json()
    assert problems(rht_s=1) == []
    [problem] = problems(rht_s=4)
    assert problem['severity'] == 'warning'
    assert problem['path'] == ['components', 0, 'rhtraits', 0, 'zmax']
    assert problem['message'] == (
        'the largest height cuts 32% of the density · raise it to 11 arcsec')
    # Values that are not valid are those of others to say
    assert problems(rht_s='wide') == []


def test_a_galaxy_says_which_components_its_mass_moves(client):
    # Not a disk of a rotation of its own, whatever holds its thickness;
    # none is known of a galaxy that is not whole
    def disk(name, **velocity):
        return dict(
            type='line_thin_disk', name=name, loose=False, tilted=False,
            rnodes=[0, 1, 2], rptraits=dict(type='exponential'),
            vptraits=velocity, dptraits=dict(type='uniform'))

    def moved(*components):
        galaxy = dict(
            components=list(components), distance=dict(type='parameter'),
            mass=[dict(type='halo', name='dark', profile=dict(type='nfw'))])
        return client.post('/api/v1/parameters', json=dict(
            project='study', galaxy=galaxy)).json()['moved_by_mass']
    own = disk('gas', type='arctan', direction='tan')
    assert moved(own, disk('stars', type='mass')) == [1]
    assert moved(own) == []
    assert moved(own, disk('stars', type='nothing')) is None


def test_a_galaxy_may_name_a_driver_and_the_lines_of_the_setups(
        client, root):
    # The setups of the project declare the line; one places it on a
    # driver
    pathlib.Path(root, 'study/setups').mkdir(exist_ok=True)
    pathlib.Path(root, 'study/setups/mg.yaml').write_text(
        "lines: {mgii2796: 2796.35 Angstrom}\n", encoding='utf-8')
    disk = dict(
        type='line_thin_disk', rnodes=[0, 2, 4],
        rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'), lines=['mgii2796'])
    info = client.post('/api/v1/parameters', json=dict(
        project='study', galaxy=dict(driver='gpu', components=[disk]))).json()
    assert info['problems'] == [] and info['parameters']
