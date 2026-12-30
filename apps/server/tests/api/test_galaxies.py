"""The routes that describe and check galaxies."""

import pathlib

import pytest

from gbkfit.cosmology import DEFAULT
from gbkfit.model.distance import KPC_PER_ARCSEC_MPC

from answers import described


def test_the_parameters_of_a_galaxy_are_described(client):
    disk = dict(
        type='line_thin_disk', rnodes=[0, 2, 4],
        rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))
    info = described(client, 'galaxy', dict(components=[disk]))
    names = [p['name'] for p in info['parameters']]
    assert {'xpos', 'ypos', 'vsys', 'posa', 'incl', 'vpt_vt'} <= set(names)
    vsys = next(p for p in info['parameters'] if p['name'] == 'vsys')
    assert vsys['unit'] == 'km s-1' and vsys['size'] == 1
    # The owner is the option that makes the parameter (see
    # Galaxy.param_owners)
    owners = {p['name']: p['owner'] for p in info['parameters']}
    assert owners['vsys'] == ['components', 0]
    assert owners['vpt_vt'] == ['components', 0, 'vptraits', 0]
    assert info['problems'] == []
    # The valid range excludes the end at 0
    rpt_s = next(p for p in info['parameters'] if p['name'] == 'rpt_s')
    assert rpt_s['valid_range'] == dict(
        min=0, max=None, is_min_exclusive=True, is_max_exclusive=False)
    # If the distance follows from the redshift, the length of an arcsec
    # is known without parameters. A galaxy that is not part of a setup
    # uses the default cosmology. The length is also known if a
    # component has a problem.
    assert info['kpc_per_arcsec'] is None
    cosmological = dict(
        components=[disk], distance=dict(type='cosmological'), redshift=0.01)
    scale = DEFAULT.angular_diameter_distance(0.01) * KPC_PER_ARCSEC_MPC
    for galaxy in (cosmological, dict(cosmological, components=[
            dict(disk, name='gas'),
            dict(disk, name='stars', rnodes=[1, 2, 4])])):
        info = described(client, 'galaxy', galaxy)
        assert info['kpc_per_arcsec'] == pytest.approx(scale)
    # A galaxy that is seen in a band
    band = dict(
        disk, type='continuum_thin_disk', vptraits=None, dptraits=None)
    assert described(client, 'galaxy', dict(components=[band]))['parameters']
    # A thick disk, whose model needs a depth axis along the line of
    # sight
    thick = dict(
        disk, type='line_thick_disk', rptraits=dict(type='exponential'),
        rhtraits=dict(type='sech2', zmax=6))
    info = described(client, 'galaxy', dict(components=[thick]))
    assert 'rht_s' in [p['name'] for p in info['parameters']]
    assert info['problems'] == []
    info = described(client, 'galaxy', dict(components=[dict(disk, rnodes=[1, 2, 4])])
    )
    assert info['parameters'] == []
    assert info['problems'][0]['path'] == ['components', 0, 'rnodes']


def test_a_value_at_a_ring_has_the_radius_of_the_ring(client):
    disk = dict(
        type='line_thin_disk', name='gas', tilted=True,
        rnodes=dict(max=5, sep=2), rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))
    point = dict(type='line_point', name='agn')
    info = described(client, 'galaxy', dict(components=[disk, point]))
    assert info['node_radii'] == [[0, 2, 4, 6], None]
    radii = {p['name']: p['radii'] for p in info['parameters']}
    assert radii['gas_posa'] == [0, 2, 4, 6]
    assert radii['gas_vsys'] is None and radii['agn_flux'] is None
    # Also of a component that has another problem; not of nodes that
    # are not valid
    info = described(client, 'galaxy', dict(components=[
        dict(disk, vptraits=dict(type='none')),
        dict(disk, name='stars', rnodes=[1, 2])]))
    assert not info['is_whole']
    assert info['node_radii'] == [[0, 2, 4, 6], None]


def test_the_nodes_of_a_spheroid_have_their_radii(client):
    bulge = dict(
        type='line_spheroid', name='bulge', rmax=20, rnodes=[0, 5, 20],
        profile=dict(type='sersic'),
        vptraits=dict(type='nw_uniform', direction='tan'),
        dptraits=dict(type='uniform'))
    info = described(client, 'galaxy', dict(components=[bulge]))
    assert info['problems'] == []
    assert info['node_radii'] == [[0, 5, 20]]
    radii = {p['name']: p['radii'] for p in info['parameters']}
    assert radii['bulge_vpt_vt'] == [0, 5, 20]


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
    whole = described(client, 'galaxy', galaxy)
    assert whole['problems'] == []
    # A part of the mass names a component that does not exist. All
    # other parts keep their parameters, with the same names and owners.
    broken = dict(galaxy, mass=[galaxy['mass'][0], dict(
        galaxy['mass'][1], component='nowhere')])
    info = described(client, 'galaxy', broken)
    assert [p['path'][:2] for p in info['problems']] == [['mass', 1]]
    assert info['parameters'] == [
        p for p in whole['parameters'] if p['owner'] != ['mass', 1]]
    # A component has a problem. The other component, the distance and
    # the halo keep their parameters.
    bad = dict(disk, name='stars', rnodes=[1, 2, 4])
    info = described(client, 'galaxy', dict(galaxy, components=[
            galaxy['components'][0], bad]))
    owners = {p['name']: p['owner'] for p in info['parameters']}
    assert owners['gas_vpt_vt'] == ['components', 0, 'vptraits', 0]
    assert owners['mass_halo_c'] == ['mass', 0]
    # `key` is the name of a parameter within its component or its part
    # of the mass
    keys = {p['name']: p['key'] for p in info['parameters']}
    assert keys['gas_vpt_vt'] == 'vpt_vt'
    assert keys['mass_halo_c'] == 'c'
    assert keys['distance'] == 'distance'
    assert 'distance' in owners
    assert not any(name.startswith('stars_') for name in owners)


def test_a_galaxy_with_two_problems_in_its_mass_keeps_its_distance(client):
    # Only the problem of the halo is reported. The problem of the
    # traced disk is found when the disk is made with its component. The
    # bulge needs the mass, so the distance is made with the parts of
    # the mass that work.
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
    info = described(client, 'galaxy', galaxy)
    assert [p['path'][:2] for p in info['problems']] == [['mass', 0]]
    owners = {p['name']: p['owner'] for p in info['parameters']}
    assert owners['distance'] == ['distance']
    assert owners['gas_vpt_vt'] == ['components', 0, 'vptraits', 0]
    assert any(owner[:2] == ['components', 1] for owner in owners.values())


def test_a_galaxy_is_checked_at_the_values_of_its_parameters(client):
    # A Gaussian layer that is cut at 4 arcsec
    galaxy = dict(components=[dict(
        type='line_thick_disk', rnodes=[0, 5, 10],
        rptraits=[dict(type='exponential')],
        rhtraits=[dict(type='gauss', zmax=4)],
        vptraits=[dict(type='arctan', direction='tan')],
        dptraits=[dict(type='uniform')])])

    def problems(**values):
        return described(
            client, 'galaxy-values', galaxy, values=values)['problems']
    assert problems(rht_s=1) == []
    [problem] = problems(rht_s=4)
    assert problem['severity'] == 'warning'
    assert problem['path'] == ['components', 0, 'rhtraits', 0, 'zmax']
    assert problem['message'] == (
        'the largest height cuts 32% of the density · raise it to 11 arcsec')
    # An invalid value is reported elsewhere
    assert problems(rht_s='wide') == []


def test_a_galaxy_says_which_components_its_mass_moves(client):
    # A disk with its own rotation is not moved by the mass. If the
    # galaxy has an error, the moved components are not known.
    def disk(name, **velocity):
        return dict(
            type='line_thin_disk', name=name, loose=False, tilted=False,
            rnodes=[0, 1, 2], rptraits=dict(type='exponential'),
            vptraits=velocity, dptraits=dict(type='uniform'))

    def moved(*components):
        galaxy = dict(
            components=list(components), distance=dict(type='parameter'),
            mass=[dict(type='halo', name='dark', profile=dict(type='nfw'))])
        return described(client, 'galaxy', galaxy)['moved_by_mass']
    own = disk('gas', type='arctan', direction='tan')
    assert moved(own, disk('stars', type='mass')) == [1]
    assert moved(own) == []
    assert moved(own, disk('stars', type='nothing')) is None


def test_a_galaxy_may_name_a_driver_and_the_lines_of_the_setups(
        client, root):
    # A setup of the project declares the line mgii2796. The galaxy uses
    # this line and names a driver.
    pathlib.Path(root, 'study/setups').mkdir(exist_ok=True)
    pathlib.Path(root, 'study/setups/mg.yaml').write_text(
        "lines: {mgii2796: 2796.35 Angstrom}\n", encoding='utf-8')
    disk = dict(
        type='line_thin_disk', rnodes=[0, 2, 4],
        rptraits=dict(type='exponential'),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'), lines=['mgii2796'])
    info = described(client, 'galaxy', dict(driver='gpu', components=[disk]))
    assert info['problems'] == [] and info['parameters']
