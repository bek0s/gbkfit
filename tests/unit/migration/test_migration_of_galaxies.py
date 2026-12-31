"""
Tests for the migration of what was said of the components of galaxies
(see gbkfit.migration).
"""

import copy

import pytest
import ruamel.yaml

from gbkfit import migration, project
from gbkfit.config import FORMAT_VERSION
from gbkfit.model import galaxy_parser
from gbkfit.params import ParamSpace
from support.migration import rewritten


yaml = ruamel.yaml.YAML(typ='safe')


# The current version of the format
VERSION = FORMAT_VERSION


def test_the_old_disk_types_are_migrated():
    thick = dict(ptraits=dict(type='exponential'), htraits=dict(type='one'))
    components = [
        dict(type='smdisk', name='a'),
        dict(type='mcdisk', name='b', cflux=1e-3, seed=2, density=thick),
        dict(type='smcone', name='c')]
    migration.migrate(dict(galaxies=[dict(components=components)]), 1)
    assert [c['type'] for c in components] == [
        'thin_disk', 'thick_disk', 'cone']
    assert components[1] == dict(
        type='thick_disk', name='b',
        clouds=dict(type='fixed_flux', cflux=1e-3, seed=2),
        rptraits=thick['ptraits'], rhtraits=thick['htraits'])


def test_clouds_of_a_cflux_are_of_a_fixed_flux():
    clouds = dict(cflux=1e-3, seed=2)
    config = dict(galaxies=[dict(components=[dict(
        type='line_thick_disk', clouds=clouds)])])
    changes = migration.migrate(config, 31)
    assert clouds == dict(type='fixed_flux', cflux=1e-3, seed=2)
    assert list(clouds) == ['type', 'cflux', 'seed']
    assert changes[0].path == ['galaxies', 0, 'components', 0, 'clouds']
    assert "sampling 'random'" in changes[0].message


@pytest.mark.parametrize('components, owns', [
    # Several components, a named one, a warped one; not one of the
    # galaxy alone, whose parameters keep their names
    ([dict(type='disk', name='a'), dict(type='point', name='b')],
     [True, True]),
    ([dict(type='disk', name='a')], [True]),
    ([dict(type='disk', tilted=True)], [True]),
    ([dict(type='disk', loose=False)], [False]),
    ([dict(type='disk', name='a', geometry='g')], [False])])
def test_old_components_keep_their_own_geometries(components, owns):
    # The rule of version 2 alone: that of version 4 removes geometry
    migration.v2.OwnGeometries().rewrite(
        dict(galaxies=[dict(components=components)]))
    assert [c.get('geometry') == 'own' for c in components] == owns


def test_components_of_version_2_keep_the_geometry_of_their_galaxy():
    components = [dict(type='disk', name='a'), dict(type='point', name='b')]
    migration.migrate(dict(galaxies=[dict(components=components)]), 2)
    assert all('geometry' not in c for c in components)


def test_kinematics_are_migrated_to_typed_ones():
    components = [
        dict(type='disk', kinematics=dict(
            vptraits=dict(type='mass'), equilibrium='self_gravitating',
            equilibrium_density='gas', equilibrium_direction='ver')),
        dict(type='cone', kinematics=dict(vptraits=dict(type='uniform'))),
        dict(type='spheroid', kinematics=dict(type='jeans'))]
    migration.migrate(dict(galaxies=[dict(components=components)]), 2)
    # And then on the components: see test_components_are_flat
    assert components == [
        dict(type='thin_disk', vptraits=dict(type='mass'), equilibrium=dict(
            type='self_gravitating', mass='gas', direction='ver')),
        dict(type='cone', vptraits=dict(type='uniform')),
        dict(type='jeans_spheroid', alignment='cylindrical')]


def test_files_of_image_traits_are_migrated_to_fits_files():
    image = dict(type='image', file='hst.fits', hdu='SCI', size=[3, 2], step=1)
    migration.migrate(dict(galaxies=[dict(components=[dict(
        density=dict(ptraits=[image]))])]), 2)
    assert image == dict(
        type='image', file=dict(file='hst.fits', hdu='SCI'), size=[3, 2],
        step=1)


def test_rings_from_the_centre_lose_rnmin():
    disk = dict(type='disk', rnmin=0, rnmax=4, rnsep=1)
    migration.migrate(dict(galaxies=[dict(components=[disk])]), 2)
    assert disk == dict(type='thin_disk', rnodes=dict(max=4, sep=1))
    hole = dict(type='disk', rnmin=1, rnmax=4, rnsep=1)
    changes = migration.migrate(
        dict(galaxies=[dict(components=[hole])]), 2)
    assert any(c.message.startswith('by hand') for c in changes)


# Two disks and a point of version 3 that share the geometry of their
# galaxy, flat (the point its centre and systemic velocity)
DISK = dict(
    type='disk', rnodes=[0, 1, 2], density=dict(ptraits=dict(
        type='exponential')),
    kinematics=dict(
        type='traits', vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform')),
    emission=dict(type='lines'))


# DISK migrated to the current version: its traits on the disk, and its
# emission of lines its type (line_thin_disk, of version 27)
FLAT_DISK = dict(
    type='line_thin_disk', rnodes=[0, 1, 2],
    rptraits=dict(type='exponential'),
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'))


SHARED = [
    DISK | dict(name='gas'), DISK | dict(name='ion'),
    dict(type='point', name='agn', emission=dict(type='lines'))]


def test_shared_geometries_are_migrated_to_ties():
    config = dict(
        galaxies=[dict(components=copy.deepcopy(SHARED))],
        params=dict(properties=dict(
            xpos=0.5, ypos=0, vsys=10, posa=dict(value=30, min=0, max=90),
            incl=60, agn_flux='xpos * 2')))
    changes = migration.migrate(config, 3)
    components = config['galaxies'][0]['components']
    assert all('geometry' not in c for c in components)
    properties = config['params']['properties']
    assert properties == dict(
        gas_xpos=0.5, ion_xpos='gas_xpos', agn_xpos='gas_xpos',
        gas_ypos=0, ion_ypos='gas_ypos', agn_ypos='gas_ypos',
        gas_vsys=10, ion_vsys='gas_vsys', agn_vsys='gas_vsys',
        gas_posa=dict(value=30, min=0, max=90), ion_posa='gas_posa',
        gas_incl=60, ion_incl='gas_incl', agn_flux='gas_xpos * 2')
    assert migration.Change(['params', 'properties'], "xpos -> gas_xpos") \
        in changes
    # The migrated configuration has every parameter, of one free value
    galaxy = galaxy_parser.load(config['galaxies'][0])
    properties |= {
        name: 1 for name in galaxy.pdescs() if name not in properties}
    space = ParamSpace.from_properties(galaxy.pdescs(), properties)
    assert space.free_properties() == dict(
        gas_posa=dict(value=30, min=0, max=90))


def test_a_shared_warped_geometry_gives_its_disks_its_warps_and_rings():
    geometry = dict(name='warp', tilted=True, rnmax=2, rnsep=1)
    disks = [
        {k: v for k, v in DISK.items() if k != 'rnodes'}
        | dict(name=name, geometry='warp') for name in ('gas', 'ion')]
    config = dict(
        galaxies=[dict(geometries=[geometry], components=disks)],
        params=dict(
            properties={'warp_posa': [30, 31, 32], 'warp_incl[1:]': 60},
            modes=dict(warp_posa=dict(type='offsets', origin=0)),
            priors=[dict(type='smooth', expr='warp_posa', order=2, std=1,
                         positions='warp_rnodes')]))
    migration.migrate(config, 3)
    galaxy = config['galaxies'][0]
    assert 'geometries' not in galaxy
    for disk in galaxy['components']:
        assert disk['tilted'] is True and 'geometry' not in disk
        assert disk['rnodes'] == dict(max=2, sep=1)
    params = config['params']
    assert params['properties'] == {
        'gas_posa': [30, 31, 32], 'ion_posa': 'gas_posa',
        'gas_incl[1:]': 60, 'ion_incl': 'gas_incl'} | {
        f'ion_{name}': f'gas_{name}' for name in ('xpos', 'ypos', 'vsys')}
    assert params['modes'] == dict(gas_posa=dict(type='offsets', origin=0))
    assert params['priors'][0]['expr'] == 'gas_posa'
    assert params['priors'][0]['positions'] == 'gas_rnodes'


def test_a_geometry_shares_only_the_parameters_it_was_given():
    geometry = dict(name='centre', params=['xpos', 'ypos'])
    config = dict(
        galaxies=[dict(geometries=[geometry], components=[
            component | dict(geometry='centre') for component in SHARED])],
        params=dict(properties=dict(centre_xpos=1, centre_ypos=2)))
    migration.migrate(config, 3)
    assert config['params']['properties'] == dict(
        gas_xpos=1, ion_xpos='gas_xpos', agn_xpos='gas_xpos',
        gas_ypos=2, ion_ypos='gas_ypos', agn_ypos='gas_ypos')


def test_shared_geometries_without_params_are_migrated_by_hand():
    # A galaxy of a project, whose params are other pieces; the geometry
    # of a galaxy of one component without a name changes nothing
    changes = migration.migrate(
        dict(galaxies=[dict(components=copy.deepcopy(SHARED))]), 3)
    by_hand = [c.message for c in changes if c.message.startswith('by hand')]
    assert "by hand: rename the parameter posa to gas_posa, ion_posa: " \
        "gas_posa" in by_hand
    alone = dict(galaxies=[dict(components=[copy.deepcopy(DISK)])])
    path = ['galaxies', 0, 'components', 0]
    assert migration.migrate(alone, 3) == [
        migration.Change(path, "type disk -> thin_disk"),
        migration.Change(
            path, "density: {ptraits, htraits} -> rptraits, rhtraits"),
        migration.Change(
            path, "kinematics: {type: traits, ...} -> its options on the "
                  "component"),
        migration.Change(path + ['light'], "emission -> light"),
        migration.Change(path, "type thin_disk -> line_thin_disk"),
        migration.Change(path, "light removed (its type says it)"),
        migration.Change(['version'], f"3 -> {VERSION}")]


def test_own_geometries_are_migrated_to_their_components():
    disk = copy.deepcopy(DISK) | dict(name='gas', geometry='own', tilted=True)
    config = dict(galaxies=[dict(components=[disk])])
    migration.migrate(config, 3)
    assert disk == FLAT_DISK | dict(name='gas', tilted=True)


@pytest.mark.parametrize('old, new', [
    (dict(rnmax=10, rnsep=2), dict(max=10, sep=2)),
    (dict(rnmax=10, rnlen=6), dict(max=10, len=6))])
def test_rings_evenly_spaced_are_migrated_to_one_option(old, new):
    disk = dict(type='disk', name='gas', **old, rstep=0.5)
    spheroid = dict(type='spheroid', kinematics=dict(type='traits', **old))
    config = dict(galaxies=[dict(components=[disk, spheroid])])
    migration.migrate(config, 3)
    assert disk == dict(type='thin_disk', name='gas', rnodes=new, rstep=0.5)
    assert list(disk) == ['type', 'name', 'rnodes', 'rstep']
    assert spheroid == dict(type='spheroid', rnodes=new)


def test_rings_of_several_forms_are_migrated_by_hand():
    disk = dict(type='disk', rnmax=10, rnsep=2, rnodes=[0, 1])
    changes = migration.migrate(dict(galaxies=[dict(components=[disk])]), 3)
    assert any(c.message.startswith('by hand: give rnodes alone')
               for c in changes)


def test_the_rings_of_a_shared_geometry_are_migrated_to_one_option():
    geometry = dict(name='warp', tilted=True, rnmax=2, rnsep=1)
    disk = {k: v for k, v in DISK.items() if k != 'rnodes'} \
        | dict(name='gas', geometry='warp')
    config = dict(galaxies=[dict(geometries=[geometry], components=[disk])])
    migration.migrate(config, 3)
    assert disk['rnodes'] == dict(max=2, sep=1) and 'rnmax' not in disk


def test_a_project_of_one_galaxy_has_its_params_renamed(tmp_path):
    study = project.create(str(tmp_path / 'study'))
    yaml.dump(dict(format=project.FORMAT, version=3),
              tmp_path / 'study' / project.MARKER)
    yaml.dump(dict(components=[DISK | dict(name='gas')]),
              tmp_path / 'study' / 'galaxies' / 'gas.yaml')
    yaml.dump(dict(properties=dict(posa=30)),
              tmp_path / 'study' / 'params' / 'start.yaml')
    migration.migrate_project(study.path)
    assert study.piece('params', 'start') == dict(
        properties=dict(gas_posa=30))


def test_the_galaxies_of_a_project_have_their_params_renamed_by_hand(
        tmp_path):
    # Which params are of which galaxy is in the setups
    study = project.create(str(tmp_path / 'study'))
    yaml.dump(dict(format=project.FORMAT, version=3),
              tmp_path / 'study' / project.MARKER)
    for name in ('gas', 'ion'):
        yaml.dump(dict(components=[DISK | dict(name=name)]),
                  tmp_path / 'study' / 'galaxies' / f'{name}.yaml')
    yaml.dump(dict(properties=dict(posa=30)),
              tmp_path / 'study' / 'params' / 'start.yaml')
    changes = migration.migrate_project(study.path)
    assert study.piece('params', 'start') == dict(properties=dict(posa=30))
    assert migration.Change([], (
        "by hand: rename the parameter posa to gas_posa")) in \
        changes['galaxies/gas.yaml']


THIN_DENSITY = dict(ptraits=dict(type='exponential'))


THICK_DENSITY = THIN_DENSITY | dict(htraits=dict(type='sech2', zmax=8))


@pytest.mark.parametrize('density, new', [
    (THIN_DENSITY, 'thin_disk'),
    (THIN_DENSITY | dict(htraits=None), 'thin_disk'),
    (THICK_DENSITY, 'thick_disk')])
def test_disks_are_thin_or_thick_by_their_type(density, new):
    # Of lines: of the type line_{new}, of version 27
    disk = dict(
        type='disk', name='gas', density=copy.deepcopy(density),
        emission=dict(type='lines'))
    mass = dict(type='disk', name='gas', surface=dict(type='exponential'))
    config = dict(galaxies=[dict(components=[disk], mass=[mass])])
    changes = migration.migrate(config, 4)
    expected = THICK_DENSITY if new == 'thick_disk' else THIN_DENSITY
    assert disk == dict(type=f'line_{new}', name='gas') | {
        f'r{key}': value for key, value in expected.items()}
    # The mass disk is of another family
    assert mass['type'] == 'disk'
    assert not any(c.message.startswith('by hand') for c in changes)


def test_a_thin_disk_loses_the_options_of_a_thick_disk_that_are_none():
    disk = dict(
        type='disk', density=copy.deepcopy(THIN_DENSITY), zptraits=[],
        opacity=None, kinematics=dict(
            type='traits', vptraits=dict(type='uniform', direction='tan'),
            dptraits=dict(type='uniform'), vhtraits=None, equilibrium=None),
        emission=dict(type='lines'))
    config = dict(galaxies=[dict(components=[disk])])
    changes = migration.migrate(config, 4)
    assert disk == dict(
        type='line_thin_disk', rptraits=THIN_DENSITY['ptraits'],
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform'))
    assert not any(c.message.startswith('by hand') for c in changes)
    galaxy_parser.load(config['galaxies'][0] | dict(components=[
        disk | dict(rnodes=[0, 1, 2])]))


def test_the_options_of_a_thick_disk_on_a_thin_one_are_changed_by_hand():
    # They were errors: a disk with them needed density height traits
    disk = dict(
        type='disk', density=copy.deepcopy(THIN_DENSITY),
        opacity=dict(type='dust'), clouds=dict(cflux=1e-3),
        kinematics=dict(
            type='traits', vptraits=dict(type='uniform', direction='tan'),
            dptraits=dict(type='uniform'),
            equilibrium=dict(type='central')))
    changes = migration.migrate(
        dict(galaxies=[dict(name='a', components=[disk])]), 4)
    assert disk['type'] == 'thin_disk'
    by_hand = [
        (c.path, c.message.split(':')[1]) for c in changes
        if c.message.startswith('by hand')]
    path = ['galaxies', 0, 'components', 0]
    assert by_hand[:3] == [
        (path, ' a thin disk takes no opacity'),
        (path, ' a thin disk takes no clouds'),
        (path + ['kinematics'], ' a thin disk takes no equilibrium')]
    # And of version 27: there is no type of a thin disk of dust
    [(where, message)] = by_hand[3:]
    assert where == path and 'dust_{shape}' in message
    # Left as they were, and then on the disk
    assert disk['opacity'] == dict(type='dust')
    assert disk['equilibrium'] == dict(type='central')


def test_components_are_flat():
    # Version 8: the groups of options without a choice of kind go, and
    # a spheroid's type says how its stars move
    thick = dict(
        type='thick_disk', name='gas',
        density=dict(
            ptraits=dict(type='exponential'),
            htraits=dict(type='sech2', zmax=8)),
        kinematics=dict(
            type='traits', vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'), equilibrium=dict(type='jeans')),
        emission=dict(type='lines'))

    def spheroid(name, **options):
        # Of starlight, in a band: of the types continuum_*, of version
        # 27
        return dict(
            type='spheroid', name=name, emission=dict(type='band')) | options
    spheroids = [
        spheroid('a', kinematics=dict(type='jeans')),
        spheroid('b', kinematics=dict(type='schwarzschild', norbits=200)),
        spheroid('c', kinematics=dict(
            type='traits', vptraits=dict(type='uniform', direction='tan'),
            dptraits=dict(type='uniform'), rnodes=[0, 10])),
        spheroid('d'),
        spheroid('e', kinematics=None)]
    config = dict(galaxies=[dict(components=[thick, *spheroids])])
    changes = migration.migrate(config, 7)
    # In the order of the options they replace; its light its type, of
    # version 27
    assert list(thick) == [
        'type', 'name', 'rptraits', 'rhtraits', 'vptraits', 'dptraits',
        'equilibrium']
    assert thick['rhtraits'] == dict(type='sech2', zmax=8)
    # And its equilibrium its option equilibrium:
    # see test_the_vertical_balance_is_stated_once
    assert thick['dptraits'] == [dict(type='uniform')]
    assert thick['equilibrium'] == dict(gravity='galaxy')
    assert spheroids == [
        dict(type='continuum_jeans_spheroid', name='a',
             alignment='cylindrical'),
        dict(type='continuum_orbit_spheroid', name='b', norbits=200),
        dict(type='continuum_spheroid', name='c',
             vptraits=dict(type='uniform', direction='tan'),
             dptraits=dict(type='uniform'), rnodes=[0, 10]),
        dict(type='continuum_spheroid', name='d'),
        dict(type='continuum_spheroid', name='e')]
    assert not any(c.message.startswith('by hand') for c in changes)


def test_trait_parameters_are_named_after_their_kind():
    # Version 8: pt and ht are rpt and rht; unnamed traits are numbered
    # from the second (pt1 -> rpt2); named traits keep their kind (rot
    # -> vpt_rot); the coefficients of line opacity are numbered so too
    disk = dict(
        type='thick_disk', name='gas',
        density=dict(
            ptraits=[dict(type='exponential'), dict(type='nw_uniform')],
            htraits=[dict(type='sech2'), dict(type='sech2')]),
        kinematics=dict(
            type='traits',
            vptraits=[dict(type='arctan', name='rot'),
                      dict(type='uniform', name='inflow')],
            dptraits=dict(type='uniform')),
        emission=dict(type='lines'),
        opacity=dict(type='line', coefficients=[
            dict(type='uniform'), dict(type='exponential')]))
    params = dict(
        properties=dict(
            gas_pt_a=1, gas_pt1_a=[1, 2], gas_ht_s=1,
            gas_ht1_s='gas_ht_s * 2', gas_rot_vt=100, gas_inflow_vr=3,
            gas_dpt_a=10, gas_op_a=1, gas_op1_a=0.1),
        priors=dict(x='gas_pt1_a[0] + gas_rot_vt'))
    config = dict(galaxies=[dict(components=[disk])], params=params)
    changes = migration.migrate(config, 7)
    assert params == dict(
        properties=dict(
            gas_rpt_a=1, gas_rpt2_a=[1, 2], gas_rht_s=1,
            gas_rht2_s='gas_rht_s * 2', gas_vpt_rot_vt=100,
            gas_vpt_inflow_vr=3, gas_dpt_a=10, gas_op_a=1, gas_op2_a=0.1),
        priors=dict(x='gas_rpt2_a[0] + gas_vpt_rot_vt'))
    assert list(params['properties'])[:2] == ['gas_rpt_a', 'gas_rpt2_a']
    assert not any(c.message.startswith('by hand') for c in changes)


def test_trait_parameters_of_the_galaxies_of_a_project_are_renamed():
    # Their params are in the setups: renamed alike, unless two
    # galaxies rename a prefix in different ways
    def galaxy(*rptraits):
        return dict(components=[dict(
            type='thin_disk', name='disk',
            density=dict(ptraits=list(rptraits)),
            emission=dict(type='lines'))])
    one, two = dict(type='uniform'), dict(type='uniform', name='ring')
    params = dict(properties=dict(disk_pt_a=1, disk_ring_a=2))
    config = dict(galaxies=[galaxy(one), galaxy(one, one)], params=params)
    changes = migration.migrate(config, 7)
    assert params == dict(properties=dict(disk_rpt_a=1, disk_ring_a=2))
    assert not any(c.message.startswith('by hand') for c in changes)
    params = dict(properties=dict(disk_pt_a=1, disk_ring_a=2))
    config = dict(galaxies=[galaxy(one), galaxy(two)], params=params)
    changes = migration.migrate(config, 7)
    assert params == dict(properties=dict(disk_rpt_a=1, disk_rpt_ring_a=2))
    # A conflict: the same old prefix renamed in two ways, here by a
    # trait named pt
    tied = dict(type='uniform', name='pt')
    params = dict(properties=dict(disk_pt_a=1))
    config = dict(galaxies=[galaxy(one), galaxy(tied)], params=params)
    changes = migration.migrate(config, 7)
    assert params == dict(properties=dict(disk_pt_a=1))
    assert any(
        c.message.startswith('by hand: the galaxies rename the parameters '
                             'disk_pt_*')
        for c in changes)


def test_gaussians_are_of_the_type_gauss():
    # Version 9: the likelihoods (of observations and of mock data), the
    # bootstrap schemes, the solves (of a key, or of each element in a
    # list) and the Gaussian rings of mass disks; other types stay (the
    # likelihoods and the schemes of each observation are then by
    # observation name, of version 10)
    solve = dict(type='gaussian', mean=1, sigma=0.5, min=0)
    config = dict(
        galaxies=[dict(mass=[
            dict(type='disk', name='ring', surface=dict(
                type='gaussian_ring')),
            dict(type='disk', name='disk', surface=dict(
                type='exponential'))])],
        observations=[
            dict(type='sky', likelihood=dict(type='gaussian', weights=2)),
            dict(type='sky', likelihood=dict(type='user', func='f'))],
        mock=dict(likelihood=[dict(type='gaussian'), None]),
        bootstrap=dict(nsamples=10, scheme=[
            dict(type='gaussian'), dict(type='blocks', size=[3, 3])]),
        params=dict(properties=dict(
            a=dict(solve=copy.deepcopy(solve)),
            b=[1, dict(solve=copy.deepcopy(solve))],
            c=dict(value=1, min=0, max=2))))
    changes = migration.migrate(config, 8)
    mass = config['galaxies'][0]['mass']
    assert [m['surface']['type'] for m in mass] == [
        'gauss_ring', 'exponential']
    assert [likelihood['type'] for likelihood in config[
        'likelihoods'].values()] == ['gauss', 'user']
    assert 'likelihood' not in config['mock']
    assert [s['type'] for s in config['bootstrap']['scheme'].values()] == [
        'gauss', 'blocks']
    properties = config['params']['properties']
    # And std, of version 31
    migrated = dict(type='gauss', mean=1, std=0.5, min=0)
    assert properties['a']['solve'] == migrated
    assert properties['b'] == [1, dict(solve=migrated)]
    assert properties['c'] == dict(value=1, min=0, max=2)
    assert ['params', 'properties', 'b', 1, 'solve'] in [
        change.path for change in changes]


def test_moments_of_fitted_gaussians_are_of_the_method_gauss_fit():
    # Version 9: of pixel and region moments; other methods stay
    config = dict(observations=[
        dict(type='sky', observable=dict(
            type='pixel_moments', size=[8, 8], method='gaussian_fit')),
        dict(type='sky', observable=dict(
            type='region_moments', method='gaussian_fit', orders=[1, 2])),
        dict(type='sky', observable=dict(
            type='pixel_moments', size=[8, 8], method='gauss_hermite'))])
    changes = migration.migrate(config, 8)
    assert [o['method'] for o in config['observations']] == [
        'gauss_fit', 'gauss_fit', 'gauss_hermite']
    assert migration.Change(
        ['observations', 1, 'observable'],
        "method gaussian_fit -> gauss_fit") in changes


def test_the_light_of_stars_is_light_in_bands_and_the_continuum(tmp_path):
    # Version 13: the emission 'stars' is light in bands, and a spectral
    # observation sees the velocities of the continuum by its option
    # continuum (was 'stars' among its lines; lines: [] if alone)
    config = dict(
        galaxies=[dict(components=[
            dict(type='jeans_spheroid', name='bulge',
                 emission=dict(type='stars', bands=['sdss_r'])),
            dict(type='thin_disk', name='gas',
                 emission=dict(type='lines', lines=['halpha']))])],
        observations=[
            dict(type='region_moments', name='stars', lines=['stars']),
            dict(type='pixel_spectra', name='both',
                 lines=['halpha', 'stars']),
            dict(type='pixel_spectra', name='gas', lines=['halpha'])])
    changes = rewritten(config, 12, 13)
    bulge, gas = config['galaxies'][0]['components']
    assert bulge['emission'] == dict(type='band', bands=['sdss_r'])
    assert gas['emission'] == dict(type='lines', lines=['halpha'])
    stars, both, gas_only = config['observations']
    assert list(stars) == ['type', 'name', 'lines', 'continuum']
    assert (stars['lines'], stars['continuum']) == ([], True)
    assert (both['lines'], both['continuum']) == (['halpha'], True)
    assert gas_only == dict(
        type='pixel_spectra', name='gas', lines=['halpha'])
    assert migration.Change(
        ['observations', 0, 'lines'], "'stars' -> continuum: true") \
        in changes


def test_the_dispersion_equilibrium_is_an_option_of_the_disk():
    # Version 14: the dispersion trait 'equilibrium' is the option
    # equilibrium of its thick disk, after its dptraits, which keep the
    # other traits (none left: none)
    beside = dict(
        type='thick_disk', dptraits=[
            dict(type='uniform'),
            dict(type='equilibrium', gravity='galaxy', direction='ver')],
        emission=dict(type='lines'))
    alone = dict(
        type='thick_disk',
        dptraits=dict(type='equilibrium', gravity='sheet', name='eq'))
    changes = migration.migrate(
        dict(version=13, galaxies=dict(components=[beside, alone])))
    # Its light its type, of version 27
    assert list(beside) == ['type', 'dptraits', 'equilibrium']
    assert beside['dptraits'] == [dict(type='uniform')]
    assert beside['equilibrium'] == dict(gravity='galaxy', direction='ver')
    assert alone == dict(type='thick_disk', equilibrium=dict(gravity='sheet'))
    assert sum('option equilibrium' in c.message for c in changes) == 2


def test_the_emission_of_a_component_is_its_light():
    # Version 24: emission is light, its type band continuum; a point of
    # lines moves (kinematics); light and dust in one component is by
    # hand
    config = dict(galaxies=[dict(components=[
        dict(type='thin_disk', name='gas', emission=dict(type='lines')),
        dict(type='spheroid', name='bulge', emission=dict(type='band')),
        dict(type='point', name='agn', emission=dict(type='lines')),
        dict(type='point', name='core', emission=dict(type='band')),
        dict(type='thick_disk', name='dusty', emission=dict(type='band'),
             opacity=dict(type='dust'))])])
    changes = rewritten(config, 23, 24)
    gas, bulge, agn, core, dusty = config['galaxies'][0]['components']
    assert gas['light'] == dict(type='lines') and 'emission' not in gas
    assert bulge['light'] == dict(type='continuum')
    assert agn['kinematics'] == dict(type='gauss')
    assert 'kinematics' not in core
    [by_hand] = [c for c in changes if c.message.startswith('by hand')]
    assert by_hand.path == ['galaxies', 0, 'components', 4, 'opacity']


def test_the_dispersion_of_a_spheroid_of_traits_is_on_spheres():
    # Version 25: a spheroid of traits takes no dispersion height traits
    # (its dispersion is on spheres): removed, by hand unless of the
    # factor one; the others say that its dispersion is on spheres
    traits = dict(
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform'))
    config = dict(galaxies=[dict(components=[
        dict(type='spheroid', name='a', **traits),
        dict(type='spheroid', name='b', **traits,
             dhtraits=dict(type='one')),
        dict(type='spheroid', name='c', **traits,
             dhtraits=[dict(type='exponential')]),
        dict(type='thick_disk', name='d', **traits,
             dhtraits=dict(type='exponential'))])])
    changes = rewritten(config, 24, 25)
    a, b, c, d = config['galaxies'][0]['components']
    assert 'dhtraits' not in b and 'dhtraits' not in c
    assert d['dhtraits'] == dict(type='exponential')
    [by_hand] = [x for x in changes if x.message.startswith('by hand')]
    assert by_hand.path == ['galaxies', 0, 'components', 2, 'dhtraits']
    assert sum(x.path[-1] == 'dptraits' and 'on spheres' in x.message
               for x in changes) == 3


def test_a_jeans_spheroid_keeps_its_cylinders():
    # Version 26: a Jeans spheroid chooses the alignment of its velocity
    # ellipsoid, spherical by default: those without one were
    # cylindrical
    config = dict(galaxies=[dict(components=[
        dict(type='jeans_spheroid', name='a'),
        dict(type='jeans_spheroid', name='b', alignment='spherical'),
        dict(type='spheroid', name='c')])])
    changes = rewritten(config, 25, 26)
    a, b, c = config['galaxies'][0]['components']
    assert a['alignment'] == 'cylindrical'
    assert b['alignment'] == 'spherical' and 'alignment' not in c
    [change] = changes
    assert change.path == ['galaxies', 0, 'components', 0, 'alignment']


def test_the_type_of_a_component_says_what_its_light_is():
    # Version 27: types line_*, continuum_* and dust_*, the options of
    # the light and the opacity of a component its own; dust keeps only
    # the kinematics of the vertical equilibrium of its thickness, and
    # no systemic velocity
    moving = dict(
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))
    config = dict(
        galaxies=[dict(components=[
            dict(type='thick_disk', name='hi', rhtraits=dict(type='sech2'),
                 light=dict(type='lines', lines=['hi21'], unit='K km/s'),
                 opacity=dict(type='line', coefficients=dict(
                     hi21=dict(type='uniform')))) | moving,
            dict(type='spheroid', name='bulge',
                 light=dict(type='continuum', bands=['sdss_r'])),
            dict(type='thick_disk', name='lane', rhtraits=dict(type='sech2'),
                 opacity=dict(type='dust', law=dict(type='ccm89'))) | moving,
            dict(type='thick_disk', name='sheet', opacity=dict(type='dust'),
                 rhtraits=dict(type='equilibrium', gravity='rotation'))
            | moving,
            dict(type='point', name='bad', light=dict(type='continuum'),
                 opacity=dict(type='line'))])],
        params=dict(properties=dict(
            hi_vpt_vt=200, lane_vpt_vt=200, lane_dpt_a=5, lane_vsys=10,
            sheet_vpt_vt=200, sheet_vsys=10, lane_rpt_a=1)))
    changes = rewritten(config, 26, 27)
    hi, bulge, lane, sheet, bad = config['galaxies'][0]['components']
    assert hi['type'] == 'line_thick_disk'
    assert hi['lines'] == ['hi21'] and hi['unit'] == 'K km/s'
    assert hi['self_absorption'] == dict(
        coefficients=dict(hi21=dict(type='uniform')))
    assert list(hi).index('lines') == list(hi).index('unit') - 1
    assert bulge == dict(
        type='continuum_spheroid', name='bulge', bands=['sdss_r'])
    assert lane['type'] == 'dust_thick_disk' and lane['law'] == dict(
        type='ccm89')
    assert 'vptraits' not in lane and 'dptraits' not in lane
    assert sheet['type'] == 'dust_thick_disk' and 'vptraits' in sheet
    assert config['params']['properties'] == dict(
        hi_vpt_vt=200, sheet_vpt_vt=200, lane_rpt_a=1)
    assert bad['type'] == 'point' and 'light' in bad
    assert any(c.message.startswith('by hand') for c in changes)
    for component in (hi, bulge, lane, sheet):
        assert 'light' not in component and 'opacity' not in component
