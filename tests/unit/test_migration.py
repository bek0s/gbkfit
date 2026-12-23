"""
Tests for the migration of configurations (gbkfit.migration): the
loaders refuse configurations of other versions of the format, and the
migration rewrites those of older ones (files, with their comments, and
projects) and leaves the current ones as they are.
"""

import copy
import importlib
import io
import json
import re
import subprocess
import sys

import pytest
import ruamel.yaml

from gbkfit import migration, project, setup
from gbkfit.migration import rules
from gbkfit.config import FORMAT_VERSION, ConfigError
from gbkfit.observation import observation_parser


yaml = ruamel.yaml.YAML(typ='safe')

# The current version of the format
VERSION = FORMAT_VERSION

OBSERVATION = dict(
    type='sky', name='kmos',
    observable=dict(
        type='pixel_spectra', size=[4, 4],
        spectral=dict(size=5, convention='relativistic')))


def merged(observation):
    """
    An observation of a configuration of an older version, as the
    version of 12 has it: its observable merged into it
    (see migration.v12).
    """
    result = {}
    for key, value in observation.items():
        if key == 'observable':
            result |= {k: v for k, v in value.items() if k != 'type'}
        else:
            result[key] = value
    return result | dict(type=observation['observable']['type'])


@pytest.mark.parametrize('version, message', [
    (None, f"has no version: 'version: {VERSION}'"),
    (3, f"is of version 3 of the format, not {VERSION}"),
    (VERSION + 1,
     f"is of version {VERSION + 1} of the format, not {VERSION}")])
def test_configurations_of_other_versions_are_refused(version, message):
    config = dict(galaxies=[], observations=[], params={})
    if version is not None:
        config['version'] = version
    with pytest.raises(ConfigError, match=message) as error:
        setup.load(config)
    assert "gbkfit-cli migrate" in error.value.message


@pytest.mark.parametrize('config, from_version, message', [
    (dict(), None, "has no version"),
    (dict(version=2), 1, "is of version 2; not 1"),
    (dict(version=VERSION + 1), None,
     f"versions of the format are 1 to {VERSION}")])
def test_the_version_of_a_migration_must_be_known(
        config, from_version, message):
    with pytest.raises(ConfigError, match=message):
        migration.migrate(config, from_version)


def test_a_file_is_migrated_in_place_with_its_comments(tmp_path):
    filename = tmp_path / 'config.yaml'
    filename.write_text(
        "observations:\n"
        "- name: kmos\n"
        "  calibration: true  # the flux of the model is off\n"
        "params:\n"
        "  properties:\n"
        "    vsys: 0\n"
        "    kmos_calibration: {value: 1, min: 0.5, max: 2}  # free\n")
    result = subprocess.run(
        [sys.executable, '-m', 'gbkfit.tasks', 'migrate',
         json.dumps(dict(path=str(filename), from_version=1))],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "kmos_calibration -> kmos_flux_scale" in result.stderr
    assert filename.read_text() == (
        f"version: {VERSION}\n"
        "observations:\n"
        "- type: sky\n"
        "  name: kmos\n"
        "  flux_scale: one    # the flux of the model is off\n"
        "params:\n"
        "  properties:\n"
        "    vsys: 0\n"
        "    kmos_flux_scale: {value: 1, min: 0.5, max: 2}   # free\n")
    # A configuration of the current version is left as it is
    assert migration.migrate_file(str(filename)) == []


def test_amplitudes_are_migrated_to_a_solved_flux_scale():
    config = dict(
        observations=[OBSERVATION | dict(likelihood=dict(
            type='gaussian', amplitudes='per_spectrum',
            amplitude_sigma=0.5))],
        params=dict(properties=dict(vsys=0)))
    migration.migrate(config, 1)
    assert config['observations'][0]['flux_scale'] == 'per_spectrum'
    assert config['likelihoods'] == dict(type='gauss')
    assert config['params']['properties']['kmos_flux_scale'] == dict(
        solve=dict(type='gauss', mean=1, std=0.5, min=0))


def test_a_project_is_migrated_across_its_pieces(tmp_path):
    study = project.create(str(tmp_path / 'study'))
    yaml.dump(
        dict(format=project.FORMAT, version=1),
        tmp_path / 'study' / project.MARKER)
    yaml.dump(
        OBSERVATION | dict(calibration=True),
        tmp_path / 'study' / 'observations' / 'kmos.yaml')
    yaml.dump(
        dict(properties=dict(kmos_calibration=1)),
        tmp_path / 'study' / 'params' / 'flux.yaml')
    changes = migration.migrate_project(study.path)
    assert changes == {
        'observations/kmos.yaml': [
            migration.Change([], "calibration -> flux_scale: one"),
            migration.Change(
                ['observable'], "merged: type sky -> pixel_spectra")],
        'params/flux.yaml': [
            migration.Change(
                ['properties'], "kmos_calibration -> kmos_flux_scale")]}
    assert study.piece('observations', 'kmos')['flux_scale'] == 'one'
    assert study.piece('params', 'flux') == dict(
        properties=dict(kmos_flux_scale=1))
    assert yaml.load(tmp_path / 'study' / project.MARKER)['version'] == \
        FORMAT_VERSION


def test_a_project_of_the_current_version_is_left_as_it_is(tmp_path):
    study = project.create(str(tmp_path / 'study'))
    for folder in ('galaxies', 'observations', 'params', 'setups'):
        study.create_piece(folder, 'first')
    galaxy = study.piece('galaxies', 'first')
    assert migration.migrate_project(study.path) == {}
    assert study.piece('galaxies', 'first') == galaxy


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


def test_observations_without_a_type_are_migrated_to_the_sky():
    # And then of the type of their observable, see version 12
    observation = dict(observable=dict(type='pixel_brightness'))
    migration.migrate(dict(observations=[observation, 'named']), 1)
    assert observation == dict(type='pixel_brightness')


def test_the_old_observation_options_are_migrated():
    observation = OBSERVATION | dict(
        scale=[2, 2, 1], weights=dict(component='disk'))
    migration.migrate(dict(observations=[observation]), 1)
    assert observation == merged(OBSERVATION | dict(
        oversampling=[2, 2, 1], pixel_weights=dict(component='disk')))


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


def test_spectral_axes_are_migrated_to_one_option():
    moments = dict(
        type='pixel_moments', size=[8, 8], spec_step=10,
        spec_rest='5000 Angstrom', spec_convention='log')
    cube = dict(type='pixel_spectra', size=[8, 8, 20], step=[1, 1, 10])
    observations = [
        dict(type='sky', observable=moments),
        dict(type='sky', observable=cube),
        dict(type='sky', observable=dict(type='pixel_spectra'), data=dict(
            data='cube.fits', step=[1, 1, 10], rest='1420 MHz'))]
    config = dict(observations=observations)
    migration.migrate(config, 2)
    assert moments == dict(
        type='pixel_moments', size=[8, 8], spectral=dict(
            step=10, convention='log', rest='5000 Angstrom'))
    # An axis without a rest had relativistic velocities
    assert cube == dict(
        type='pixel_spectra', size=[8, 8], step=[1, 1],
        spectral=dict(size=20, step=10, convention='relativistic'))
    assert config['datasets'][2] == dict(
        type='pixel_spectra', data='cube.fits', step=[1, 1],
        spectral=dict(step=10, rest='1420 MHz'))


def test_the_field_of_visibilities_is_migrated_to_an_angle():
    given = dict(type='visibilities', size=[32, 28], step=0.5)
    default = dict(type='visibilities', size=[32, 28])
    changes = migration.migrate(dict(observations=[
        dict(observable=given), dict(observable=default)]), 2)
    assert given == dict(type='visibilities', fov=[16.0, 14.0], step=0.5)
    # The default step depends on the coverage: the field is by hand
    assert default == dict(type='visibilities')
    assert any(c.message.startswith("by hand: give fov") for c in changes)


def test_spectral_tables_are_migrated_to_the_options_of_their_class():
    psf = dict(type='moffat', beta=2.5, alpha=dict(
        velocity=[-500, 500], values=dict(values=[1, 2], unit='arcsec')))
    lsf = dict(type='gauss', sigma=dict(table='lsf.ecsv', column='sigma'))
    images = dict(type='images', file='psf.fits', wavelength=dict(
        values=[5000, 7000], unit='Angstrom'))
    migration.migrate(dict(observations=[
        dict(instrument=dict(psf=psf, lsf=lsf)),
        dict(instrument=dict(psf=images))]), 2)
    assert psf['alpha'] == dict(
        points=dict(value=[-500, 500], unit='km/s'), values=[1, 2],
        unit='arcsec')
    assert lsf['sigma'] == dict(file='lsf.ecsv', column='sigma')
    assert images == dict(type='images', file='psf.fits', points=dict(
        value=[5000, 7000], unit='Angstrom'))


def test_radii_of_mass_tables_are_migrated_to_a_quantity():
    table = dict(
        type='table', name='gas', radii=[1, 2], radius_unit='kpc',
        velocities=[50, 80])
    migration.migrate(dict(galaxies=[dict(mass=[table])]), 2)
    assert table == dict(
        type='table', name='gas', radii=dict(value=[1, 2], unit='kpc'),
        velocities=[50, 80])


def test_each_version_has_the_module_of_its_rules():
    # The rules of version N rewrite configurations of version N - 1, in
    # the order of the versions
    modules = [
        importlib.import_module(f'gbkfit.migration.v{version}')
        for version in range(2, FORMAT_VERSION + 1)]
    for version, module in enumerate(modules, 2):
        assert module.RULES
        assert {rule.version() for rule in module.RULES} == {version}
    assert migration.RULES == tuple(
        rule for module in modules for rule in module.RULES)


def test_a_mass_table_alone_is_migrated_too():
    # Only the tables of a list of components used to be migrated
    table = dict(type='table', radii=[1, 2], radius_unit='kpc')
    changes = migration.migrate(dict(galaxies=[dict(mass=table)]), 2)
    assert table == dict(type='table', radii=dict(value=[1, 2], unit='kpc'))
    assert ['galaxies', 0, 'mass'] in [change.path for change in changes]


def test_the_spectral_axes_of_migrated_configurations_are_left_alone():
    # A project whose migration stopped is migrated again from its old
    # version: the spatial step that stays used to replace the spectral
    # axis
    observation = dict(type='sky', observable=dict(
        type='pixel_spectra', size=[4, 4, 5], step=0.5))
    config = dict(observations=[observation])
    for _ in range(2):
        for rule in migration.RULES:
            if rule.version() == 3:
                rule.rewrite(config)
    assert observation['observable'] == dict(
        type='pixel_spectra', size=[4, 4], step=0.5,
        spectral=dict(size=5, step=0.5, convention='relativistic'))


def test_a_file_that_cannot_be_written_is_left_as_it_was(
        tmp_path, monkeypatch):
    # It used to be emptied before it was written
    filename = tmp_path / 'config.yaml'
    text = "observations:\n- {type: sky, scale: 2}\n"
    filename.write_text(text)
    new_yaml = migration.core.config_yaml

    class Failing:
        def load(self, f):
            return new_yaml().load(f)

        def dump(self, config, f):
            f.write("observ")
            raise RuntimeError("the disk is full")

    monkeypatch.setattr(migration.core, 'config_yaml', Failing)
    with pytest.raises(RuntimeError, match="disk is full"):
        migration.migrate_file(str(filename), from_version=2)
    assert filename.read_text() == text
    assert [path.name for path in tmp_path.iterdir()] == ['config.yaml']


def test_files_of_image_traits_are_migrated_to_fits_files():
    image = dict(type='image', file='hst.fits', hdu='SCI', size=[3, 2], step=1)
    migration.migrate(dict(galaxies=[dict(components=[dict(
        density=dict(ptraits=[image]))])]), 2)
    assert image == dict(
        type='image', file=dict(file='hst.fits', hdu='SCI'), size=[3, 2],
        step=1)


def test_scale_minimum_of_fitted_noise_is_migrated_to_scale_min():
    noise = dict(moment1=dict(scale=True, scale_minimum=0.5, jitter=True))
    migration.migrate(dict(observations=[dict(
        type='pixel_moments', likelihood=dict(
            type='gaussian', noise=noise))]), 2)
    assert noise == dict(moment1=dict(scale=True, scale_min=0.5, jitter=True))


def test_ranges_of_pdescs_and_solves_are_migrated_to_min_and_max():
    config = dict(
        pdescs=dict(a=dict(type='scalar', minimum=0, maximum=1)),
        params=dict(properties=dict(a=dict(solve=dict(
            type='gaussian', mean=1, sigma=0.5, minimum=0)))))
    migration.migrate(config, 2)
    assert config['pdescs']['a'] == dict(type='scalar', min=0, max=1)
    assert config['params']['properties']['a']['solve'] == dict(
        type='gauss', mean=1, std=0.5, min=0)


def test_coverages_of_visibilities_are_migrated_to_files():
    observable = dict(type='visibilities', coverage='cov.npz', fov=12)
    migration.migrate(dict(observations=[dict(
        type='sky', observable=observable)]), 2)
    assert observable == dict(
        type='visibilities', coverage=dict(file='cov.npz'), fov=12)


def test_data_of_observations_are_migrated_to_their_type():
    data = dict(regions=dict(type='bins', file='bins.fits'))
    migration.migrate(dict(observations=[dict(
        type='sky', observable=dict(type='region_moments'), data=data)]), 2)
    assert data == dict(
        type='region_moments', regions=dict(type='bins', file='bins.fits'))


def test_parallel_evaluations_are_migrated_to_workers_of_threads():
    config = dict(fitter=dict(type='cmaes'), parallel=dict(drivers=['a']))
    migration.migrate(config, 2)
    assert list(config) == ['version', 'fitter', 'workers']
    assert config['workers'] == dict(type='threads', drivers=['a'])


def test_rings_from_the_centre_lose_rnmin():
    disk = dict(type='disk', rnmin=0, rnmax=4, rnsep=1)
    migration.migrate(dict(galaxies=[dict(components=[disk])]), 2)
    assert disk == dict(type='thin_disk', rnodes=dict(max=4, sep=1))
    hole = dict(type='disk', rnmin=1, rnmax=4, rnsep=1)
    changes = migration.migrate(
        dict(galaxies=[dict(components=[hole])]), 2)
    assert any(c.message.startswith('by hand') for c in changes)


def test_datasets_have_the_types_of_their_observations():
    # On which the migration of the data of observations relies
    for type_, cls in observation_parser.registered_classes().items():
        if type_ != 'profile':
            assert cls.dataset_class.type() == type_


def test_gauss_hermite_moments_are_migrated_to_h3_and_h4():
    # They were moment3 and moment4, the names of the central moments
    data = dict(type='pixel_moments', moment1='v.fits', moment3='h3.fits',
                moment4='h4.fits')
    hermite = dict(observable=dict(type='pixel_moments',
                                   method='gauss_hermite'), data=data)
    central = dict(observable=dict(type='pixel_moments'),
                   data=dict(moment3='m3.fits'))
    config = dict(observations=[hermite, central])
    migration.migrate(config, 2)
    assert data == dict(type='pixel_moments', moment1='v.fits',
                        h3='h3.fits', h4='h4.fits')
    assert config['datasets'][1] == dict(moment3='m3.fits')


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
    from gbkfit.model import galaxy_parser
    from gbkfit.params import ParamSpace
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
    from gbkfit.model import galaxy_parser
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


def test_the_hdu_of_the_file_of_a_table_is_in_the_file():
    alpha = dict(file='psf.fits', hdu=1, points='wavelength', column='alpha')
    beta = dict(file='psf.ecsv', points='wavelength', column='beta')
    psf = dict(type='moffat', alpha=alpha, beta=beta)
    config = dict(observations=[dict(instrument=dict(psf=psf))])
    changes = migration.migrate(config, 5)
    assert alpha == dict(
        file=dict(file='psf.fits', hdu=1), points='wavelength',
        column='alpha')
    # A table without an HDU, or with none, keeps its file as it is
    assert beta == dict(file='psf.ecsv', points='wavelength', column='beta')
    assert [c.path for c in changes if c.path != ['version']] == [
        ['observations', 0, 'instrument', 'psf', 'alpha']]


def test_the_widths_of_lsfs_get_their_unit():
    # Numbers of km/s of the light, and inline tables without a unit;
    # the Hanning smoothing is of the channels of the data, of every LSF
    # of an instrument, a sum, and the noise
    table = dict(points=dict(value=[0, 1], unit='km/s'), values=[10, 20])
    filed = dict(file='lsf.ecsv', points='wavelength', column='sigma')
    lsf = dict(type='sum', weights=[1, 1], lsfs=[
        dict(type='gauss', sigma=20), dict(type='moffat', alpha=table,
                                          beta=2.5)])
    noise = dict(type='gauss', spectral_correlation=dict(
        type='convolution', lsfs=[
            dict(type='hanning', width=10), dict(type='gauss', sigma=filed)]))
    config = dict(
        observations=[dict(instrument=dict(lsf=lsf))], mock=dict(noise=noise))
    changes = migration.migrate(config, 6)
    assert lsf['lsfs'][0]['sigma'] == '20 km/s'
    assert table['unit'] == 'km/s'
    hanning, gauss = noise['spectral_correlation']['lsfs']
    assert hanning == dict(type='hanning')
    # The unit of the column of a file is not known: by hand, if none;
    # one given in units is that of the column
    assert gauss['sigma'] == filed and 'unit' not in filed
    with_units = dict(type='gauss', sigma=filed | dict(units=dict(
        sigma='km/s')))
    assert migration.migrate(dict(observations=[dict(instrument=dict(
        lsf=with_units))]), 6) == migration.migrate(dict(), 6)
    # Of version 18, the noise moves into the observation
    assert [c.path[-1] for c in changes if c.path != ['version']
            and c.path[-1] != 'noise'] == ['sigma', 'alpha', 'width', 'sigma']


def test_the_lsfs_of_a_project_are_migrated(tmp_path):
    # And so are its pieces of datasets, PSFs and noise, which earlier
    # migrations left as they were
    study = project.create(str(tmp_path / 'study'))
    yaml.dump(
        dict(format=project.FORMAT, version=6),
        tmp_path / 'study' / project.MARKER)
    yaml.dump(
        dict(type='gauss', sigma=30), tmp_path / 'study' / 'lsfs' / 'r.yaml')
    changes = migration.migrate_project(study.path)
    assert list(changes) == ['lsfs/r.yaml']
    assert study.piece('lsfs', 'r') == dict(
        type='gauss', sigma='30 km/s')


def test_gaussian_beams_are_gaussians():
    # Of the same options, by their beam or a file; in instruments,
    # sums, and the noise
    beam = dict(type='gauss_beam', bmaj=6, bmin=3, bpa=30)
    psf = dict(type='sum', weights=[1, 1], psfs=[
        dict(type='gauss_beam', file='cube.fits'), dict(type='moffat',
                                                       alpha=1, beta=2)])
    config = dict(observations=[
        dict(instrument=dict(psf=beam)), dict(instrument=dict(psf=psf))],
        mock=dict(noise=dict(type='gauss', spatial_correlation=dict(
            type='gauss_beam', bmaj=4, bmin=4))))
    changes = migration.migrate(config, 6)
    assert beam == dict(type='gauss', bmaj=6, bmin=3, bpa=30)
    assert psf['psfs'][0] == dict(type='gauss', file='cube.fits')
    # Of version 18, the noise of every observation is its own
    noises = [o['noise'] for o in config['observations']]
    assert [n['spatial_correlation']['type'] for n in noises] \
        == ['gauss', 'gauss']
    assert len([c for c in changes if c.message == "gauss_beam -> gauss"]) \
        == 3


def test_measured_lsfs_are_profiles():
    # Of the same options (and their steps get their unit); in
    # instruments, sums, and the noise, but not the PSFs of type image
    one = dict(type='image', file='lsf.fits', step=5)
    lsf = dict(type='sum', weights=[1, 1], lsfs=[
        dict(type='images', file='lsfs.fits'), dict(type='gauss', sigma=20)])
    psf = dict(type='image', file='psf.fits')
    config = dict(observations=[
        dict(instrument=dict(lsf=one, psf=psf)),
        dict(instrument=dict(lsf=lsf))],
        mock=dict(noise=dict(type='gauss', spectral_correlation=dict(
            type='image', file='noise.fits'))))
    changes = migration.migrate(config, 6)
    assert one == dict(type='profile', file='lsf.fits', step='5 km/s')
    assert lsf['lsfs'][0] == dict(type='profiles', file='lsfs.fits')
    # Of version 18, the noise of every observation is its own
    assert config['observations'][0]['noise']['spectral_correlation'][
        'type'] == 'profile'
    assert psf['type'] == 'image'
    assert [c.message for c in changes if c.path[-1] == 'type'] == [
        'image -> profile', 'images -> profiles', 'image -> profile']


def test_tables_of_pieces_of_projects_have_their_hdu_in_their_file(tmp_path):
    # A table of a piece of an LSF of a project of version 5
    study = project.create(str(tmp_path / 'study'))
    yaml.dump(
        dict(format=project.FORMAT, version=5),
        tmp_path / 'study' / project.MARKER)
    yaml.dump(
        dict(type='gauss', sigma=dict(
            file='lsf.fits', hdu=1, points='wavelength', column='sigma',
            units=dict(sigma='km/s'))),
        tmp_path / 'study' / 'lsfs' / 'muse.yaml')
    migration.migrate_project(study.path)
    assert study.piece('lsfs', 'muse')['sigma']['file'] == dict(
        file='lsf.fits', hdu=1)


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


def test_the_vertical_balance_is_stated_once():
    # Version 8: the equilibrium of a thick disk is its last dispersion
    # trait, its mass the fluid of the disk; the pressure support of its
    # velocity trait 'mass' is an option of the disk
    # (of lines: of the types line_*, of version 27)
    def thick(equilibrium, **options):
        return dict(
            type='thick_disk', rptraits=dict(type='exponential'),
            rhtraits=dict(type='gauss', zmax=4),
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'), equilibrium=equilibrium,
            emission=dict(type='lines')) | options
    disks = [
        thick(dict(type='jeans', direction='ver')),
        thick(dict(type='self_gravitating', mass='hi'),
              vptraits=[dict(type='mass', pressure_support=dict(
                  type='jeans', mass='hi'))]),
        thick(dict(type='self_gravitating', mass=['hi', 'h2']),
              dptraits=[dict(type='uniform', name='floor')]),
        dict(type='thin_disk', rptraits=dict(type='exponential'),
             vptraits=dict(type='mass', pressure_support=dict(
                 type='self_gravitating', mass=['hi', 'h2'])),
             dptraits=dict(type='uniform'), emission=dict(type='lines'))]
    massive = dict(components=disks, mass=[dict(type='point', name='bh')])
    central = dict(components=[thick(dict(type='central'))])
    changes = migration.migrate(dict(galaxies=[massive, central]), 7)
    # Version 14: the equilibrium is the option equilibrium of the
    # disk, without the name of the trait it was
    fitted = dict(type='uniform')
    assert [disk['dptraits'] for disk in disks[:3]] == [
        [fitted], [fitted], [dict(type='uniform', name='floor')]]
    assert [disk['equilibrium'] for disk in disks[:3]] == [
        dict(gravity='galaxy', direction='ver'), dict(gravity='sheet'),
        dict(gravity='sheet')]
    assert [disk.get('fluid') for disk in disks] == [
        None, 'hi', ['hi', 'h2'], ['hi', 'h2']]
    # The self-gravitating support of a thin disk is that of jeans in
    # the sheet of its fluid
    assert [disk.get('pressure_support') for disk in disks] == [
        None, dict(type='jeans'), None, dict(type='jeans')]
    assert disks[3]['rhtraits'] == dict(type='equilibrium', gravity='sheet')
    assert disks[1]['vptraits'] == [dict(type='mass')]
    assert 'equilibrium' not in disks[3]
    # Without mass, the central equilibrium is that of its rotation
    assert central['components'][0]['equilibrium'] == dict(
        gravity='rotation')
    assert not any(c.message.startswith('by hand') for c in changes)
    from gbkfit.model import galaxy_parser
    for disk in disks[:1]:
        galaxy_parser.load(dict(
            components=[disk | dict(rnodes=[0, 1, 2])],
            mass=[dict(type='point', name='bh')],
            distance=dict(type='parameter')))


def test_the_self_gravitating_support_is_the_sheet_of_its_followers():
    # Without a mass, the sheet of a thin disk is that of the mass disks
    # that follow it
    disk = dict(
        type='thin_disk', name='gas', rptraits=dict(type='exponential'),
        vptraits=dict(type='mass', pressure_support=dict(
            type='self_gravitating')), dptraits=dict(type='uniform'))
    mass = [dict(type='traced_disk', name='gas', component='gas')]
    migration.migrate(dict(galaxies=[dict(components=[disk], mass=mass)]), 7)
    assert disk == dict(
        type='thin_disk', name='gas', rptraits=dict(type='exponential'),
        vptraits=dict(type='mass'), dptraits=dict(type='uniform'),
        pressure_support=dict(type='jeans'),
        rhtraits=dict(type='equilibrium', gravity='sheet'))


@pytest.mark.parametrize('disk, mass, message', [
    (dict(equilibrium=dict(type='central')), True,
     "central equilibrium of a galaxy with mass"),
    (dict(equilibrium=dict(type='self_gravitating', mass='hi'),
          vptraits=dict(type='mass', pressure_support=dict(
              type='jeans', mass='h2'))), False,
     "take different masses"),
    (dict(vptraits=dict(type='mass', pressure_support=dict(
        type='self_gravitating', mass='hi'))), True,
     "is thick, of the self_gravitating pressure support"),
    (dict(type='thin_disk', vptraits=dict(type='mass', pressure_support=dict(
        type='self_gravitating'))), True,
     "give it a mass disk that follows it, or its fluid")])
def test_a_vertical_balance_that_is_not_expressible_is_refused(
        disk, mass, message):
    disk = dict(type='thick_disk', dptraits=dict(type='uniform')) | disk
    galaxy = dict(components=[disk])
    if mass:
        galaxy['mass'] = [dict(type='point', name='bh')]
    with pytest.raises(ConfigError, match=message):
        migration.migrate(dict(galaxies=[galaxy]), 7)


def test_flat_components_keep_their_comments(tmp_path):
    path = tmp_path / 'galaxy.yaml'
    path.write_text(
        'version: 7\n'
        'galaxies:\n'
        '- components:\n'
        '  - type: thin_disk  # the gas\n'
        '    density:\n'
        '      ptraits:\n'
        '        type: exponential\n'
        '    emission:  # its light\n'
        '      type: band\n'
        '      bands: [r]\n')
    migration.migrate_file(str(path))
    text = path.read_text()
    # Of the type continuum_thin_disk, of version 27
    assert 'type: continuum_thin_disk # the gas' in text
    assert 'rptraits:\n' in text and 'density' not in text
    # And the comment of a renamed option, emission -> light, on its
    # options, the component's own of version 27
    assert 'light:' not in text and 'bands: [r] # its light' in text


def test_a_key_replaced_by_its_options_keeps_the_comments():
    # Its own goes to the first of them; theirs, given, go with them
    yaml = ruamel.yaml.YAML()

    def replaced(text, comments):
        config = yaml.load(text)
        old = config['old']
        rules.replace_key(
            config, 'old', dict(old), comments=old if comments else None)
        stream = io.StringIO()
        yaml.dump(config, stream)
        # (one space for the many that align comments)
        return re.sub(' +', ' ', stream.getvalue())

    assert replaced('old: {x: 2, y: 3}  # its own\nb: 4\n', False) \
        == 'x: 2 # its own\ny: 3\nb: 4\n'
    assert replaced('old:\n  x: 2  # of x\n  y: 3\nb: 4\n', True) \
        == 'x: 2 # of x\ny: 3\nb: 4\n'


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


def test_mass_that_traces_a_component_has_its_own_types():
    # Version 8: a mass disk of the surface of a component is a
    # traced_disk, in its layer unless another is given; light_spheroid
    # is traced_spheroid; a disk of a surface law is left as it is
    mass = [
        dict(type='disk', name='gas',
             surface=dict(type='component', component='hi'),
             vertical=dict(type='component', component='hi')),
        dict(type='disk', name='h2',
             surface=dict(type='component', component='co', rstep=0.5),
             vertical=dict(type='component', component='hi')),
        dict(type='disk', name='dust',
             surface=dict(type='component', component='dust'),
             vertical=dict(type='sech2')),
        dict(type='disk', name='hi',
             surface=dict(type='component', component='hi', rstep=0.5),
             vertical=dict(type='component', component='hi')),
        dict(type='light_spheroid', name='lum', component='bulge'),
        dict(type='disk', name='stars',
             surface=dict(type='exponential'), vertical=dict(type='thin'))]
    changes = migration.migrate(dict(galaxies=[dict(mass=mass)]), 7)
    assert mass == [
        dict(type='traced_disk', name='gas', component='hi'),
        dict(type='traced_disk', name='h2', component='co', rstep=0.5,
             vertical=dict(type='component', component='hi')),
        dict(type='traced_disk', name='dust', component='dust',
             vertical=dict(type='sech2')),
        dict(type='traced_disk', name='hi', component='hi', rstep=0.5),
        dict(type='traced_spheroid', name='lum', component='bulge'),
        dict(type='disk', name='stars',
             surface=dict(type='exponential'), vertical=dict(type='thin'))]
    assert not any(c.message.startswith('by hand') for c in changes)
    from gbkfit.model import mass_component_parser
    mass_component_parser.load(mass)


def test_halos_are_renamed():
    # Version 8: nfw_truncated is truncated_nfw; the inner slope of
    # dekel_zhao is gamma, the radius of a dark fraction rfdm, and the
    # age of an SIDM halo age, in the params sections too
    mass = [
        dict(type='spheroid', name='a', profile=dict(type='nfw_truncated')),
        dict(type='spheroid', name='b', profile=dict(type='dekel_zhao'),
             baryons=['a'], dark_fraction=dict(solve='log_m',
                                               bounds=[9, 15])),
        dict(type='spheroid', name='c', profile=dict(type='nfw'),
             baryons=['a'], response=dict(type='sidm')),
        dict(type='spheroid', name='d', profile=dict(type='nfw'),
             baryons=['a'])]
    params = dict(
        properties=dict(
            mass_b_a=1.0, mass_b_r_fdm=5, mass_c_t_age=10,
            mass_b_alpha=2.0),
        derived=dict(x='mass_b_a * 2 + mass_c_t_age'))
    config = dict(galaxies=[dict(mass=mass)], params=params)
    migration.migrate(config, 7)
    assert mass[0] == dict(
        type='halo', name='a', profile=dict(type='truncated_nfw'))
    # Baryons that nothing used
    assert 'baryons' not in mass[3] and mass[2]['baryons'] == ['a']
    assert params == dict(
        properties=dict(
            mass_b_gamma=1.0, mass_b_rfdm=5, mass_c_age=10,
            mass_b_alpha=2.0),
        derived=dict(x='mass_b_gamma * 2 + mass_c_age'))


def test_spheroids_of_dark_matter_are_halos():
    # Version 8: a mass spheroid of the profile of a halo, or that
    # responds to baryons or is given by a dark fraction, is a halo, of
    # the parameterisation and the overdensity of its profile; its
    # response is its contraction, or sidm; a dark fraction of its mass
    # or its scale density is its parameterisation; gnedin04 has the
    # parameters a0 and w, at its values before
    mass = [
        dict(type='disk', name='stars', surface=dict(type='exponential'),
             vertical=dict(type='thin')),
        dict(type='spheroid', name='bulge', profile=dict(type='sersic')),
        dict(type='spheroid', name='a',
             profile=dict(type='nfw', parameters='velocity_concentration',
                          overdensity='200m'),
             baryons=['stars'], response=dict(type='gnedin04')),
        dict(type='spheroid', name='b', profile=dict(type='burkert'),
             baryons=['stars'], response=dict(
                 type='sidm', contraction=dict(type='blumenthal86')),
             dark_fraction=dict(solve='v', bounds=[10, 300])),
        dict(type='spheroid', name='c',
             profile=dict(type='einasto', parameters='density_radius'),
             baryons=['stars'],
             dark_fraction=dict(solve='log_rho', bounds=[5, 9]))]
    params = dict(properties=dict(
        mass_a_v=150, mass_a_c=10, mass_b_c=8, mass_b_fdm=0.5,
        mass_b_r_fdm=5, mass_b_sigma_m=1, mass_b_t_age=10))
    config = dict(galaxies=[dict(mass=mass)], params=params)
    changes = migration.migrate(config, 7)
    assert mass[1] == dict(
        type='spheroid', name='bulge', profile=dict(type='sersic'))
    assert mass[2] == dict(
        type='halo', name='a',
        profile=dict(type='nfw', parameterisation='velocity_concentration'),
        overdensity='200m', baryons=['stars'],
        contraction=dict(type='gnedin04'))
    assert mass[3] == dict(
        type='halo', name='b',
        profile=dict(type='burkert',
                     parameterisation='dark_fraction_concentration'),
        baryons=['stars'], contraction=dict(type='blumenthal86'), sidm=True)
    assert mass[4] == dict(
        type='halo', name='c',
        profile=dict(type='einasto', parameterisation='dark_fraction_radius'),
        baryons=['stars'])
    assert list(params['properties']) == [
        'mass_a_v', 'mass_a_c', 'mass_a_a0', 'mass_a_w', 'mass_b_c',
        'mass_b_fdm', 'mass_b_rfdm', 'mass_b_sigma_m', 'mass_b_age']
    assert params['properties']['mass_a_a0'] == 0.85
    assert params['properties']['mass_a_w'] == 0.8
    assert not any(c.message.startswith('by hand') for c in changes)
    from gbkfit.model import mass_component_parser
    mass_component_parser.load(mass)
    # A dark fraction of another parameter, or a luminous spheroid that
    # responds: by hand
    mass = [
        dict(type='spheroid', name='a', profile=dict(type='einasto'),
             baryons=['b'], dark_fraction=dict(solve='alpha', bounds=[0, 1])),
        dict(type='spheroid', name='b', profile=dict(type='sersic'),
             baryons=['a'], response=dict(type='blumenthal86'))]
    changes = migration.migrate(dict(galaxies=[dict(mass=mass)]), 7)
    assert [c.message.split(':')[0] for c in changes
            if c.message.startswith('by hand')] == ['by hand', 'by hand']
    assert mass[0]['type'] == 'halo' and mass[1]['type'] == 'spheroid'


def test_the_setups_of_a_project_rename_the_parameters_of_its_pieces(
        tmp_path):
    # A setup that names a galaxy piece, with params of its own; and one
    # with a galaxy of its own, whose params are a piece: both renamed
    study = project.create(str(tmp_path / 'study'))
    yaml.dump(dict(format=project.FORMAT, version=7),
              tmp_path / 'study' / project.MARKER)
    disk = dict(type='thin_disk', name='gas', density=dict(ptraits=[
        dict(type='exponential'), dict(type='uniform')]))
    yaml.dump(dict(components=[disk]),
              tmp_path / 'study' / 'galaxies' / 'gas.yaml')
    yaml.dump(dict(properties=dict(ion_pt_a=1, ion_pt1_a=2)),
              tmp_path / 'study' / 'params' / 'ion.yaml')
    yaml.dump(dict(galaxies='gas', params=dict(properties=dict(
        gas_pt_a=1, gas_pt1_a=2))),
              tmp_path / 'study' / 'setups' / 'named.yaml')
    yaml.dump(dict(galaxies=[dict(components=[disk | dict(name='ion')])],
                   params='ion'),
              tmp_path / 'study' / 'setups' / 'inline.yaml')
    migration.migrate_project(study.path)
    named = yaml.load(tmp_path / 'study' / 'setups' / 'named.yaml')
    assert named == dict(galaxies='gas', params=dict(properties=dict(
        gas_rpt_a=1, gas_rpt2_a=2)))
    assert study.piece('params', 'ion') == dict(
        properties=dict(ion_rpt_a=1, ion_rpt2_a=2))
    inline = yaml.load(tmp_path / 'study' / 'setups' / 'inline.yaml')
    assert inline['galaxies'][0]['components'][0]['rptraits'] == [
        dict(type='exponential'), dict(type='uniform')]
    assert study.piece('galaxies', 'gas')['components'][0]['rptraits'] \
        == [dict(type='exponential'), dict(type='uniform')]


def test_the_cosmology_of_distances_is_that_of_the_configuration():
    # Version 8: the cosmology of the distances of the galaxies is that
    # of the configuration (Planck18 by default); direct is parameter,
    # redshift cosmological, and a redshift of its own a fixed parameter
    # of its angular diameter distance
    import astropy.cosmology
    galaxies = [
        dict(name='a', mass=[dict(type='point', name='bh')],
             distance=dict(type='direct', cosmology='WMAP9')),
        dict(name='b', redshift=0.1, mass=[dict(type='point', name='bh')],
             distance=dict(type='redshift', cosmology='WMAP9')),
        dict(name='c', mass=[dict(type='point', name='bh')],
             distance=dict(type='redshift', redshift=0.02,
                           cosmology='WMAP9'))]
    params = dict(properties=dict(
        a_distance=10, a_mass_bh_log_m=8, b_mass_bh_log_m=8,
        c_mass_bh_log_m=8))
    config = dict(galaxies=galaxies, params=params)
    changes = migration.migrate(config, 7)
    assert [g['distance'] for g in galaxies] == [
        dict(type='parameter'), dict(type='cosmological'),
        dict(type='parameter')]
    assert config['cosmology'] == dict(type='published', name='WMAP9')
    distance = astropy.cosmology.WMAP9.angular_diameter_distance(0.02)
    assert list(params['properties']) == [
        'a_distance', 'a_mass_bh_log_m', 'b_mass_bh_log_m',
        'c_mass_bh_log_m', 'c_distance']
    assert params['properties']['c_distance'] == pytest.approx(
        distance.to_value('Mpc'), rel=1e-6)
    assert not any(c.message.startswith('by hand') for c in changes)
    # Planck18, the default: no section
    config = dict(galaxies=[dict(
        mass=[dict(type='point', name='bh')],
        distance=dict(type='direct', cosmology='Planck18'))])
    migration.migrate(config, 7)
    assert 'cosmology' not in config
    # Galaxies of different cosmologies: refused
    galaxies = [
        dict(name='a', distance=dict(type='direct', cosmology='WMAP9')),
        dict(name='b', distance=dict(type='direct'))]
    with pytest.raises(ConfigError, match="different cosmologies"):
        migration.migrate(dict(galaxies=galaxies), 7)


def test_the_setups_of_a_project_take_the_cosmology_of_their_galaxies(
        tmp_path):
    # Of the galaxy pieces they name; a setup whose galaxies have
    # different cosmologies is refused, and the project is left as it
    # was
    study = project.create(str(tmp_path / 'study'))
    yaml.dump(dict(format=project.FORMAT, version=7),
              tmp_path / 'study' / project.MARKER)
    for name, cosmology in (('far', 'WMAP9'), ('near', 'Planck18')):
        yaml.dump(dict(name=name, mass=[dict(type='point', name='bh')],
                       distance=dict(type='direct', cosmology=cosmology)),
                  tmp_path / 'study' / 'galaxies' / f'{name}.yaml')
    yaml.dump(dict(galaxies='far', params=dict(properties=dict(
        far_distance=10, far_mass_bh_log_m=8))),
              tmp_path / 'study' / 'setups' / 'one.yaml')
    yaml.dump(dict(galaxies=['far', 'near'], params=dict(properties={})),
              tmp_path / 'study' / 'setups' / 'both.yaml')
    files = sorted((tmp_path / 'study').rglob('*.yaml'))
    before = {file: file.read_text() for file in files}
    with pytest.raises(ConfigError, match="different cosmologies"):
        migration.migrate_project(study.path)
    assert {file: file.read_text() for file in files} == before
    (tmp_path / 'study' / 'setups' / 'both.yaml').unlink()
    migration.migrate_project(study.path)
    one = yaml.load(tmp_path / 'study' / 'setups' / 'one.yaml')
    assert one['cosmology'] == dict(type='published', name='WMAP9')
    assert project.open(study.path).piece('galaxies', 'far')['distance'] \
        == dict(type='parameter')


def test_the_distances_of_tables_and_profiles_are_assumed_distances():
    # Version 8: the distance D0 that their radii were measured at is
    # their assumed_distance: of mass tables, profile observations and
    # their data, and data pieces of profiles
    table = dict(type='table', name='disk', file='rotmod.dat',
                 radius=dict(column='col1', unit='kpc'), distance=10,
                 velocity=dict(column='col5'))
    profile = dict(type='profile', name='rc', distance=10, data=dict(
        file='rc.ecsv', radius=dict(column='radius'), distance=10,
        vcirc=dict(column='vcirc')))
    config = dict(galaxies=[dict(mass=[table])], observations=[profile])
    migration.migrate(config, 7)
    assert 'distance' not in table and table['assumed_distance'] == 10
    assert profile['assumed_distance'] == 10
    assert config['datasets'][0]['assumed_distance'] == 10
    pieces = migration.rules.PiecesView(datasets=[
        dict(type='profile', file='rc.ecsv', distance=10),
        dict(type='pixel_spectra', data='cube.fits')])
    migration.v8.AssumedDistances().rewrite(pieces)
    assert pieces['datasets'] == [
        dict(type='profile', file='rc.ecsv', assumed_distance=10),
        dict(type='pixel_spectra', data='cube.fits')]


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


def test_the_fitted_noise_of_a_likelihood_is_fitted_noise():
    # Version 9: of the likelihoods of observations and of mock data
    noise = dict(moment1=dict(scale=True, scale_min=0.5, jitter=True))
    config = dict(
        observations=[dict(type='sky', likelihood=dict(
            type='gaussian', missing_residual=3,
            noise=copy.deepcopy(noise), white_floor=0.01))],
        mock=dict(noise=dict(type='gauss', rms=1), likelihood=dict(
            type='gaussian', noise=copy.deepcopy(noise))))
    changes = migration.migrate(config, 8)
    likelihood = config['likelihoods']
    assert list(likelihood) == [
        'type', 'missing_residual', 'fitted_noise', 'white_floor']
    assert likelihood['fitted_noise'] == noise
    assert migration.Change(
        ['mock', 'likelihood'], "noise -> fitted_noise") in changes
    # Of version 10: the mock likelihood, unlike that of the fit, is to
    # be given by hand; of version 18, the noise is the observation's
    assert config['mock'] == {}
    assert config['observations'][0]['noise'] == dict(type='gauss', rms=1)
    assert any(
        change.path == ['mock', 'likelihood']
        and change.message.startswith("by hand: dropped")
        for change in changes)


def test_the_mask_of_slitless_spectra_is_a_slit_mask():
    # Version 9: the option aperture of slitless spectra is slit_mask
    mask = dict(type='shutters', size=[1, 2], pitch=2.5, count=3)
    config = dict(observations=[dict(type='sky', observable=dict(
        type='slitless_spectra', size=[32, 24], aperture=mask,
        sky_sampling=2))])
    migration.migrate(config, 8)
    assert config['observations'][0] == dict(
        type='slitless_spectra', size=[32, 24], slit_mask=mask,
        sky_sampling=2)


def test_slits_are_oriented_by_their_position_angle():
    # Version 9: the rota r of slit spectra (the position angle of +y,
    # across the slit) is slit_pa r - 90 (that of +x, along it), of
    # their observables and their data (in place, or pieces); null stays
    # null (that of the files), and the grids of other types keep their
    # rota
    config = dict(observations=[
        dict(type='sky', observable=dict(
            type='slit_spectra', size=[40], rota=30, slit_width=1.5)),
        dict(type='sky', data=dict(
            type='slit_spectra', data='slit.fits', rota=120.5)),
        dict(type='sky', data=dict(
            type='slit_spectra', data='slit.fits', rota=None)),
        dict(type='sky', observable=dict(type='slit_spectra', size=[40])),
        dict(type='sky', observable=dict(
            type='pixel_spectra', size=[4, 4], rota=30))])
    changes = migration.migrate(config, 8)
    observations = config['observations']
    assert observations[0] == dict(
        type='slit_spectra', size=[40], slit_pa=-60, slit_width=1.5)
    assert config['datasets'][1]['slit_pa'] == 30.5
    assert config['datasets'][2] == dict(
        type='slit_spectra', data='slit.fits', slit_pa=None)
    assert observations[3] == dict(type='slit_spectra', size=[40])
    assert observations[4]['rota'] == 30
    assert not any(c.message.startswith('by hand') for c in changes)
    pieces = migration.rules.PiecesView(datasets=[
        dict(type='slit_spectra', data='slit.fits', rota=0),
        dict(type='pixel_spectra', data='cube.fits', rota=0)])
    migration.v9.SlitPositionAngles().rewrite(pieces)
    assert pieces['datasets'] == [
        dict(type='slit_spectra', data='slit.fits', slit_pa=-90),
        dict(type='pixel_spectra', data='cube.fits', rota=0)]
    # An angle that is not a number is changed by hand
    config = dict(observations=[dict(type='sky', observable=dict(
        type='slit_spectra', size=[40], rota='30'))])
    changes = migration.migrate(config, 8)
    assert config['observations'][0]['rota'] == '30'
    assert any(c.message.startswith('by hand') for c in changes)


def test_the_slit_pa_of_a_migrated_slit_is_the_slit_of_its_rota():
    # The migrated observation is the slit it was: its grid has the rota
    # of the configuration of version 8
    config = dict(observations=[dict(
        type='sky', observable=dict(
            type='slit_spectra', size=[40],
            spectral=dict(size=5, step=10, convention='relativistic'),
            rota=30))])
    migration.migrate(config, 8)
    observation = observation_parser.load(config['observations'][0])
    assert observation.grid().coords.rota == 30
    assert observation.slit_pa() == -60


def test_the_parameters_of_lens_masses_are_named_as_those_of_disks():
    # Version 9: x, y and pa of the masses of a lens are xpos, ypos and
    # posa (of the masses placed by a centre; the shear has only posa, a
    # deflection map neither), in the properties and modes of the params
    # and in expressions; the masses without names are prefixed by their
    # index (none for the first)
    def observation(name, *masses):
        return dict(type='sky', name=name, foreground=dict(lens=dict(
            source_size=[40, 40], source_step=[0.1, 0.1],
            masses=list(masses))))
    config = dict(
        observations=[
            observation(
                'hst', dict(type='epl', name='main'),
                dict(type='shear', name='shear')),
            observation(
                'alma', dict(type='sie'), dict(type='multipole', order=4),
                dict(type='deflection_map', alpha_x='ax.fits',
                     alpha_y='ay.fits'))],
        params=dict(
            properties=dict(
                xpos=0, hst_lens_main_pa=30, hst_lens_main_x=0,
                hst_lens_main_y=0, hst_lens_shear_pa=70,
                hst_lens_shear_gamma=0.05, alma_lens_x=0.1,
                alma_lens_pa=dict(value=10, min=0, max=180),
                alma_lens_mass1_pa='alma_lens_pa + 45',
                alma_lens_mass1_x='alma_lens_x', alma_lens_mass1_y=0,
                alma_lens_y=0, alma_lens_mass2_scale=1),
            modes=dict(alma_lens_pa='mean'),
            derived=dict(offset='hst_lens_main_x - alma_lens_x'),
            transforms=dict(file='t.py', func='f')))
    changes = rewritten(config, 8, 9)
    params = config['params']
    assert list(params['properties']) == [
        'xpos', 'hst_lens_main_posa', 'hst_lens_main_xpos',
        'hst_lens_main_ypos', 'hst_lens_shear_posa', 'hst_lens_shear_gamma',
        'alma_lens_xpos', 'alma_lens_posa', 'alma_lens_mass1_posa',
        'alma_lens_mass1_xpos', 'alma_lens_mass1_ypos', 'alma_lens_ypos',
        'alma_lens_mass2_scale']
    assert params['properties']['alma_lens_mass1_posa'] == \
        'alma_lens_posa + 45'
    assert params['properties']['alma_lens_mass1_xpos'] == 'alma_lens_xpos'
    assert params['modes'] == dict(alma_lens_posa='mean')
    assert params['derived'] == dict(
        offset='hst_lens_main_xpos - alma_lens_xpos')
    assert [c.path for c in changes if c.message.startswith('by hand')] \
        == [['params', 'transforms']]


def rewritten(config, from_version, to_version):
    """
    Rewrite a configuration of a version by the rules of the versions
    after it, up to a version, in place, and return the changes.
    """
    return [
        change for rule in migration.RULES
        if from_version < rule.version() <= to_version
        for change in rule.rewrite(config)]


def test_the_lens_parameters_of_a_project_are_renamed_with_its_pieces(
        tmp_path):
    # Of a params piece with an observation piece; of the params of a
    # setup that names the observation piece; and of a params piece of a
    # setup with its observation in place: their names of version 9, and
    # those of the lens of version 15, which the observation piece and
    # the observation in place share (the piece lenses/lens.yaml, which
    # the setup of the piece names; the other has it in place)
    study = project.create(str(tmp_path / 'study'))
    yaml.dump(dict(format=project.FORMAT, version=8),
              tmp_path / 'study' / project.MARKER)
    hst = dict(type='sky', name='hst', foreground=dict(lens=dict(
        source_size=[40, 40], source_step=[0.1, 0.1],
        masses=[dict(type='sie')])))
    yaml.dump(hst, tmp_path / 'study' / 'observations' / 'hst.yaml')
    yaml.dump(dict(properties=dict(hst_lens_x=0, hst_lens_pa=30)),
              tmp_path / 'study' / 'params' / 'hst.yaml')
    yaml.dump(dict(properties=dict(alma_lens_x=0)),
              tmp_path / 'study' / 'params' / 'alma.yaml')
    yaml.dump(dict(observations='hst', params=dict(properties=dict(
        hst_lens_y=0.1))),
              tmp_path / 'study' / 'setups' / 'named.yaml')
    yaml.dump(dict(observations=[hst | dict(name='alma')], params='alma'),
              tmp_path / 'study' / 'setups' / 'inline.yaml')
    changes = migration.migrate_project(study.path)
    # Of version 19, the parameters of the lens of one piece are named
    # after the piece too
    assert study.piece('params', 'hst') == dict(
        properties=dict(lens_sie_xpos=0, lens_sie_posa=30))
    assert study.piece('params', 'alma') == dict(
        properties=dict(lens_sie_xpos=0))
    lens = dict(name='lens', pieces=dict(type='sie'))
    assert study.piece('lenses', 'lens') == lens
    named = yaml.load(tmp_path / 'study' / 'setups' / 'named.yaml')
    assert named == dict(
        observations='hst', lenses=['lens'],
        params=dict(properties=dict(lens_sie_ypos=0.1)))
    observation = {k: v for k, v in hst.items() if k != 'foreground'}
    assert study.piece('observations', 'hst') == observation
    assert 'observations/hst.yaml' in changes
    assert 'lenses/lens.yaml' in changes
    assert yaml.load(tmp_path / 'study' / 'setups' / 'inline.yaml') == dict(
        observations=[observation | dict(name='alma')], lenses=[lens],
        params='alma')


def with_data(name=None, **options):
    """The configuration of an observation with data (of version 9)."""
    named = {} if name is None else dict(name=name)
    return named | dict(type='sky', data=dict(type='pixel_brightness',
                                             data='image.fits')) | options


def migrated(observation):
    """
    The configuration of an observation of version 9 or 10
    (see with_data) as it is in the current version: without its data,
    which the section datasets of its setup pairs it with (see DATA).
    """
    return {k: v for k, v in observation.items() if k != 'data'}


# The data of an observation of with_data, as the section datasets of
# its setup has them
DATA = dict(type='pixel_brightness', data='image.fits')


def without_data(name=None, **options):
    """The configuration of an observation without data."""
    named = {} if name is None else dict(name=name)
    return named | dict(type='sky', observable=dict(
        type='pixel_brightness', size=[8, 8])) | options


MOMENTS = dict(type='gauss', missing_residual=3)


def test_the_likelihoods_leave_the_observations_for_their_setup():
    # Version 10: one for every observation, if those with data have the
    # same; the default of the others, the Gaussian, counts as theirs
    config = dict(observations=[
        with_data(likelihood=MOMENTS), with_data(likelihood=MOMENTS),
        without_data()])
    changes = migration.migrate(config, 9)
    assert config['likelihoods'] == MOMENTS
    assert list(config) == [
        'version', 'observations', 'datasets', 'likelihoods']
    assert all('likelihood' not in o for o in config['observations'])
    assert migration.Change(
        ['observations', 1, 'likelihood'], "-> section likelihoods") \
        in changes
    assert migration.Change(
        ['likelihoods'], "one likelihood for every observation") in changes
    # None given: none, the default
    config = dict(observations=[with_data(), without_data()])
    migration.migrate(config, 9)
    assert 'likelihoods' not in config
    # A default and another: by name, of those given
    config = dict(observations=[
        with_data('hi', likelihood=dict(type='gauss')),
        with_data('ha', likelihood=MOMENTS), with_data('co')])
    migration.migrate(config, 9)
    assert config['likelihoods'] == dict(hi=dict(type='gauss'), ha=MOMENTS)


def test_observations_without_names_are_named_by_their_labels():
    # Likelihoods by name need names, which are all or none: every
    # observation is named, by its label, the id of its outputs
    config = dict(observations=[
        with_data(likelihood=MOMENTS), with_data(), without_data()])
    changes = migration.migrate(config, 9)
    assert [o['name'] for o in config['observations']] == [
        'observation0', 'observation1', 'observation2']
    assert list(config['observations'][0])[0] == 'name'
    assert config['likelihoods'] == dict(observation0=MOMENTS)
    assert migration.Change(['observations', 2], (
        "name observation2 (its label, the id of its outputs), for the "
        "likelihood given by observation name")) in changes
    # Which the configuration then loads
    from gbkfit.setup import _config
    observations = config['observations']
    likelihoods = _config._load_likelihoods(
        config, _group_of(observations), [None] * len(observations))
    assert list(likelihoods.given()) == ['observation0']
    assert likelihoods.given()['observation0'].missing_residual() == 3


def _group_of(observations):
    """
    A group of a disk and images without data, of the names of the
    configurations of observations.
    """
    from gbkfit.model import galaxy_parser
    from gbkfit.observation import (
        ObservationGroup, ObservationPixelBrightness)
    galaxy = galaxy_parser.load(dict(components=[dict(
        type='continuum_thin_disk', rnodes=[0, 1, 2],
        rptraits=dict(type='exponential'))]))
    return ObservationGroup(galaxy, [
        ObservationPixelBrightness(
            size=(8, 8), name=observation.get('name'))
        for observation in observations])


def test_the_mock_likelihood_of_a_setup_without_data_is_its_likelihoods():
    # That of the fits of the mocks it draws; null: the default
    config = dict(
        observations=[without_data(), without_data()],
        mock=dict(noise=dict(type='gauss', rms=1), likelihood=MOMENTS))
    changes = migration.migrate(config, 9)
    assert config['likelihoods'] == MOMENTS
    assert 'likelihood' not in config['mock']
    assert migration.Change(['mock', 'likelihood'], (
        "-> section likelihoods (of the fits of the mock data, which the "
        "setup prepares)")) in changes
    config = dict(
        observations=[without_data('hi'), without_data('ha')],
        mock=dict(noise=dict(type='gauss', rms=1),
                  likelihood=[None, MOMENTS]))
    migration.migrate(config, 9)
    assert config['likelihoods'] == dict(ha=MOMENTS)
    config = dict(
        observations=[without_data('hi')],
        mock=dict(noise=dict(type='gauss', rms=1), likelihood=[None]))
    changes = migration.migrate(config, 9)
    assert 'likelihoods' not in config
    assert migration.Change(
        ['mock', 'likelihood'], "dropped: the default (Gaussian)") in changes


@pytest.mark.parametrize('observations, mock, by_hand', [
    # The same as the fit: dropped
    ([with_data(likelihood=MOMENTS)], MOMENTS, False),
    ([with_data(likelihood=MOMENTS)], [None], False),
    ([with_data()], dict(type='gauss'), False),
    # Another: dropped, by hand
    ([with_data(likelihood=MOMENTS)], dict(type='gauss'), True),
    ([with_data('a'), without_data('b')], [None, MOMENTS], True),
    ([with_data()], [MOMENTS, MOMENTS], True)])
def test_the_mock_likelihood_of_a_setup_with_data_is_dropped(
        observations, mock, by_hand):
    # The fits of the mocks take the likelihoods of the setup, which
    # are those of its data
    config = dict(observations=observations, mock=dict(
        noise=dict(type='gauss', rms=1), likelihood=mock))
    changes = migration.migrate(config, 9)
    assert 'likelihood' not in config['mock']
    [change] = [c for c in changes if c.path == ['mock', 'likelihood']]
    assert change.message.startswith("by hand: dropped") == by_hand


@pytest.mark.parametrize('section, option', [
    ('mock', 'noise'), ('bootstrap', 'scheme')])
def test_options_of_each_observation_are_by_observation_name(
        section, option):
    # Version 10: one for all if they are all the same, or else by name,
    # of the observations named by their labels if they have none
    first, second = dict(type='gauss', rms=1), dict(type='gauss', rms=2)

    def given(config):
        # Of version 18: the noise of mock data is that of each
        # observation
        if section == 'mock':
            return [o[option] for o in config['observations']]
        return config[section][option]

    config = {
        'observations': [with_data('hi'), with_data('ha')],
        section: {option: [first, first]}}
    changes = migration.migrate(config, 9)
    assert given(config) == ([first, first] if section == 'mock' else first)
    assert migration.Change(
        [section, option], "one for every observation") in changes
    config = {
        'observations': [with_data(), with_data()],
        section: {option: [first, second]}}
    changes = migration.migrate(config, 9)
    assert given(config) == ([first, second] if section == 'mock' else dict(
        observation0=first, observation1=second))
    assert migration.Change(
        [section, option], "by observation name, not by position") \
        in changes
    assert config['observations'][1]['name'] == 'observation1'
    # A list of another length is refused, to rewrite by hand
    config = {
        'observations': [with_data('hi')],
        section: {option: [first, second]}}
    assert any(
        c.path == [section, option]
        and c.message.startswith("by hand: a list of 2 for 1")
        for c in migration.migrate(config, 9))
    assert given(config) == (
        [[first, second]] if section == 'mock' else [first, second])


def test_a_migrated_file_has_its_likelihoods_after_its_observations(
        tmp_path):
    path = tmp_path / 'fit.yaml'
    path.write_text(
        "version: 9\n"
        "# the observations\n"
        "observations:\n"
        "- type: sky\n"
        "  name: hi\n"
        "  data: {type: pixel_brightness, data: hi.fits}\n"
        "  likelihood: {type: gauss, missing_residual: 3}\n"
        "params: {properties: {a: 1}}  # the parameters\n")
    migration.migrate_file(str(path))
    assert path.read_text() == (
        f"version: {VERSION}\n"
        "# the observations\n"
        "observations:\n"
        "- type: sky\n"
        "  name: hi\n"
        "datasets:\n"
        "- {type: pixel_brightness, data: hi.fits}\n"
        "likelihoods: {type: gauss, missing_residual: 3}\n"
        "params: {properties: {a: 1}}  # the parameters\n")


def test_the_likelihoods_of_observation_pieces_move_into_their_setups(
        tmp_path):
    # Of the observation pieces, which lose them, into each setup that
    # names them (as the piece was); a piece without a name, which one
    # needs, is named by hand
    study = project.create(str(tmp_path / 'study'))
    yaml.dump(dict(format=project.FORMAT, version=9),
              tmp_path / 'study' / project.MARKER)
    pieces = tmp_path / 'study' / 'observations'
    yaml.dump(with_data('hi', likelihood=MOMENTS), pieces / 'hi.yaml')
    yaml.dump(with_data(likelihood=MOMENTS), pieces / 'unnamed.yaml')
    setups = tmp_path / 'study' / 'setups'
    yaml.dump(dict(observations=['hi', with_data('ha')]),
              setups / 'joint.yaml')
    yaml.dump(dict(observations=['hi']), setups / 'alone.yaml')
    yaml.dump(dict(observations=[
        'unnamed', with_data(likelihood=dict(type='gauss'))]),
        setups / 'by_hand.yaml')
    changes = migration.migrate_project(study.path)
    assert study.piece('observations', 'hi') == migrated(with_data('hi'))
    assert changes['observations/hi.yaml'][:3] == [
        migration.Change(['likelihood'], (
            "-> the section likelihoods of the setups that name the "
            "piece")),
        migration.Change(['data'], "-> dataset"),
        migration.Change(['dataset'], (
            "removed (was in place): -> the section datasets of the "
            "setups that name the piece"))]
    # Its data, image.fits, are not in the project: its grid is to be
    # given by hand
    assert changes['observations/hi.yaml'][3].message.startswith(
        "by hand: give the piece the options its data gave it")
    joint = yaml.load(setups / 'joint.yaml')
    assert joint == dict(
        observations=['hi', migrated(with_data('ha'))],
        datasets=[DATA, DATA], likelihoods=dict(hi=MOMENTS))
    assert yaml.load(setups / 'alone.yaml') == dict(
        observations=['hi'], datasets=[DATA], likelihoods=MOMENTS)
    by_hand = yaml.load(setups / 'by_hand.yaml')
    assert by_hand['observations'][1]['name'] == 'observation1'
    assert by_hand['likelihoods'] == dict(observation1=dict(type='gauss'))
    assert migration.Change(['likelihoods'], (
        "by hand: name the observation piece 'unnamed' (e.g. "
        "'observation0'), and give its likelihood by that name")) \
        in changes['setups/by_hand.yaml']
    # The datasets of version 21, by position
    assert by_hand['observations'][0] == 'unnamed'
    assert by_hand['datasets'] == [DATA, DATA]


@pytest.mark.parametrize('line_of_sight, depth', [
    (dict(type='flat'), None),
    (dict(type='grid'), None),
    (dict(type='grid', depth=dict(step=0.5)), dict(step=0.5)),
    (dict(type='transfer', depth=dict(extent=120), slab=4, subchannels=2),
     dict(extent=120, slab=4, subchannels=2)),
    (dict(type='transfer', slab=None, subchannels=4), dict(subchannels=4))])
def test_the_line_of_sight_leaves_for_the_depth_of_the_observation(
        line_of_sight, depth):
    # Version 11: the components decide how an observation is evaluated
    # along the line of sight; its depth axis and the options of
    # radiative transfer are its option depth, in the place of the line
    # of sight
    config = dict(observations=[dict(
        type='sky', name='hi', line_of_sight=line_of_sight,
        observable=dict(type='pixel_brightness', size=[8, 8]))])
    changes = migration.migrate(config, 10)
    observation = config['observations'][0]
    assert 'line_of_sight' not in observation
    if depth is None:
        assert list(observation) == ['type', 'name', 'size']
    else:
        assert observation['depth'] == depth
        assert list(observation) == ['type', 'name', 'depth', 'size']
    assert any(
        change.path == ['observations', 0, 'line_of_sight']
        for change in changes)
    # The migrated configuration loads
    group_of_config = setup._config._load_observation_group
    group_of_config(config | dict(galaxies=[dict(components=[dict(
        type='continuum_thin_disk', rnodes=[0, 1, 2],
        rptraits=dict(type='exponential'))])]))


def test_a_migrated_line_of_sight_keeps_the_comments(tmp_path):
    path = tmp_path / 'fit.yaml'
    path.write_text(
        "version: 10\n"
        "observations:\n"
        "- type: sky\n"
        "  # the depth axis\n"
        "  line_of_sight: {type: grid, depth: {step: 0.5}}  # fine\n"
        "  observable: {type: pixel_brightness, size: [8, 8]}\n")
    migration.migrate_file(str(path))
    # The comment after it stays in its column
    lines = path.read_text().splitlines()
    assert lines[:4] == [
        f"version: {VERSION}", "observations:", "- type: pixel_brightness",
        "  # the depth axis"]
    assert lines[4].split() == ['depth:', '{step:', '0.5}', '#', 'fine']
    assert lines[5] == "  size: [8, 8]"


def test_the_data_of_an_observation_are_its_dataset():
    # Version 11: the dataset of an observation, in place or the name of
    # a piece, is its option dataset, in its place; the values of its
    # items keep their option data
    config = dict(observations=[
        dict(type='sky', name='hi', data=dict(
            type='pixel_brightness', data='image.fits'),
            observable=dict(type='pixel_brightness')),
        dict(type='profile', name='rc', data='rotation_curve'),
        dict(type='sky', name='mock', observable=dict(
            type='pixel_brightness', size=[8, 8]))])
    changes = rewritten(config, 10, 12)
    hi, rc, mock = config['observations']
    assert list(hi) == ['type', 'name', 'dataset']
    assert hi['dataset'] == dict(type='pixel_brightness', data='image.fits')
    assert rc == dict(type='profile', name='rc', dataset='rotation_curve')
    assert 'dataset' not in mock and 'data' not in mock
    assert migration.Change(['observations', 0, 'data'], "-> dataset") \
        in changes
    # Version 21: the datasets of the observations are those of the
    # section datasets, in their order, null for one without data
    rewritten(config, 12, VERSION)
    assert config['datasets'] == [
        dict(type='pixel_brightness', data='image.fits'), 'rotation_curve',
        None]
    assert all('dataset' not in o for o in config['observations'])


def test_the_observable_of_an_observation_is_merged_into_it(tmp_path):
    # Version 12: an observation on the sky takes the type of its
    # observable, and the options of its observable at their place; the
    # observations of profiles stay
    config = dict(observations=[
        dict(type='sky', name='hi', observable=dict(
            type='pixel_spectra', size=[8, 8], spectral=dict(size=5)),
            dataset='cube', instrument=dict(psf='kmos')),
        dict(type='profile', name='rc', dataset='rotation_curve'),
        'named'])
    changes = rewritten(config, 11, 12)
    hi, rc, named = config['observations']
    assert list(hi) == [
        'type', 'name', 'size', 'spectral', 'dataset', 'instrument']
    assert hi == dict(
        type='pixel_spectra', name='hi', size=[8, 8],
        spectral=dict(size=5), dataset='cube', instrument=dict(psf='kmos'))
    assert rc == dict(type='profile', name='rc', dataset='rotation_curve')
    assert named == 'named'
    assert migration.Change(
        ['observations', 0, 'observable'],
        "merged: type sky -> pixel_spectra") in changes
    # With the comments of YAML
    path = tmp_path / 'fit.yaml'
    path.write_text(
        "version: 11\n"
        "observations:\n"
        "- type: sky  # a cube\n"
        "  observable:\n"
        "    type: pixel_spectra\n"
        "    size: [8, 8]  # of KMOS\n"
        "  name: kmos\n")
    migration.migrate_file(str(path))
    lines = path.read_text().splitlines()
    assert [line.split() for line in lines[1:]] == [
        ['observations:'], ['-', 'type:', 'pixel_spectra', '#', 'a', 'cube'],
        ['size:', '[8,', '8]', '#', 'of', 'KMOS'], ['name:', 'kmos']]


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


def lensed(name, *masses, **lens):
    """
    An observation of version 14 behind a lens of the given masses.
    """
    return dict(
        type='pixel_brightness', name=name, size=[16, 16],
        foreground=dict(lens=dict(
            source_size=[40, 40], source_step=[0.1, 0.1],
            masses=list(masses)) | lens))


def test_the_lenses_of_observations_become_one_lens():
    # Version 15: identical lenses of a joint fit (their grids aside)
    # become the lens 'lens' of the section lenses, whose parameters the
    # observations share (a tie of one to the other is the one
    # parameter); its strengths are quoted for the galaxy it bent, and
    # its redshift is given by hand
    config = dict(
        galaxies=[dict(redshift=1.5, components=[])],
        observations=[
            lensed('hst', dict(type='sie', name='main'),
                   dict(type='shear', name='shear')),
            lensed('alma', dict(type='sie', name='main'),
                   dict(type='shear', name='shear'), source_size=[80, 80]),
            dict(type='pixel_brightness', name='ground',
                 foreground=dict(lens=None))],
        params=dict(properties=dict(
            hst_lens_main_theta_e=dict(value=1, min=0.5, max=2),
            alma_lens_main_theta_e='hst_lens_main_theta_e',
            hst_lens_shear_gamma=0.05, alma_lens_shear_gamma=0.05,
            hst_lens_main_q='alma_lens_main_q', alma_lens_main_q=0.8),
            derived=dict(e='1 - alma_lens_main_q')))
    changes = rewritten(config, 14, 15)
    assert [list(o) for o in config['observations']] == [
        ['type', 'name', 'size'], ['type', 'name', 'size'], ['type', 'name']]
    assert config['lenses'] == [dict(
        name='lens', source_redshift=1.5, pieces=[
            dict(name='main', type='sie'), dict(name='shear', type='shear')])]
    assert list(config)[:2] == ['galaxies', 'lenses']
    assert config['params'] == dict(properties=dict(
        lens_main_theta_e=dict(value=1, min=0.5, max=2),
        lens_shear_gamma=0.05, lens_main_q=0.8),
        derived=dict(e='1 - lens_main_q'))
    by_hand = [c.path for c in changes if c.message.startswith('by hand')]
    assert by_hand == [['lenses', 0, 'redshift']]


def test_a_multipole_is_an_option_of_the_shape_it_is_tied_to():
    config = dict(
        galaxies=[dict(components=[])],
        observations=[lensed(
            'hst', dict(type='epl', name='main'),
            dict(type='multipole', order=4, name='m4'))],
        params=dict(properties=dict(
            hst_lens_main_theta_e=1, hst_lens_main_posa=30,
            hst_lens_m4_theta_e='hst_lens_main_theta_e',
            hst_lens_m4_xpos='hst_lens_main_xpos',
            hst_lens_m4_ypos=' hst_lens_main_ypos', hst_lens_m4_a=0.02,
            hst_lens_m4_posa='hst_lens_main_posa + 45')))
    changes = rewritten(config, 14, 15)
    # One piece, whose parameters are those of the lens; no redshifts
    assert config['lenses'] == [dict(name='lens', pieces=dict(
        name='main', type='epl', multipoles=[4]))]
    assert config['params']['properties'] == dict(
        lens_theta_e=1, lens_posa=30, lens_a4=0.02,
        lens_posa4='lens_posa + 45')
    assert [c.path for c in changes if c.message.startswith('by hand')] \
        == [['galaxies', 0, 'redshift'], ['lenses', 0, 'redshift'],
            ['lenses', 0, 'source_redshift']]


@pytest.mark.parametrize('scaled', [False, True])
def test_deflection_maps_are_quoted_for_the_galaxies_they_bent(scaled):
    # A map was the deflection of the light of the galaxies it bent (or
    # a scale of one made for another source, by hand then); the
    # redshifts scale it now. Shifted maps keep their shifts
    config = dict(
        galaxies=[dict(redshift=1, components=[])],
        observations=[lensed('muse', dict(
            type='deflection_map', alpha_x='ax.fits', alpha_y='ay.fits',
            scaled=scaled, shifted=True))],
        params=dict(properties=dict(
            muse_lens_scale=0.5, muse_lens_xpos=0.1, muse_lens_ypos=0)
            if scaled else dict(muse_lens_xpos=0.1, muse_lens_ypos=0)))
    changes = rewritten(config, 14, 15)
    assert config['lenses'] == [dict(
        name='lens', source_redshift=1, pieces=dict(
            type='deflection_map', alpha_x='ax.fits', alpha_y='ay.fits',
            shifted=True, quoted=True))]
    assert config['params']['properties'] == dict(lens_xpos=0.1, lens_ypos=0)
    by_hand = [c.path for c in changes if c.message.startswith('by hand')]
    assert by_hand == [['lenses', 0, 'redshift']] + (
        [['lenses', 0, 'pieces']] if scaled else [])


@pytest.mark.parametrize('observations, properties, message', [
    ([lensed('hst', dict(type='sie')), lensed('alma', dict(type='epl'))],
     {}, "different lenses"),
    ([lensed('hst', dict(type='sie', name='main'),
             dict(type='multipole', order=3, name='m3'))],
     dict(hst_lens_m3_theta_e=1), "not tied to a shape"),
    ([lensed('hst', dict(type='sie')), lensed('alma', dict(type='sie'))],
     dict(hst_lens_theta_e=1, alma_lens_theta_e=1.2), "become one")])
def test_lenses_that_cannot_be_one_stop_the_migration(
        observations, properties, message):
    config = dict(
        galaxies=[dict(components=[])], observations=observations,
        params=dict(properties=properties))
    with pytest.raises(ConfigError, match=message):
        rewritten(config, 14, 15)


def test_the_alpha_of_palatini_gravity_takes_the_sign_of_its_action():
    # Version 16: the alpha of Palatini f(R) gravity is negated, as a
    # number, an expression, or free (its bounds and prior turned
    # around), and the expressions that read it read -alpha; of the
    # galaxies of Palatini gravity alone; a prior that cannot be negated
    # is by hand
    config = dict(
        galaxies=[
            dict(name='a', gravity=dict(type='palatini')),
            dict(name='b', gravity=dict(type='palatini')),
            dict(name='c', gravity=dict(type='newton'))],
        params=dict(
            properties=dict(
                a_gravity_alpha=dict(
                    value=-0.5, min=-2, max=0.1,
                    prior=dict(type='gauss_trunc', mean=-0.4, std=0.2,
                               min=-2, max=0)),
                b_gravity_alpha='a_gravity_alpha * 2',
                c_gas_vsys=0),
            derived=dict(x='a_gravity_alpha + b_gravity_alpha')))
    changes = rewritten(config, 15, 16)
    assert config['params'] == dict(
        properties=dict(
            a_gravity_alpha=dict(
                value=0.5, min=-0.1, max=2,
                prior=dict(type='gauss_trunc', mean=0.4, std=0.2,
                           min=0, max=2)),
            b_gravity_alpha='-((-a_gravity_alpha) * 2)',
            c_gas_vsys=0),
        derived=dict(x='(-a_gravity_alpha) + (-b_gravity_alpha)'))
    assert not any(c.message.startswith('by hand') for c in changes)
    config = dict(
        galaxies=dict(gravity=dict(type='palatini')),
        params=dict(properties=dict(gravity_alpha=dict(
            value=1, max=3, prior=dict(type='log_uniform', min=1, max=3)))))
    changes = rewritten(config, 15, 16)
    assert config['params']['properties']['gravity_alpha'] == dict(
        value=-1, min=-3, prior=dict(type='log_uniform', min=1, max=3))
    assert [c.message for c in changes] == [
        "by hand: negate its prior (Palatini f(R): alpha has the opposite "
        "sign)"]


def test_a_params_piece_of_palatini_gravity_is_negated_once(tmp_path):
    # Of a project: the params piece that two setups name, of a galaxy
    # piece of Palatini gravity, is negated once; the params of a setup
    # with its galaxy in place too
    study = project.create(str(tmp_path / 'study'))
    yaml.dump(dict(format=project.FORMAT, version=15),
              tmp_path / 'study' / project.MARKER)
    galaxy = dict(name='dwarf', gravity=dict(type='palatini'))
    yaml.dump(galaxy, tmp_path / 'study' / 'galaxies' / 'dwarf.yaml')
    yaml.dump(dict(properties=dict(dwarf_gravity_alpha=-0.3)),
              tmp_path / 'study' / 'params' / 'dwarf.yaml')
    for name in ('one', 'two'):
        yaml.dump(dict(galaxies='dwarf', params='dwarf'),
                  tmp_path / 'study' / 'setups' / f'{name}.yaml')
    yaml.dump(dict(galaxies=[galaxy], params=dict(properties=dict(
        dwarf_gravity_alpha=-0.2))),
              tmp_path / 'study' / 'setups' / 'inline.yaml')
    migration.migrate_project(study.path)
    assert study.piece('params', 'dwarf') == dict(
        properties=dict(dwarf_gravity_alpha=0.3))
    inline = yaml.load(tmp_path / 'study' / 'setups' / 'inline.yaml')
    assert inline['params'] == dict(properties=dict(
        dwarf_gravity_alpha=0.2))


def test_the_mass_of_a_lens_has_a_place_on_the_sky():
    # Version 17: a galaxy that a lens bends light by has its mass at a
    # centre (if a mass component lies at it) and in a plane (if one
    # lies in it) of its own: tied to the first component that its mass
    # follows, else moves, else the first (its plane to the first disk),
    # at 0 without components; a galaxy that no lens takes has none, and
    # one whose mass all follows components neither
    config = dict(
        galaxies=[
            dict(name='a', components=[
                dict(type='thin_disk', name='light'),
                dict(type='thin_disk', name='gas',
                     vptraits=[dict(type='mass')])],
                mass=[dict(type='halo', name='halo'), dict(
                    type='disk', name='stars',
                    surface=dict(type='exponential'))]),
            dict(name='b', mass=[dict(type='halo', name='halo')]),
            dict(name='c', components=[dict(type='thin_disk', name='s')],
                 mass=[dict(type='traced_disk', name='s', component='s')]),
            dict(name='d', components=[dict(type='thin_disk', name='g')],
                 mass=[dict(type='halo', name='halo')])],
        lenses=[
            dict(name='near', redshift=0.3, pieces=[
                dict(type='mass', galaxy='a'), dict(type='shear')]),
            dict(name='far', redshift=0.5, pieces=[
                dict(type='mass', galaxy='b'),
                dict(type='mass', galaxy='c')])],
        params=dict(properties=dict(a_gas_xpos=0)))
    changes = rewritten(config, 16, 17)
    assert config['params']['properties'] == dict(
        a_gas_xpos=0, a_mass_xpos='a_gas_xpos', a_mass_ypos='a_gas_ypos',
        a_mass_posa='a_gas_posa', a_mass_incl='a_gas_incl', b_mass_xpos=0,
        b_mass_ypos=0)
    assert not any(c.message.startswith('by hand') for c in changes)


def test_the_mass_of_a_lens_piece_of_a_project_has_a_place(tmp_path):
    # Of a project: the params of a setup whose lens piece takes a
    # galaxy piece get the place of its mass
    study = project.create(str(tmp_path / 'study'))
    yaml.dump(dict(format=project.FORMAT, version=16),
              tmp_path / 'study' / project.MARKER)
    yaml.dump(dict(name='dwarf', components=[dict(
        type='thin_disk', name='gas', vptraits=dict(type='mass'))],
        mass=[dict(type='point', name='bh')]),
        tmp_path / 'study' / 'galaxies' / 'dwarf.yaml')
    yaml.dump(dict(name='lens', redshift=0.3, pieces=[
        dict(type='mass', galaxy='dwarf')]),
        tmp_path / 'study' / 'lenses' / 'lens.yaml')
    yaml.dump(dict(galaxies='dwarf', lenses='lens', params=dict(
        properties=dict(dwarf_gas_xpos=0))),
        tmp_path / 'study' / 'setups' / 'fit.yaml')
    migration.migrate_project(study.path)
    setup = yaml.load(tmp_path / 'study' / 'setups' / 'fit.yaml')
    assert setup['params']['properties'] == dict(
        dwarf_gas_xpos=0, dwarf_mass_xpos='dwarf_gas_xpos',
        dwarf_mass_ypos='dwarf_gas_ypos')


def test_the_noise_of_mock_data_goes_into_the_observations():
    # Version 18: the noise of the section mock is the noise of each
    # observation: one for every observation, or one for each by name
    noise = dict(type='gauss', rms=0.01)
    config = dict(
        observations=[
            dict(type='pixel_spectra', name='hi', dataset=dict(type='x')),
            dict(type='pixel_moments', name='ha')],
        mock=dict(noise=noise, nmocks=2))
    rewritten(config, 17, 18)
    assert [list(o) for o in config['observations']] == [
        ['type', 'name', 'dataset', 'noise'], ['type', 'name', 'noise']]
    assert all(o['noise'] == noise for o in config['observations'])
    assert config['mock'] == dict(nmocks=2)
    other = dict(type='poisson', gain=10)
    config = dict(
        observations=[dict(type='pixel_spectra', name='hi'),
                      dict(type='pixel_moments', name='ha')],
        mock=dict(noise=dict(hi=noise, ha=other)))
    rewritten(config, 17, 18)
    assert [o['noise'] for o in config['observations']] == [noise, other]
    assert config['mock'] == {}


def test_the_noise_a_setup_gives_an_observation_piece_is_given_by_hand(
        tmp_path):
    # Of a project: an observation piece can be named by several setups,
    # each with its noise; the migration stops, and leaves the project
    # as it was
    study = project.create(str(tmp_path / 'study'))
    yaml.dump(dict(format=project.FORMAT, version=17),
              tmp_path / 'study' / project.MARKER)
    yaml.dump(dict(type='pixel_spectra', name='hi'),
              tmp_path / 'study' / 'observations' / 'hi.yaml')
    yaml.dump(dict(observations='hi', mock=dict(noise='radio')),
              tmp_path / 'study' / 'setups' / 'mock.yaml')
    with pytest.raises(ValueError, match="observation piece 'hi'"):
        migration.migrate_project(study.path)
    assert yaml.load(tmp_path / 'study' / 'setups' / 'mock.yaml') == dict(
        observations='hi', mock=dict(noise='radio'))
    assert project.open(study.path).version() == 17


def test_the_parameters_of_a_lens_of_one_piece_are_named_after_it():
    # Version 19: lens_theta_e of a lens of one SIE is lens_sie_theta_e
    # (a piece is named after its type by default), in keys, modes and
    # expressions; not those of a galaxy whose name starts with the
    # lens's, nor those of a lens of several pieces
    config = dict(
        galaxies=[dict(name='lens_b')],
        lenses=[
            dict(name='lens', pieces=[dict(type='sie')]),
            dict(name='far', pieces=dict(type='epl', name='main')),
            dict(name='pair', pieces=[
                dict(type='sie', name='main'), dict(type='shear')])],
        params=dict(
            properties=dict(
                lens_theta_e=1, lens_q='lens_theta_e * 0.5',
                far_slope=2, lens_b_gas_vsys=3, pair_main_q=0.8),
            priors=[dict(type='joint', expr='far_slope - lens_q')]))
    rewritten(config, 18, 19)
    assert config['params'] == dict(
        properties=dict(
            lens_sie_theta_e=1, lens_sie_q='lens_sie_theta_e * 0.5',
            far_main_slope=2, lens_b_gas_vsys=3, pair_main_q=0.8),
        priors=[dict(type='joint', expr='far_main_slope - lens_sie_q')])


def test_the_footprint_of_moment_maps_is_one_of_their_dataset():
    # Version 20: the footprint of the maps of moments, the same for
    # all, is that of the dataset (in place in an observation, or a
    # piece); those of moments of regions go; different ones stop the
    # migration
    maps = dict(
        type='pixel_moments',
        moment0=dict(data='m0.fits', footprint='field.fits'),
        moment1=dict(data='m1.fits', footprint='field.fits'))
    regions = dict(
        type='region_moments', moment1=dict(data='m1.fits', footprint='f'))
    pieces = migration.rules.PiecesView(
        observations=[dict(type='pixel_moments', dataset=copy.deepcopy(maps))],
        datasets=[regions])
    changes = rewritten(pieces, 19, 20)
    assert pieces['observations'][0]['dataset'] == dict(
        type='pixel_moments', moment0=dict(data='m0.fits'),
        moment1=dict(data='m1.fits'), footprint='field.fits')
    assert pieces['datasets'] == [
        dict(type='region_moments', moment1=dict(data='m1.fits'))]
    assert [change.path for change in changes] == [
        ['datasets', 0, 'moment1', 'footprint'],
        ['observations', 0, 'dataset', 'footprint']]
    maps['moment1']['footprint'] = 'other.fits'
    with pytest.raises(ValueError, match="different footprints"):
        rewritten(migration.rules.PiecesView(datasets=[maps]), 19, 20)


def test_the_dataset_of_an_observation_pairs_it_in_its_setup():
    # Version 21: the dataset of an observation is in the section
    # datasets, at its place (null for an observation without data); the
    # dataset of a profile takes its type; the pixel weights stay
    weights = dict(
        component='disk', traits=[dict(type='azimuth_power', power=2)])
    config = dict(
        observations=[
            dict(type='pixel_spectra', smooth_weights=True,
                 dataset=dict(type='pixel_spectra', data='cube.fits'),
                 pixel_weights=weights),
            dict(type='pixel_moments', size=[8, 8]),
            dict(type='profile', dataset=dict(
                file='rc.ecsv', radius=dict(column='r')))],
        likelihoods=dict(type='gauss', missing_residual=3))
    changes = rewritten(config, 20, 21)
    assert list(config) == ['observations', 'datasets', 'likelihoods']
    assert config['observations'] == [
        dict(type='pixel_spectra', smooth_weights=True,
             pixel_weights=weights),
        dict(type='pixel_moments', size=[8, 8]),
        dict(type='profile')]
    assert config['datasets'] == [
        dict(type='pixel_spectra', data='cube.fits'), None,
        dict(type='profile', file='rc.ecsv', radius=dict(column='r'))]
    assert config['likelihoods'] == dict(type='gauss', missing_residual=3)
    assert changes == [migration.Change(['datasets'], (
        "the datasets of the observations, in their order, from them"))]
    # An observation without data is paired with none
    config = dict(observations=[dict(type='pixel_brightness', size=8)])
    assert rewritten(config, 20, 21) == []
    assert config == dict(observations=[
        dict(type='pixel_brightness', size=8)])


def test_a_migrated_file_has_its_datasets_after_its_observations(tmp_path):
    path = tmp_path / 'fit.yaml'
    path.write_text(
        "version: 20\n"
        "# the observations\n"
        "observations:\n"
        "- type: pixel_brightness  # an image\n"
        "  name: hi\n"
        "  dataset: {type: pixel_brightness, data: hi.fits}\n"
        "params: {properties: {a: 1}}  # the parameters\n")
    migration.migrate_file(str(path))
    assert path.read_text() == (
        f"version: {VERSION}\n"
        "# the observations\n"
        "observations:\n"
        "- type: pixel_brightness  # an image\n"
        "  name: hi\n"
        "datasets:\n"
        "- {type: pixel_brightness, data: hi.fits}\n"
        "params: {properties: {a: 1}}  # the parameters\n")


def test_the_datasets_of_observation_pieces_pair_them_in_their_setups(
        tmp_path, caplog):
    # Of a project: the observation pieces lose their datasets, into
    # each setup that names them, at their places (the setups stay as
    # they were written); a named dataset piece stays named, and an
    # untyped one (of a profile) takes its type. A piece takes the
    # sampling (and the unit) its data gave it, but what it gives
    # itself, so that it stands alone; one whose data cannot be read is
    # left without them, with a warning
    import logging
    from astropy.io import fits
    import numpy as np
    study = project.create(str(tmp_path / 'study'))
    folder = tmp_path / 'study'
    yaml.dump(dict(format=project.FORMAT, version=20),
              folder / project.MARKER)
    fits.writeto(folder / 'data' / 'hi.fits', np.ones((6, 8)),
                 fits.Header(dict(BUNIT='Jy')))
    yaml.dump(dict(type='pixel_brightness', dataset='hi', median_size=3),
              folder / 'observations' / 'hi.yaml')
    yaml.dump(dict(type='pixel_brightness', name='ha', rval=[1, 2],
                   dataset=dict(type='pixel_brightness', data='data/hi.fits')),
              folder / 'observations' / 'ha.yaml')
    yaml.dump(dict(type='profile', name='rc', dataset='rc'),
              folder / 'observations' / 'rc.yaml')
    hi = dict(type='pixel_brightness', data='data/hi.fits')
    yaml.dump(hi, folder / 'datasets' / 'hi.yaml')
    yaml.dump(dict(file='rc.ecsv', radius=dict(column='r')),
              folder / 'datasets' / 'rc.yaml')
    setups = folder / 'setups'
    yaml.dump(dict(observations='hi'), setups / 'alone.yaml')
    yaml.dump(dict(observations=['hi', 'ha']), setups / 'joint.yaml')
    yaml.dump(dict(observations=[dict(name='other', use='hi'), 'rc']),
              setups / 'renamed.yaml')
    with caplog.at_level(logging.WARNING, 'gbkfit.migration'):
        changes = migration.migrate_project(study.path)
    sampling = dict(size=[8, 6], step=[1.0, 1.0], rpix=[3.5, 2.5], rota=0.0)
    assert study.piece('observations', 'hi') == dict(
        type='pixel_brightness', **sampling, rval=[0.0, 0.0], unit='Jy',
        median_size=3)
    assert study.piece('observations', 'ha') == dict(
        type='pixel_brightness', name='ha', **sampling, unit='Jy',
        rval=[1, 2])
    assert observation_parser.load(
        study.piece('observations', 'hi')).size() == (8, 6)
    assert migration.Change(['size'], "from its data") \
        in changes['observations/hi.yaml']
    # The data of the profile are missing: the piece is as it was, but
    # its dataset, and the change is to make by hand
    assert study.piece('observations', 'rc') == dict(
        type='profile', name='rc')
    [by_hand] = [
        c for c in changes['observations/rc.yaml'] if c.path == []]
    assert by_hand.message.startswith(
        "by hand: give the piece the options its data gave it")
    assert "observation piece 'rc'" in caplog.text
    assert study.piece('datasets', 'hi') == hi
    assert study.piece('datasets', 'rc') == dict(
        type='profile', file='rc.ecsv', radius=dict(column='r'))
    assert changes['observations/hi.yaml'][0] == migration.Change(
        ['dataset'], (
            "removed (was 'hi'): -> the section datasets of the setups "
            "that name the piece"))
    assert yaml.load(setups / 'alone.yaml') == dict(
        observations='hi', datasets=['hi'])
    assert yaml.load(setups / 'joint.yaml') == dict(
        observations=['hi', 'ha'],
        datasets=['hi', dict(type='pixel_brightness', data='data/hi.fits')])
    assert yaml.load(setups / 'renamed.yaml') == dict(
        observations=[dict(name='other', use='hi'), 'rc'],
        datasets=['hi', 'rc'])
    assert project.open(study.path).version() == VERSION
    # Whose pieces the setups then have in place, in their order
    config, sources = project.resolve(
        yaml.load(setups / 'renamed.yaml'), str(setups / 'renamed.yaml'),
        study)
    assert config['datasets'] == [hi, study.piece('datasets', 'rc')]
    assert sources.datasets == ['datasets/hi.yaml', 'datasets/rc.yaml']


def test_a_piece_takes_the_options_of_its_data_once_it_is_current(
        tmp_path):
    # Its options that later versions removed (galaxies, version 22)
    # are gone by then: the code of today reads only the format of today
    from astropy.io import fits
    import numpy as np
    study = project.create(str(tmp_path / 'study'))
    folder = tmp_path / 'study'
    yaml.dump(dict(format=project.FORMAT, version=20),
              folder / project.MARKER)
    fits.writeto(folder / 'data' / 'hi.fits', np.ones((6, 8)),
                 fits.Header(dict(BUNIT='Jy')))
    yaml.dump(dict(type='pixel_brightness', galaxies=['disk'],
                   dataset=dict(type='pixel_brightness', data='data/hi.fits')),
              folder / 'observations' / 'hi.yaml')
    changes = migration.migrate_project(study.path)
    assert study.piece('observations', 'hi') == dict(
        type='pixel_brightness', size=[8, 6], step=[1.0, 1.0],
        rpix=[3.5, 2.5], rota=0.0, rval=[0.0, 0.0], unit='Jy')
    assert migration.Change(['size'], "from its data") \
        in changes['observations/hi.yaml']
    assert not any(
        change.message.startswith("by hand")
        for change in changes['observations/hi.yaml'])


def test_what_an_observation_sees_moves_into_the_section_seen():
    # Version 22: the options galaxies and components of the
    # observations are the section seen of their setup, after them, one
    # item for each observation (null for everything); components alone
    # of one galaxy seen are qualified by its name when there are
    # several galaxies
    config = dict(
        galaxies=[dict(name='ngc1'), dict(name='ngc2')],
        observations=[
            dict(type='pixel_moments', galaxies=['ngc1'],
                 components=['disk']),
            dict(type='pixel_moments', components=['ngc1.disk', 'ngc2.gas']),
            dict(type='pixel_moments', galaxies=['ngc2']),
            dict(type='pixel_moments', lines=['ha'])],
        datasets=[None, None, None, None])
    changes = rewritten(config, 21, 22)
    assert list(config) == ['galaxies', 'observations', 'seen', 'datasets']
    assert config['observations'] == [
        dict(type='pixel_moments'), dict(type='pixel_moments'),
        dict(type='pixel_moments'), dict(type='pixel_moments', lines=['ha'])]
    assert config['seen'] == [
        ['ngc1.disk'], ['ngc1.disk', 'ngc2.gas'], ['ngc2'], None]
    assert changes == [migration.Change(['seen'], (
        "what each observation sees of the galaxies, in their order, from "
        "their options galaxies and components"))]
    # Of one galaxy, the components stay alone; a setup whose
    # observations see everything has no section seen
    config = dict(
        galaxies=dict(components=[]),
        observations=dict(type='pixel_brightness', components=['bulge']))
    rewritten(config, 21, 22)
    assert config['seen'] == [['bulge']]
    config = dict(observations=[dict(type='pixel_brightness')])
    assert rewritten(config, 21, 22) == []
    assert 'seen' not in config


def test_what_observation_pieces_see_moves_into_their_setups(tmp_path):
    # Of a project: the observation pieces lose the options, which go to
    # the section seen of each setup that names them
    study = project.create(str(tmp_path / 'study'))
    folder = tmp_path / 'study'
    yaml.dump(dict(format=project.FORMAT, version=21),
              folder / project.MARKER)
    yaml.dump(dict(type='pixel_brightness', size=[8, 8], galaxies=['a']),
              folder / 'observations' / 'image.yaml')
    yaml.dump(dict(type='pixel_brightness', size=[8, 8]),
              folder / 'observations' / 'all.yaml')
    yaml.dump(dict(name='a', components=[]), folder / 'galaxies' / 'a.yaml')
    yaml.dump(dict(name='b', components=[]), folder / 'galaxies' / 'b.yaml')
    setups = folder / 'setups'
    yaml.dump(dict(galaxies=['a', 'b'], observations=['image', 'all']),
              setups / 'joint.yaml')
    changes = migration.migrate_project(study.path)
    assert study.piece('observations', 'image') == dict(
        type='pixel_brightness', size=[8, 8])
    assert changes['observations/image.yaml'] == [migration.Change(
        ['galaxies'], (
            "removed (was ['a']): -> the section seen of the setups that "
            "name the piece"))]
    assert yaml.load(setups / 'joint.yaml') == dict(
        galaxies=['a', 'b'], observations=['image', 'all'],
        seen=[['a'], None])


def test_a_point_psf_or_lsf_is_none():
    # Version 23: a PSF or LSF of the type point (alone: none) is left
    # out, of instruments and of the correlations of noise; a point term
    # of a convolution too (it did nothing); one of a sum is replaced by
    # hand
    config = dict(
        observations=[
            dict(type='pixel_spectra', instrument=dict(
                psf=dict(type='point'), lsf=dict(type='gauss', sigma=1))),
            dict(type='pixel_brightness', instrument=dict(psf=dict(
                type='convolution',
                psfs=[dict(type='point'), dict(type='gauss', sigma=1)]))),
            dict(type='pixel_brightness', instrument=dict(psf=dict(
                type='sum', weights=[0.3, 0.7],
                psfs=[dict(type='point'), dict(type='gauss', sigma=1)])))],
        datasets=[dict(
            type='pixel_spectra', data='cube.fits',
            spectral_correlation=dict(type='point')), None, None],
        galaxies=[dict(components=[dict(type='point', name='bh')])])
    changes = rewritten(config, 22, 23)
    assert config['observations'][0]['instrument'] == dict(
        lsf=dict(type='gauss', sigma=1))
    assert config['observations'][1]['instrument']['psf']['psfs'] == [
        dict(type='gauss', sigma=1)]
    assert config['datasets'][0] == dict(
        type='pixel_spectra', data='cube.fits')
    # Point components are not PSFs
    assert config['galaxies'] == [
        dict(components=[dict(type='point', name='bh')])]
    [by_hand] = [c for c in changes if c.message.startswith('by hand')]
    assert by_hand.path == [
        'observations', 2, 'instrument', 'psf', 'psfs', 0]


def test_a_point_lsf_piece_is_taken_out_by_hand(tmp_path):
    study = project.create(str(tmp_path / 'study'))
    folder = tmp_path / 'study'
    yaml.dump(dict(format=project.FORMAT, version=22),
              folder / project.MARKER)
    yaml.dump(dict(type='point'), folder / 'lsfs' / 'point.yaml')
    changes = migration.migrate_project(study.path)
    [change] = changes['lsfs/point.yaml']
    assert change.message.startswith("by hand: a point is no LSF")


def test_the_light_options_of_observations_become_their_tracer():
    # Version 24: an observation says what its data trace (tracer):
    # lines of named lines, losvd of the continuum, continuum of a band
    config = dict(
        bands=dict(mine='5000 Angstrom'),
        observations=[
            dict(type='pixel_moments', lines=['halpha']),
            dict(type='region_moments', lines=[], continuum=True),
            dict(type='pixel_brightness', band='mine'),
            dict(type='pixel_spectra'),
            dict(type='pixel_spectra', continuum=True)],
        galaxies=[dict(components=[dict(
            type='thin_disk', name='disk', emission=dict(type='lines'))])])
    changes = rewritten(config, 23, 24)
    tracers = [o.get('tracer') for o in config['observations']]
    assert tracers == [
        dict(type='lines', lines=['halpha']), dict(type='losvd'),
        dict(type='continuum', band='mine'), None, dict(type='losvd')]
    assert not any(
        key in o for o in config['observations']
        for key in ('lines', 'continuum', 'band'))
    # One that saw the lines too sees them by hand, in an observation
    # of their own
    [by_hand] = [c for c in changes if c.message.startswith('by hand')]
    assert by_hand.path == ['observations', 4, 'tracer']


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


def test_the_bands_that_gbkfit_knew_are_declared():
    # Version 24: GBKFIT knows no bands: those it knew that a
    # configuration names are declared in its section bands, with their
    # wavelengths
    config = dict(
        galaxies=[dict(components=[dict(
            type='thin_disk', name='stars',
            emission=dict(type='band', bands=['sdss_r', 'mine']))])],
        bands=dict(mine='5000 Angstrom'),
        observations=[dict(type='pixel_brightness', band='twomass_ks')])
    rewritten(config, 23, 24)
    assert config['bands'] == {
        'mine': '5000 Angstrom', 'sdss_r': '6166 Angstrom',
        'twomass_ks': '2.159 um'}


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


def test_an_instrument_has_the_parts_of_its_kind():
    # Version 28: an image takes no LSF and visibilities no PSF; those
    # dumps wrote as null are removed, one given (refused before too) is
    # left to be removed by hand
    config = dict(observations=[
        dict(type='pixel_brightness', instrument=dict(
            psf=dict(type='gauss', sigma=1), lsf=None)),
        dict(type='visibilities', instrument=dict(psf=None, lsf=None)),
        dict(type='pixel_spectra', instrument=dict(psf=None, lsf=None)),
        dict(type='pixel_brightness', instrument=dict(
            lsf=dict(type='gauss', sigma='5 km/s')))])
    changes = rewritten(config, 27, 28)
    image, visibilities, cube, bad = config['observations']
    assert image['instrument'] == dict(psf=dict(type='gauss', sigma=1))
    assert visibilities['instrument'] == dict(lsf=None)
    assert cube['instrument'] == dict(psf=None, lsf=None)
    assert 'lsf' in bad['instrument']
    assert [change.path for change in changes] == [
        ['observations', 0, 'instrument', 'lsf'],
        ['observations', 1, 'instrument', 'psf'],
        ['observations', 3, 'instrument', 'lsf']]
    assert changes[-1].message.startswith("by hand")


def test_spectral_axes_name_their_frames_and_kinds_in_words():
    # Version 29: the codes of FITS of the rest frames and the types of
    # spectral axes become words (type becomes kind, at its place), and
    # so do the codes of CASA of the frames of coverages; a value that
    # was no code is left to change by hand
    config = dict(
        datasets=[dict(type='pixel_spectra', spectral=dict(
            type='AWAV', rest='6658.8 Angstrom', frame='BARYCENT'))],
        observations=[
            dict(type='pixel_spectra', spectral=dict(frame='LSRK')),
            dict(type='visibilities', coverage=dict(frame='BARY')),
            dict(type='pixel_spectra', spectral=dict(frame='LSR'))])
    changes = rewritten(config, 28, 29)
    dataset = config['datasets'][0]
    cube, visibilities, bad = config['observations']
    assert list(dataset['spectral']) == ['kind', 'rest', 'frame']
    assert dataset['spectral']['kind'] == 'air_wavelength'
    assert dataset['spectral']['frame'] == 'barycentric'
    assert cube['spectral'] == dict(frame='lsrk')
    assert visibilities['coverage'] == dict(frame='barycentric')
    assert bad['spectral'] == dict(frame='LSR')
    assert [change.message for change in changes[:2]] == [
        "type: AWAV -> kind: air_wavelength", "BARYCENT -> barycentric"]
    assert changes[-1].path == ['observations', 2, 'spectral', 'frame']
    assert changes[-1].message.startswith("by hand")


def test_relations_of_nihao_name_it():
    # Version 30: relations.dz_s1 and dz_c2 become dz_s1_nihao and
    # dz_c2_nihao in the expressions of params; those of APOSTLE stay
    config = dict(params=dict(
        properties=dict(
            mass_halo_s1='relations.dz_s1(log_mstar, log_mvir)',
            mass_halo_c2='relations.dz_c2_apostle(log_mstar, log_mvir)'),
        derived=dict(c2='relations.dz_c2(10.5, 12)')))
    changes = rewritten(config, 29, 30)
    properties = config['params']['properties']
    assert properties['mass_halo_s1'] == \
        'relations.dz_s1_nihao(log_mstar, log_mvir)'
    assert properties['mass_halo_c2'] == \
        'relations.dz_c2_apostle(log_mstar, log_mvir)'
    assert config['params']['derived'] == dict(
        c2='relations.dz_c2_nihao(10.5, 12)')
    assert [change.path for change in changes] == [
        ['params', 'properties'], ['params', 'derived']]


def test_solves_and_soft_bounds_name_their_options_as_priors_do():
    # Version 31: Gaussian solves give std and std_aicp (were sigma and
    # sigma_aicp), soft bounds min and max (were lower and upper)
    config = dict(params=dict(
        properties=dict(
            scale=dict(solve=dict(type='gauss', mean=1, sigma=0.5)),
            weights=[dict(solve=dict(
                type='gauss', mean=0, sigma_aicp=[0.1, 10],
                likelihood='profiled'))]),
        priors=[
            dict(type='bound', expr='a', lower=0, upper=2, std=0.1),
            dict(type='gauss', expr='a', mean=0, std=1)]))
    changes = rewritten(config, 30, 31)
    params = config['params']
    assert params['properties']['scale']['solve'] == dict(
        type='gauss', mean=1, std=0.5)
    assert params['properties']['weights'][0]['solve'] == dict(
        type='gauss', mean=0, std_aicp=[0.1, 10], likelihood='profiled')
    assert params['priors'] == [
        dict(type='bound', expr='a', min=0, max=2, std=0.1),
        dict(type='gauss', expr='a', mean=0, std=1)]
    assert len(changes) == 4
