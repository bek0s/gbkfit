"""
Tests for the migration of what was said of the mass of galaxies and of
lenses (see gbkfit.migration).
"""

import astropy.cosmology
import pytest
import ruamel.yaml

from gbkfit import migration, project
from gbkfit.config import ConfigError
from gbkfit.model import galaxy_parser, mass_component_parser
from support.migration import rewritten


yaml = ruamel.yaml.YAML(typ='safe')


def test_radii_of_mass_tables_are_migrated_to_a_quantity():
    table = dict(
        type='table', name='gas', radii=[1, 2], radius_unit='kpc',
        velocities=[50, 80])
    migration.migrate(dict(galaxies=[dict(mass=[table])]), 2)
    assert table == dict(
        type='table', name='gas', radii=dict(value=[1, 2], unit='kpc'),
        velocities=[50, 80])


def test_a_mass_table_alone_is_migrated_too():
    # Only the tables of a list of components used to be migrated
    table = dict(type='table', radii=[1, 2], radius_unit='kpc')
    changes = migration.migrate(dict(galaxies=[dict(mass=table)]), 2)
    assert table == dict(type='table', radii=dict(value=[1, 2], unit='kpc'))
    assert ['galaxies', 0, 'mass'] in [change.path for change in changes]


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


def test_the_cosmology_of_distances_is_that_of_the_configuration():
    # Version 8: the cosmology of the distances of the galaxies is that
    # of the configuration (Planck18 by default); direct is parameter,
    # redshift cosmological, and a redshift of its own a fixed parameter
    # of its angular diameter distance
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
