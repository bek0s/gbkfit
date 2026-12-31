"""
Tests for the migration of what was said of observations, their data,
their likelihoods and fits (see gbkfit.migration).
"""

import copy
import logging

import numpy as np
import pytest
import ruamel.yaml
from astropy.io import fits

from gbkfit import migration, project, setup
from gbkfit.config import FORMAT_VERSION
from gbkfit.model import galaxy_parser
from gbkfit.observation import (
    ObservationGroup, ObservationPixelBrightness, observation_parser)
from gbkfit.setup import _config
from support.migration import OBSERVATION, migrated, rewritten


yaml = ruamel.yaml.YAML(typ='safe')


# The current version of the format
VERSION = FORMAT_VERSION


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


def with_data(name=None, **options):
    """The configuration of an observation with data (of version 9)."""
    named = {} if name is None else dict(name=name)
    return named | dict(type='sky', data=dict(type='pixel_brightness',
                                             data='image.fits')) | options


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
    # Likelihoods by name need names: every observation is named, by its
    # label, the id of its outputs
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
