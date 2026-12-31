"""
Tests for the eval task (gbkfit.tasks.eval).
"""

import json
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest
from astropy.wcs import WCS
import ruamel.yaml
from astropy.io import fits

import gbkfit
from gbkfit import outputs, project


REFERENCE_DIR = pathlib.Path(__file__).parents[1] / 'data' / 'reference_models'

yaml = ruamel.yaml.YAML(typ='safe')


def run_task(workdir, task, options, *flags):
    """
    Run a task of gbkfit (python -m gbkfit.tasks, with the given flags)
    in a directory, and return the finished process.
    """
    return subprocess.run(
        [sys.executable, '-m', 'gbkfit.tasks', *flags, task,
         json.dumps(options)],
        cwd=workdir, capture_output=True, text=True)


def data_grid(observation):
    """
    Remove the grid of an observation (its configuration), and return it
    as the options of data without world coordinates, which then give it
    (with the type of the data, that of the observation).
    """
    observation.pop('size')
    spectral = observation.pop('spectral')
    spectral.pop('size')
    return dict(
        type=observation['type'], step=observation.pop('step'),
        spectral=spectral)


def pair(config, dataset):
    """
    Pair the observation of a configuration with data (its section
    datasets).
    """
    config['datasets'] = [dataset]


def run_eval(mode, config, workdir, profile_iters=0, extra_outputs=False):
    """
    Run the eval task on a configuration (or on a configuration file) in
    a new directory, and return its run (see gbkfit.outputs).
    """
    workdir.mkdir()
    if isinstance(config, dict):
        yaml.dump(config, workdir / 'config.yaml')
        config = 'config.yaml'
    result = run_task(workdir, 'eval', eval_options(
        mode, config, profile_iters) | dict(extra_outputs=extra_outputs))
    if result.returncode != 0:
        pytest.fail(f"eval failed:\n{result.stderr[-3000:]}")
    return outputs.open(workdir / 'output')


def eval_options(mode, config, profile_iters=0):
    """Return the options of the eval task, into output/."""
    return dict(
        mode=mode, config=str(config), profile_iters=profile_iters,
        output_dir='output', if_exists='unique')


def with_free_parameters(config):
    """Return a configuration with its posa and incl free."""
    properties = config['params']['properties']
    properties['posa'] = dict(value=properties['posa'], min=0, max=90)
    properties['incl'] = dict(value=properties['incl'], min=0, max=90)
    return config


def array(run, kind, **ids):
    """Return the data of the one FITS product of a kind and ids."""
    return np.array(run.read(run.product(kind, **ids)).data)


def mock_data(run, k):
    """
    Return the configuration file of mock k of a run, and the values and
    errors of the data of its observation, by the paths it has.
    """
    filename = pathlib.Path(run.filename(run.product('mock_config', mock=k)))
    config = yaml.load(filename)
    root = filename.parent / config['root']
    [data] = config['datasets']
    return filename, *(
        np.array(fits.getdata(root / data[part])) for part in ('data', 'error'))


def test_objective_residuals(tmp_path):
    # Evaluate a model, and use it plus 1 as the data, with errors of 2.
    # Then the residual data - model is 1 everywhere, and the residual
    # in errors 0.5, whatever the weight of the item (0.5); the
    # residuals of the fit are those in errors times it, and not written
    # apart (no correlated noise or pixel weights). The data file has no
    # WCS, so its reference pixel is its centre, as in the model.
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    model_run = run_eval('model', config, tmp_path / 'model')
    model = array(model_run, 'model')
    # Without extra outputs, unless asked for
    assert not model_run.products('extra')
    fits.writeto(tmp_path / 'data.fits', model + 1)
    observation = config['observations'][0]
    pair(config, dict(
        data=str(tmp_path / 'data.fits'), error=2.0)
        | data_grid(observation))
    config['likelihoods'] = dict(type='gauss', weights=0.5)
    # A configuration of a fit evaluates too: its fitter is left
    config['fitter'] = dict(type='scipy.least_squares')
    run = run_eval(
        'objective', config, tmp_path / 'objective', extra_outputs=True)
    np.testing.assert_allclose(array(run, 'residual'), 1, rtol=1e-5)
    np.testing.assert_allclose(array(run, 'wresidual'), 0.5, rtol=1e-5)
    assert not run.products('chi2_residual')
    np.testing.assert_allclose(
        array(run, 'data', observation='observation0', item='spectra'),
        model + 1)
    # The extra outputs of the model (e.g. the high-resolution cube)
    dcube_hi = run.product(
        'extra', observation='observation0', name='dcube_hi')
    assert dcube_hi.path == 'observations/observation0/extra/dcube_hi.fits'
    assert dcube_hi.title and dcube_hi.description
    bdata = run.product('extra', component='component0', name='bdata')
    assert bdata.path == (
        'observations/observation0/galaxies/galaxy0/components/component0/'
        'bdata.fits')


@pytest.mark.parametrize('mode', ['model', 'objective'])
def test_profiling_writes_the_timings(tmp_path, mode):
    # The timings of the profiled evaluations only: model_eval once for
    # each of the 3, in both modes (objective mode times the chi-square)
    config = with_free_parameters(
        yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml'))
    if mode == 'objective':
        model = array(run_eval('model', config, tmp_path / 'model'), 'model')
        fits.writeto(tmp_path / 'data.fits', model)
        observation = config['observations'][0]
        pair(config, dict(
            data=str(tmp_path / 'data.fits'), error=1.0)
            | data_grid(observation))
    run = run_eval(mode, config, tmp_path / mode, profile_iters=3)
    timings = run.read(run.product('timings'))
    assert timings['model_eval']['count'] == 3
    # And the log of the run has the messages of the task
    log = pathlib.Path(run.filename(run.product('log'))).read_text(
        encoding='utf-8')
    assert 'running performance test...' in log


def test_profiling_evaluates_at_new_values(tmp_path, monkeypatch):
    # Each profiled evaluation evaluates the model again, as one of a
    # fit at new values, rather than give the one the plan keeps of the
    # last evaluation (see GroupPlan.model_d): its cache keeps a new
    # model each time, after that of the outputs
    import contextlib
    import gbkfit.setup
    from gbkfit.tasks.eval import eval_
    config = with_free_parameters(
        yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml'))
    yaml.dump(config, tmp_path / 'config.yaml')
    loaded = []
    load = gbkfit.setup.load

    @contextlib.contextmanager
    def keep(file):
        with load(file) as setup_:
            loaded.append(setup_)
            yield setup_
    monkeypatch.setattr(gbkfit.setup, 'load', keep)
    eval_(
        'model', str(tmp_path / 'config.yaml'), 3,
        str(tmp_path / 'output'), 'unique')
    (setup_,) = loaded
    cache = setup_.group_plan().stage_caches()['observation.observation0']
    assert cache.version() == 1 + 3


def test_profiling_needs_free_parameters(tmp_path):
    # The evaluations at the values of the last would time its cache
    result = run_task(tmp_path, 'eval', eval_options(
        'model', REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml', 3))
    assert result.returncode == 1
    assert 'free parameters' in result.stderr


def test_mock_data_and_their_configuration(tmp_path):
    # Two mocks of noise of rms 0.01: the model plus the noise, with the
    # rms as their errors, and a configuration of each that fits it,
    # under the likelihoods of the setup of the mocks: at the parameters
    # of the model, its residuals are of one standard deviation
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    config['observations'][0]['noise'] = dict(type='gauss', rms=0.01)
    config['mock'] = dict(nmocks=2, seed=3)
    config['likelihoods'] = dict(type='gauss', white_floor=0.2)
    run = run_eval('mock', config, tmp_path / 'mock')
    (filename, data0, error0), (_, data1, _) = (
        mock_data(run, k) for k in ('0', '1'))
    noise = data0 - array(run, 'model')
    assert noise.std() == pytest.approx(0.01, rel=0.01)
    np.testing.assert_array_equal(error0, np.float32(0.01))
    assert not np.array_equal(data0, data1)
    assert len(run.products('mock_data', mock='0')) == 3
    mock_config = yaml.load(filename)
    assert mock_config['likelihoods'] == config['likelihoods']
    assert 'mock' not in mock_config
    fit = run_eval('objective', filename, tmp_path / 'fit')
    assert array(fit, 'wresidual').std() == pytest.approx(1, rel=0.01)


def test_rotation_curve_from_radial_nodes(tmp_path):
    # A rotation curve given by an expression of the radial nodes of the
    # disk and of user-defined parameters is the same as the one given
    # by its values
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    component = config['galaxies'][0]['components'][0]
    rnodes = list(range(0, 21, 2))
    component['rnodes'] = rnodes
    component['vptraits'] = dict(type='nw_uniform', direction='tan')
    properties = config['params']['properties']
    del properties['vpt_rt']
    config['pdescs'] = dict(vmax=dict(type='scalar'), rt=dict(type='scalar'))
    properties.update(vmax=180, rt=3, vpt_vt='vmax * np.arctan(rnodes / rt)')
    expression = array(
        run_eval('model', config, tmp_path / 'expression'), 'model')
    del config['pdescs'], properties['vmax'], properties['rt']
    properties['vpt_vt'] = (180 * np.arctan(np.array(rnodes) / 3)).tolist()
    values = array(run_eval('model', config, tmp_path / 'values'), 'model')
    np.testing.assert_array_equal(expression, values)


def test_a_configuration_loads_to_evaluate_it_in_python(tmp_path):
    # At the values of its parameters here, as the task does
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    setup = gbkfit.load(str(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml'))
    assert setup.objective() is None
    values = setup.params().evaluate()
    model = setup.group_plan().model_h(values)[0]['spectra'].data
    expected = array(run_eval('model', config, tmp_path / 'model'), 'model')
    np.testing.assert_array_equal(model, expected)
    # With data (the model plus 1, with errors of 2), its outputs have
    # the data and the residuals, 1, as those the task writes
    fits.writeto(tmp_path / 'data.fits', expected + 1)
    observation = config['observations'][0]
    pair(config, dict(
        data=str(tmp_path / 'data.fits'), error=2.0)
        | data_grid(observation))
    yaml.dump(config, tmp_path / 'data.yaml')
    setup = gbkfit.load(str(tmp_path / 'data.yaml'))
    outputs = setup.outputs(setup.evaluate(), data=True)
    kinds = {output.kind for output in outputs.values()}
    assert {'model', 'data', 'error', 'residual', 'wresidual'} <= kinds
    assert 'extra' not in kinds
    residual = outputs['observations/observation0/residual/spectra.fits']
    np.testing.assert_allclose(residual.value.data, 1, rtol=1e-5)


def test_a_setup_of_a_project_runs_in_its_runs(tmp_path):
    # A setup that names the pieces of the reference model, whose data
    # are its model plus 1 in the folder data of the project (relative
    # to it), and changes nothing of its parameters
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    model = array(run_eval('model', config, tmp_path / 'model'), 'model')
    study = tmp_path / 'study'
    project.create(str(study))
    fits.writeto(study / 'data/cube.fits', model + 1)
    observation = config['observations'][0]
    pair(config, dict(
        data='data/cube.fits', error=2.0)
        | data_grid(observation))
    for path, piece in (
            ('galaxies/disk.yaml', config['galaxies'][0]),
            ('observations/cube.yaml', observation),
            ('params/model.yaml', config['params']),
            ('setups/disk/cube.yaml', dict(
                driver=config['driver'], galaxies=['disk'],
                observations='cube', datasets=config['datasets'],
                params=['model', dict(properties=dict(incl=60))]))):
        (study / path).parent.mkdir(parents=True, exist_ok=True)
        yaml.dump(piece, study / path)
    options = eval_options('objective', 'study/setups/disk/cube.yaml')
    result = run_task(tmp_path, 'eval', options | dict(output_dir=None))
    assert result.returncode == 0, result.stderr
    # The first run of the setup, numbered
    run = outputs.open(study / 'runs/disk/cube/1')
    np.testing.assert_allclose(array(run, 'residual'), 1, rtol=1e-5)
    setup = run.read(run.product('setup'))
    assert setup['project'] == '../../../..'
    assert setup['file'] == 'setups/disk/cube.yaml'
    assert setup['parameters']['incl'] == 'setups/disk/cube.yaml'
    assert setup['parameters']['vsys'] == 'params/model.yaml'


def test_unknown_options(tmp_path):
    # A misspelt option is an error that suggests the right one, or a
    # warning with --lenient
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    component = config['galaxies'][0]['components'][0]
    component['rnode'] = component['rnodes']
    yaml.dump(config, tmp_path / 'config.yaml')

    options = eval_options('model', 'config.yaml')
    result = run_task(tmp_path, 'eval', options)
    assert result.returncode != 0
    assert "galaxies[0].components[0]" in result.stderr
    assert "'rnode' (did you mean 'rnodes'?)" in result.stderr
    result = run_task(tmp_path, 'eval', options, '--lenient')
    assert result.returncode == 0
    assert "'rnode' (did you mean 'rnodes'?); they are ignored" in \
        result.stderr


def test_outputs_have_the_world_coordinates_of_the_model(tmp_path):
    # The model is written with the coordinates of its observation, so
    # it can be read back with them
    from gbkfit.io import read_data
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    observation = config['observations'][0]
    observation.update(rval=[150, 2], rota=30)
    observation['spectral'].update(rval=1500)
    run = run_eval('model', config, tmp_path / 'model')
    _, coords = read_data(run.filename(run.product('model')))
    np.testing.assert_allclose(coords.step, [1, 1, 10], rtol=1e-12)
    np.testing.assert_allclose(coords.rpix, [23.5, 23.5, 24.5], rtol=1e-12)
    np.testing.assert_allclose(coords.rval, [150, 2, 1500], rtol=1e-12)
    np.testing.assert_allclose(coords.rota, 30, atol=1e-9)


def test_outputs_have_the_beam_of_the_data(tmp_path):
    # Of a unit per beam, which means nothing without it: the data, the
    # model and the residuals, but not what has no unit
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    [observation] = config['observations']
    spectral = observation['spectral']
    size = (spectral['size'], *observation['size'][::-1])
    grid = data_grid(observation)
    beam = dict(BMAJ=3 / 3600, BMIN=2 / 3600, BPA=30.0)
    fits.writeto(
        tmp_path / 'data.fits', np.ones(size, np.float32),
        fits.Header(dict(BUNIT='Jy/beam') | beam))
    pair(config, grid | dict(data=str(tmp_path / 'data.fits'), error=0.1))
    run = run_eval('objective', config, tmp_path / 'objective')
    for kind in ('data', 'error', 'model', 'residual'):
        header = run.read(run.product(kind)).header
        assert header['BUNIT'] == 'Jy beam-1'
        assert {key: header[key] for key in beam} == pytest.approx(beam)
    assert 'BMAJ' not in run.read(run.product('wresidual')).header


def test_outputs_are_projected_on_the_sky_as_the_data(tmp_path):
    # The products and the extra outputs, of data in a SIN projection
    # with a reference pixel degrees away, but not of a step given
    # instead of that of the data
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    [observation] = config['observations']
    spectral = observation['spectral']
    size = (spectral['size'], *observation['size'][::-1])
    grid = data_grid(observation)
    header = fits.Header(dict(
        CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CUNIT1='deg', CUNIT2='deg',
        CRVAL1=50.0, CRVAL2=-60.0, CRPIX1=4000.0, CRPIX2=-3000.0,
        CDELT1=-2 / 3600, CDELT2=2 / 3600, RADESYS='FK5', EQUINOX=2000.0,
        CTYPE3='VRAD', CUNIT3='km/s', CRVAL3=0.0, CRPIX3=size[0] / 2 + 0.5,
        CDELT3=10.0))
    fits.writeto(tmp_path / 'data.fits', np.ones(size, np.float32), header)
    del grid['step']
    pair(config, grid | dict(
        data=str(tmp_path / 'data.fits'), error=0.1, rpix=[23.5, 23.5],
        spectral=dict()))
    run = run_eval(
        'model', config, tmp_path / 'model', extra_outputs=True)
    expected = WCS(header).celestial.pixel_to_world([0, 47], [0, 47])
    model = WCS(run.read(run.product('model')).header).celestial
    assert model.pixel_to_world(
        [0, 47], [0, 47]).separation(expected).arcsec.max() < 1e-4
    # (an image of the PSF is not on the sky)
    extras = [
        run.read(product).header for product in run.products()
        if product.path.endswith('.fits') and product.kind != 'model']
    assert {header.get('CTYPE1') for header in extras} == {'RA---SIN', None}
    config['datasets'][0]['step'] = 3
    run = run_eval('model', config, tmp_path / 'other')
    assert run.read(run.product('model')).header['CTYPE1'] == 'RA---TAN'


def test_region_spectra_outputs_and_residuals(tmp_path):
    # Spectra in apertures are written with the regions along x and the
    # velocity along y. As data plus 1, with errors of 2, every residual
    # is 1 (0.5 in errors).
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    observation = config['observations'][0]
    regions = dict(type='apertures', apertures=[
        dict(type='field'), dict(type='circle', x=0, y=0, radius=3)])
    observation.update(type='region_spectra', regions=regions)
    run = run_eval('model', config, tmp_path / 'model')
    model = array(run, 'model')
    assert model.shape == (50, 2)
    header = run.read(run.product('model')).header
    # Of the relativistic velocities of the model
    assert header['CTYPE2'] == 'VELO'
    assert header['CDELT2'] == 10
    fits.writeto(tmp_path / 'data.fits', model + 1, header)
    for key in ('regions', 'spectral'):
        observation.pop(key)
    pair(config, dict(
        type='region_spectra', regions=regions,
        data=str(tmp_path / 'data.fits'), error=2.0))
    run = run_eval('objective', config, tmp_path / 'objective')
    np.testing.assert_allclose(array(run, 'residual'), 1, rtol=1e-5)
    np.testing.assert_allclose(array(run, 'wresidual'), 0.5, rtol=1e-5)


def test_one_galaxy_seen_by_two_observations(tmp_path):
    # The observations refer to their galaxy, so there can be more
    # observations than galaxies
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    scube = config['observations'][0]
    mmaps = dict(
        type='pixel_moments',
        name='maps',
        size=[48, 48],
        spectral=dict(convention='relativistic'))
    config['observations'] = [scube | dict(name='cube'), mmaps]
    run = run_eval('model', config, tmp_path / 'model')
    assert array(run, 'model', observation='cube').shape == (50, 48, 48)
    assert array(
        run, 'model', observation='maps', item='moment1').shape == (48, 48)


@pytest.mark.parametrize('incl, message', [
    ('nonsense +', "error: params"),
    # A configuration of a sampler: evaluations are at the values
    (dict(min=20, max=80), r"these have none: \['incl'\]")])
def test_configuration_errors_are_reported_without_a_traceback(
        tmp_path, incl, message):
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    config['params']['properties']['incl'] = incl
    yaml.dump(config, tmp_path / 'config.yaml')
    result = run_task(
        tmp_path, 'eval', eval_options('model', 'config.yaml'))
    assert result.returncode == 1
    assert re.search(message, result.stderr)
    assert 'Traceback' not in result.stderr


# Code review 2026-12 (tasks pass)

def test_mock_data_are_those_of_the_run_alone(tmp_path):
    # A file an earlier run left in the folder of an observation was
    # recorded as mock data of a run into the same directory
    from gbkfit.tasks.eval import eval_
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    config['observations'][0]['noise'] = dict(type='gauss', rms=0.01)
    config['mock'] = dict(nmocks=1, seed=3)
    yaml.dump(config, tmp_path / 'config.yaml')
    output = str(tmp_path / 'output')

    def mock_files():
        return sorted(
            p.path for p in outputs.open(output).products('mock_data'))

    eval_('mock', 'config.yaml', 0, output, 'overwrite')
    first = mock_files()
    folder = pathlib.Path(output, first[0]).parent
    (folder / 'stale.fits').write_bytes(b'stale')
    eval_('mock', 'config.yaml', 0, output, 'overwrite')
    assert mock_files() == first
    assert not (folder / 'stale.fits').exists()


@pytest.mark.parametrize('option, value', [
    ('mode', 'objectve'), ('if_exists', 'overwite')])
def test_options_of_choices_are_checked(tmp_path, option, value):
    # A mistyped mode evaluated the model; a mistyped if_exists made a
    # new directory
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    yaml.dump(config, tmp_path / 'config.yaml')
    options = eval_options('model', 'config.yaml') | {option: value}
    result = run_task(tmp_path, 'eval', options)
    assert result.returncode == 1
    assert f"error: {option}: must be one of" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / 'output').exists()
