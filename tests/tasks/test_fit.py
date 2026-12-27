"""
Tests for the fit task (gbkfit.tasks.fit).
"""

import json
import pathlib
import subprocess
import sys

import pytest
import ruamel.yaml
from astropy.io import fits

from gbkfit import outputs
from gbkfit.config import FORMAT_VERSION
from gbkfit.control import StopControl
from test_eval import data_grid, pair


REFERENCE_DIR = pathlib.Path(__file__).parents[1] / 'data' / 'reference_models'

yaml = ruamel.yaml.YAML(typ='safe')


def run_task(workdir, task, **options):
    """
    Run a task of gbkfit (python -m gbkfit.tasks) in a directory; fail
    the test if it fails.
    """
    result = subprocess.run(
        [sys.executable, '-m', 'gbkfit.tasks', task, json.dumps(options)],
        cwd=workdir, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.fail(f"task {task} failed:\n{result.stderr[-3000:]}")


def evaluate_model(workdir):
    """Evaluate the model of model.yaml in a directory, into model/."""
    run_task(
        workdir, 'eval', mode='model', config='model.yaml', profile_iters=0,
        output_dir='model', if_exists='unique')


def read(directory, kind, **ids):
    """
    Return the one product of a kind and ids of the run in a directory.
    """
    run = outputs.open(directory)
    return run.read(run.product(kind, **ids))


@pytest.mark.slow
def test_fit_recovers_the_parameters_of_noiseless_data(tmp_path):
    pytest.importorskip('lmfit')
    # The data are the model of the reference config
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    yaml.dump(config, tmp_path / 'model.yaml')
    evaluate_model(tmp_path)
    model = read(tmp_path / 'model', 'model').data
    fits.writeto(tmp_path / 'data.fits', model)
    # Fit three of its parameters, from elsewhere
    observation = config['observations'][0]
    pair(config, dict(
        data='data.fits', error=0.01 * float(model.max()))
        | data_grid(observation))
    truth = dict(config['params']['properties'])
    config['params']['properties'] |= dict(
        xpos=dict(value=0, min=-3, max=3),
        posa=dict(value=40, min=0, max=90),
        vpt_vt=dict(value=150, min=50, max=300))
    config['fitter'] = dict(type='lmfit.least_squares')
    yaml.dump(config, tmp_path / 'fit.yaml')
    # From another directory: the paths of a configuration are relative
    # to its own directory
    (tmp_path / 'run').mkdir()
    run_task(
        tmp_path / 'run', 'fit', config='../fit.yaml', output_dir='../fit',
        if_exists='unique')
    run = outputs.open(tmp_path / 'fit')
    result = run.read(run.product('fit_result'))
    best = result['solutions'][0]['free']
    for name in ('xpos', 'posa', 'vpt_vt'):
        assert best[name] == pytest.approx(truth[name], abs=1e-3)
    # Its progress, every report a line of JSON, the last final; and the
    # configuration at the best fit so far
    progress = pathlib.Path(run.filename(run.product('progress')))
    lines = progress.read_text(encoding='utf-8').splitlines()
    assert json.loads(lines[-1])['final']
    best_config = run.read(run.product('best_config'))
    for name in ('xpos', 'posa', 'vpt_vt'):
        assert best_config['params']['properties'][name]['value'] \
            == pytest.approx(truth[name], abs=1e-3)
    # The arrays of the result, and the model and residuals at the best
    # fit
    for kind in ('covariance', 'laplace'):
        assert run.product(kind, solution='0')
    for kind in ('data', 'model', 'residual', 'wresidual'):
        assert run.product(kind, observation='observation0', item='spectra')
    # Without the extra outputs of the model, unless asked for
    assert not run.products('extra')
    # A configuration that starts another fit at the best fit
    restart_file = pathlib.Path(run.filename(run.product('restart_config')))
    restart = yaml.load(restart_file)
    for name in ('xpos', 'posa', 'vpt_vt'):
        assert restart['params']['properties'][name]['value'] == \
            pytest.approx(best[name])
    assert restart['fitter'] == config['fitter']
    # which runs from its directory (its root is that of fit.yaml), with
    # another fitter
    restart['fitter'] = dict(type='scipy.least_squares')
    yaml.dump(restart, restart_file)
    run_task(
        restart_file.parent, 'fit', config=restart_file.name,
        output_dir=str(tmp_path / 'refit'), if_exists='unique')
    refit = read(tmp_path / 'refit', 'fit_result')
    for name in ('xpos', 'posa', 'vpt_vt'):
        assert refit['solutions'][0]['free'][name] == pytest.approx(
            best[name], abs=1e-3)


def test_the_best_fit_so_far_starts_at_it(tmp_path):
    # fit/best.yaml starts the free elements at the best fit so far,
    # those of a parameter given as offsets (a mode) too: the elements
    # it starts at are those of the best point of the progress (a few
    # evaluations of the golden case of the features of the parameters)
    import gbkfit
    golden = pathlib.Path(__file__).parents[1] / 'data' / 'golden'
    config = yaml.load(golden / 'params_features' / 'config.yaml')
    config |= dict(
        root=str(golden / 'params_features'),
        fitter=dict(type='scipy.least_squares', max_nfev=3))
    yaml.dump(config, tmp_path / 'fit.yaml')
    run_task(
        tmp_path, 'fit', config='fit.yaml', output_dir='fit',
        if_exists='unique')
    run = outputs.open(tmp_path / 'fit')
    progress = pathlib.Path(run.filename(run.product('progress')))
    lines = progress.read_text(encoding='utf-8').splitlines()
    best = json.loads(lines[-1])['best']
    params = gbkfit.load(run.filename(run.product('best_config'))).params()
    assert params.element_values(params.evaluate()) == pytest.approx(
        params.element_values(params.evaluate(best)))


@pytest.mark.slow
def test_a_fit_resumes_from_its_output_directory(tmp_path):
    # Its configuration and the log of its evaluations are there:
    # resumed, it replays them all, and ends where it ended
    pytest.importorskip('cma')
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    yaml.dump(config, tmp_path / 'model.yaml')
    evaluate_model(tmp_path)
    model = read(tmp_path / 'model', 'model').data
    fits.writeto(tmp_path / 'data.fits', model)
    observation = config['observations'][0]
    pair(config, dict(
        data='data.fits', error=0.01 * float(model.max()))
        | data_grid(observation))
    config['params']['properties'] |= dict(
        xpos=dict(value=0, min=-3, max=3),
        posa=dict(value=40, min=0, max=90))
    config['fitter'] = dict(type='cmaes', maxfevals=300)
    yaml.dump(config, tmp_path / 'fit.yaml')
    run_task(
        tmp_path, 'fit', config='fit.yaml', output_dir='fit',
        if_exists='unique')
    first = read(tmp_path / 'fit', 'fit_result')
    assert not outputs.open(tmp_path / 'fit').products('extra')
    run_task(tmp_path, 'resume', output_dir='fit', extra_outputs=True)
    resumed = read(tmp_path / 'fit', 'fit_result')
    assert resumed['solutions'][0]['free'] == first['solutions'][0]['free']
    # With the extra outputs of the model at the best fit, asked for
    assert outputs.open(tmp_path / 'fit').products(
        'extra', component='component0', name='bdata')


@pytest.mark.slow
def test_a_fit_is_bootstrapped_as_it_ends_or_later(tmp_path):
    # With a section 'bootstrap', the fit refits its residuals redrawn
    # as it ends; later, the fit is bootstrapped again from its output
    # directory, by another configuration, with another fitter
    config = yaml.load(REFERENCE_DIR / 'thin_disk_pixel_spectra.yaml')
    yaml.dump(config, tmp_path / 'model.yaml')
    evaluate_model(tmp_path)
    model = read(tmp_path / 'model', 'model').data
    fits.writeto(tmp_path / 'data.fits', model)
    observation = config['observations'][0]
    pair(config, dict(
        data='data.fits', error=0.01 * float(model.max()))
        | data_grid(observation))
    config['params']['properties'] |= dict(
        xpos=dict(value=0, min=-3, max=3),
        posa=dict(value=40, min=0, max=90))
    config['fitter'] = dict(type='scipy.least_squares')
    scheme = dict(type='blocks', size=[3, 3, 2])
    config['bootstrap'] = dict(nsamples=3, scheme=scheme)
    yaml.dump(config, tmp_path / 'fit.yaml')
    run_task(
        tmp_path, 'fit', config='fit.yaml', output_dir='fit',
        if_exists='unique')
    result = read(tmp_path / 'fit', 'fit_result')
    assert (result['bootstrap']['nsamples'],
            result['bootstrap']['nfailed']) == (3, 0)
    assert len(read(tmp_path / 'fit', 'bootstrap')) == 3
    later = dict(version=FORMAT_VERSION, bootstrap=dict(
        nsamples=4, scheme=scheme,
        fitter=dict(type='scipy.least_squares', method='lm')))
    yaml.dump(later, tmp_path / 'later.yaml')
    run_task(tmp_path, 'bootstrap', output_dir='fit', config='later.yaml')
    result = read(tmp_path / 'fit', 'fit_result')
    assert result['bootstrap']['nsamples'] == 4
    assert result['bootstrap']['options']['fitter']['method'] == 'lm'
    assert len(read(tmp_path / 'fit', 'bootstrap')) == 4
    assert read(tmp_path / 'fit', 'bootstrap_config') == later


# Code review 2026-12 (tasks pass)

GOLDEN = pathlib.Path(__file__).parents[1] / 'data' / 'golden'


class StopAfter(StopControl):
    """A control that stops a fit after n questions (Ctrl-C then)."""

    def __init__(self, n):
        super().__init__()
        self._n = n

    def stopped(self):
        self._n -= 1
        return self._n < 0


def golden_fit(tmp_path, **sections):
    """Write a quick fit of a golden case, and return its file."""
    config = yaml.load(GOLDEN / 'params_features' / 'config.yaml')
    config |= dict(
        root=str(GOLDEN / 'params_features'),
        fitter=dict(type='scipy.least_squares', max_nfev=3)) | sections
    yaml.dump(config, tmp_path / 'fit.yaml')
    return str(tmp_path / 'fit.yaml')


def test_a_stopped_fit_is_not_bootstrapped(tmp_path, monkeypatch, caplog):
    # The bootstrap (maybe hours) ran after the Ctrl-C that stopped the
    # fit, which was logged as completed
    from gbkfit.tasks import fit as fit_task
    caplog.set_level('INFO', logger='gbkfit')
    controls = iter([StopAfter(10), StopControl()])
    monkeypatch.setattr(fit_task, 'StopControl', lambda: next(controls))
    config = golden_fit(
        tmp_path, fitter=dict(type='scipy.least_squares', max_nfev=50),
        bootstrap=dict(
            nsamples=2, scheme=dict(type='blocks', size=[3, 3, 2])))
    fit_task.fit(config, str(tmp_path / 'fit'), 'fail')
    run = outputs.open(tmp_path / 'fit')
    assert run.state == 'interrupted'
    assert read(tmp_path / 'fit', 'fit_result').get('bootstrap') is None
    assert not run.products('bootstrap_log')
    assert "model-fitting stopped" in caplog.text
    assert "not bootstrapped" in caplog.text


def test_a_fit_whose_bootstrap_stopped_is_resumed(tmp_path, monkeypatch):
    # Interrupted, with its result without a bootstrap; complete, with
    # it, once resumed
    from gbkfit.tasks import fit as fit_task
    controls = iter([
        StopControl(), StopAfter(0), StopControl(), StopControl()])
    monkeypatch.setattr(fit_task, 'StopControl', lambda: next(controls))
    config = golden_fit(tmp_path, bootstrap=dict(
        nsamples=2, scheme=dict(type='blocks', size=[3, 3, 2])))
    fit_task.fit(config, str(tmp_path / 'fit'), 'fail')
    assert outputs.open(tmp_path / 'fit').state == 'interrupted'
    assert read(tmp_path / 'fit', 'fit_result')['bootstrap'] is None
    fit_task.resume(str(tmp_path / 'fit'))
    assert outputs.open(tmp_path / 'fit').state == 'complete'
    result = read(tmp_path / 'fit', 'fit_result')
    assert result['bootstrap']['nsamples'] == 2


def test_a_fit_stopped_before_any_point_is_interrupted(tmp_path, monkeypatch):
    # It raised a RuntimeError: a traceback and a failed run
    from gbkfit.tasks import fit as fit_task
    monkeypatch.setattr(fit_task, 'StopControl', lambda: StopAfter(0))
    with pytest.raises(KeyboardInterrupt):
        fit_task.fit(golden_fit(tmp_path), str(tmp_path / 'fit'), 'fail')
    assert outputs.open(tmp_path / 'fit').state == 'interrupted'


def test_the_log_of_a_failed_run_has_its_error(tmp_path):
    # The log ended before the error, and the run listed the log of the
    # evaluations, which was never written
    from gbkfit.config import ConfigError
    from gbkfit.tasks import fit as fit_task
    config = golden_fit(
        tmp_path, fitter=dict(type='scipy.least_squares', max_nfev='x'))
    with pytest.raises(ConfigError):
        fit_task.fit(config, str(tmp_path / 'fit'), 'fail')
    run = outputs.open(tmp_path / 'fit')
    assert run.state == 'failed'
    log = pathlib.Path(run.filename(run.product('log'))).read_text('utf-8')
    assert "the run failed" in log and "max_nfev" in log
    assert not run.products('evaluations')


def test_a_resume_that_cannot_load_leaves_the_run(tmp_path):
    # A setup that no longer loads marked a complete fit 'failed'
    from gbkfit.config import ConfigError
    from gbkfit.tasks import fit as fit_task
    fit_task.fit(golden_fit(tmp_path), str(tmp_path / 'fit'), 'fail')
    run = outputs.open(tmp_path / 'fit')
    config_file = pathlib.Path(run.filename(run.product('config')))
    config = yaml.load(config_file)
    config['fitter']['max_nfev'] = 'x'
    yaml.dump(config, config_file)
    with pytest.raises(ConfigError):
        fit_task.resume(str(tmp_path / 'fit'))
    assert outputs.open(tmp_path / 'fit').state == 'complete'


def test_a_running_fit_is_not_resumed(tmp_path):
    # Two processes would write one run
    from gbkfit.config import ConfigError
    from gbkfit.tasks import fit as fit_task
    fit_task.fit(golden_fit(tmp_path), str(tmp_path / 'fit'), 'fail')
    manifest = tmp_path / 'fit' / outputs.MANIFEST
    info = json.loads(manifest.read_text())
    info['status'] = 'running'
    manifest.write_text(json.dumps(info))
    with pytest.raises(ConfigError, match="still running") as error:
        fit_task.resume(str(tmp_path / 'fit'))
    assert error.value.config_path == ['output_dir']


def test_the_progress_line_shows_slow_rates_and_hours():
    from gbkfit.fitting import FitProgress
    from gbkfit.tasks._progress import _summary
    progress = FitProgress(
        stage='fit', nevals=45, elapsed=3725.0, chi2=1.0, best_chi2=1.0,
        best=None)
    assert "1:02:05 (0.012/s)" in _summary(progress)
