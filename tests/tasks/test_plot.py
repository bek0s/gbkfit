"""
Tests for the plot task (gbkfit-cli plot), on a run made here: the
figures of each data item, and the corner plots.
"""

import numpy as np
import pytest
from astropy.table import Table

from gbkfit import outputs
from gbkfit.config import ConfigError
from gbkfit.fitting import FitResult, FitSolution, Posterior
from gbkfit.tasks.plot import plot


def write_run(directory, task, with_posterior=False):
    """
    Write a run with the outputs of a fit of a map, a cube, region
    values and a profile (without its result and samples, if the task is
    eval).
    """
    rng = np.random.default_rng(1)
    y, x = np.indices((16, 20))
    disk = np.exp(-((x - 10) ** 2 + (y - 8) ** 2) / 20)
    items = dict(
        moment1=disk * 100,
        spectra=np.stack([disk * (z + 1) for z in range(6)]),
        values=np.linspace(1, 2, 7))
    run = outputs.create(str(directory), task, 'overwrite')
    for key, model in items.items():
        data = model + rng.normal(0, 0.1, model.shape)
        for kind, value in (
                ('data', data), ('error', np.full_like(data, 0.1)),
                ('model', model), ('wresidual', (data - model) / 0.1)):
            run.write(
                f'observations/observation0/{kind}/{key}.fits', kind, value,
                observation='observation0', item=key)
    # And a profile, as a table of the values at radii
    radii = np.linspace(1, 10, 8)
    for kind, value in (
            ('data', 150 * radii / (radii + 2)), ('error', np.full(8, 5.0)),
            ('model', 148 * radii / (radii + 2)),
            ('wresidual', np.zeros(8))):
        run.write(
            f'observations/rc/{kind}/vcirc.ecsv', kind,
            Table(dict(radius=radii, value=value)), observation='rc',
            item='vcirc')
    psf = np.exp(-((x - 10) ** 2 / 2 + (y - 8) ** 2 / 8))
    run.write(
        'observations/observation0/extra/psf_lo.fits', 'extra', psf,
        observation='observation0', name='psf_lo')
    if task == 'fit':
        samples = rng.normal([1, 2, 3], 0.1, (500, 3))
        names = ('a', 'b', 'c')
        elements = dict(a=1.0, b=2.0, c=3.0)
        solution = FitSolution(
            free=dict(a=1.0, b=2.0), values=elements, elements=elements,
            derived={}, chi2=1.0, nresiduals=10, nfitted=2, dof=8,
            reduced_chi2=0.125, log_likelihood=-0.5, log_prior=None,
            aic=5.0, bic=6.0, aicp=5.0, covariance=None,
            laplace=Posterior(names, samples, None, True))
        posterior = Posterior(names, samples, np.full(500, 1 / 500), False) \
            if with_posterior else None
        FitResult(
            fitter=dict(type='emcee'), params=None, versions={},
            solutions=(solution, solution), posterior=posterior,
            evidence=None, nevals=1, time=1.0, success=True, message='',
            diagnostics={}).write(run)
    run.close()


def figures(directory):
    """Return the paths of the figures of the run of the plot task."""
    return sorted(p.path for p in outputs.open(directory).products('figure'))


ITEM_FIGURES = [
    f'observations/observation0/fit/{key}.png'
    for key in ('moment1', 'spectra', 'values')] + [
    'observations/rc/fit/vcirc.png']


@pytest.mark.parametrize('with_posterior', [True, False])
def test_figures_of_each_item_and_of_the_posterior(tmp_path, with_posterior):
    write_run(tmp_path, 'fit', with_posterior)
    plot(str(tmp_path), None, 'overwrite', 'png', 50, False, 'corner', None)
    posterior = ['fit/posterior.png'] if with_posterior \
        else ['fit/solutions/0/laplace.png', 'fit/solutions/1/laplace.png']
    assert figures(tmp_path / 'plots') == sorted(ITEM_FIGURES + posterior)
    run = outputs.open(tmp_path / 'plots')
    assert run.options['source'] == '..'
    figure = run.product('figure', plot='fit', item='spectra')
    assert 'observations/observation0/model/spectra.fits' in figure.sources


def test_separate_corner_plots_of_chosen_elements(tmp_path):
    write_run(tmp_path, 'fit', True)
    plot(str(tmp_path), str(tmp_path / 'figures'), 'overwrite', 'png', 50,
         True, 'separate', ['a', 'c', 'b'])
    run = outputs.open(tmp_path / 'figures')
    corners = sorted(p.path for p in run.products('figure', plot='posterior'))
    assert corners == [
        'fit/posterior/a_b.png', 'fit/posterior/a_c.png',
        'fit/posterior/c_b.png']
    with pytest.raises(ConfigError, match="not in the samples"):
        plot(str(tmp_path), str(tmp_path / 'figures'), 'overwrite', 'png',
             50, True, 'corner', ['d'])


def test_an_evaluation_of_the_objective_has_no_posterior(tmp_path):
    write_run(tmp_path, 'eval')
    plot(str(tmp_path), None, 'overwrite', 'png', 50, False, 'corner', None)
    assert figures(tmp_path / 'plots') == ITEM_FIGURES


# Code review 2026-12 (tasks pass)

def test_derived_values_of_the_samples_are_marked(tmp_path):
    # The truth of a derived value was looked up in the elements:
    # KeyError
    import dataclasses
    write_run(tmp_path, 'fit')
    run = outputs.open(tmp_path)
    fit = FitResult.read(run)
    solutions = tuple(
        dataclasses.replace(
            s, elements=dict(a=1.0, b=2.0), derived=dict(c=3.0))
        for s in fit.solutions)
    writer = outputs.reopen(str(tmp_path))
    dataclasses.replace(fit, solutions=solutions).write(writer)
    writer.close()
    plot(str(tmp_path), None, 'overwrite', 'png', 50, True, 'corner',
         ['a', 'c'])
    assert 'fit/solutions/0/laplace.png' in figures(tmp_path / 'plots')


def test_the_moment_0_of_a_masked_cube_is_of_its_data():
    # Columns without data summed to 0 (the residual was -model), and
    # the model was summed over the channels the data do not have
    from gbkfit.tasks.plot import _moment0
    model = np.ones((4, 3, 3))
    data = model.copy()
    data[:, :, 2] = np.nan
    data[:2, 0, :] = np.nan
    data_sum, model_sum = _moment0(data, model)
    residual = data_sum - model_sum
    assert np.all(np.isnan(residual[:, 2]))
    np.testing.assert_array_equal(residual[:, :2], 0)
    assert data_sum[0, 0] == 2 and data_sum[1, 0] == 4


def test_posterior_plots_asked_for_without_samples_warn(tmp_path, caplog):
    # A run without samples plotted no posterior, silently
    write_run(tmp_path, 'eval')
    plot(str(tmp_path), None, 'overwrite', 'png', 50, True, 'corner', ['a'])
    assert "has no samples of a posterior" in caplog.text
