"""
Tests of the DNest4 fitter: which rows of a table of blobs it varies,
how its coordinates make the free values, and its posterior and evidence
on likelihoods of known integrals.
"""

import math
import threading

import numpy as np
import pytest

from gbkfit.control import StopControl
from gbkfit.fitting.fitters._tables import table_layout
from gbkfit.fitting.fitters.dnest4 import FitterDNest4, _dnest4
from gbkfit.fitting.fitters.dnest4._output import DNest4Files, posterior
from gbkfit.model import galaxy_parser
from gbkfit.params import ParamSpace


GALAXY = dict(components=[dict(
    type='continuum_thin_disk', loose=False, tilted=False, rnodes=[0, 5, 10],
    rptraits=[
        dict(type='exponential'), dict(type='mixture_gauss', nblobs=3)])])

PROPERTIES = dict(
    xpos=0, ypos=0, posa=30, incl=60, rpt_a=dict(min=0, max=2), rpt_s=2,
    rpt2_r=dict(min=0, max=10), rpt2_t=dict(min=0, max=360),
    rpt2_a=dict(min=0, max=2), rpt2_s=1, rpt2_q=1, rpt2_p=0)


def layout(properties, min_rows=None):
    """The layout of the galaxy with the given properties."""
    params = ParamSpace.from_properties(
        galaxy_parser.load(GALAXY).pdescs(), properties)
    names = tuple(params.free_properties())
    medians = [1.0] * len(names)
    return table_layout(params, names, medians, min_rows or {}), names


def test_rows_that_share_their_settings_are_varied():
    lay, names = layout(PROPERTIES)
    (table,) = lay.tables
    assert table.name == 'rpt2' and table.columns == ('r', 't', 'a')
    assert [[names[i] for i in row] for row in table.elements] == [
        [f'rpt2_{c}[{i}]' for c in 'rta'] for i in range(3)]
    assert [names[i] for i in lay.fixed] == ['rpt_a']
    # Rows with settings of their own are always used
    own = {k: v for k, v in PROPERTIES.items() if k != 'rpt2_r'} | {
        'rpt2_r[0]': dict(min=2, max=3), 'rpt2_r[1:]': dict(min=0, max=10)}
    lay, names = layout(own)
    assert not lay.tables
    assert 'rpt2_r[0]' in [names[i] for i in lay.fixed]
    # Blobs of a fixed amplitude cannot be dropped
    assert not layout(PROPERTIES | dict(rpt2_a=1))[0].tables


def test_min_rows_keeps_the_first_rows_always_used():
    lay, names = layout(PROPERTIES, dict(rpt2=1))
    (table,) = lay.tables
    assert table.always == 1 and table.rows() == 2
    assert [names[i] for i in lay.fixed] == [
        'rpt_a', 'rpt2_r[0]', 'rpt2_t[0]', 'rpt2_a[0]']
    assert not layout(PROPERTIES, dict(rpt2=3))[0].tables
    with pytest.raises(ValueError, match='which has 3'):
        layout(PROPERTIES, dict(rpt2=4))
    with pytest.raises(ValueError, match='cannot vary'):
        layout(PROPERTIES, dict(pt2=1))


def test_rows_used_go_first_and_the_others_get_the_empty_row():
    lay, names = layout(PROPERTIES)
    values = lay.place(np.array([1.5]), [np.array([[1.0, 10.0, 0.5]])], 0.5)
    unused = lay.unused([1])
    values[unused] = lay.unused_values()[unused]
    values = dict(zip(names, values))
    assert values['rpt_a'] == 1.5
    assert [values[f'rpt2_a[{i}]'] for i in range(3)] == [0.5, 0.0, 0.0]
    assert [values[f'rpt2_r[{i}]'] for i in range(3)] == [1.0, 1.0, 1.0]


def test_posterior_of_the_number_of_rows_and_the_evidence(tmp_path):
    # Two coordinates of a normalised Gaussian likelihood (integral 1 in
    # the unit cube) and a table of up to 3 rows whose likelihood is
    # 2^rows: P(rows) is 2^rows / 15, and log Z log(15 / 4)
    sigma = 0.1

    def log_likelihood(fixed, rows):
        (table,) = rows
        gauss = -0.5 * ((fixed - 0.5) / sigma) ** 2 \
            - math.log(math.sqrt(2 * math.pi) * sigma)
        return float(gauss.sum() + len(table) * math.log(2))

    files = DNest4Files(str(tmp_path))
    _dnest4.run(
        2, [1], [3], log_likelihood, particles=5, new_level_interval=2000,
        save_interval=200, thread_steps=100, max_levels=0, lambda_=10,
        beta=100, max_saves=3000, seed=1, sample_file=files.sample(),
        sample_info_file=files.sample_info(), levels_file=files.levels())
    output = files.read()
    post = posterior(output, np.random.default_rng(0))
    assert post.log_z == pytest.approx(math.log(15 / 4), abs=0.15)
    counts = output.samples[:, 2].astype(int)
    p = np.bincount(counts, weights=post.weights, minlength=4)
    assert p == pytest.approx(np.array([1, 2, 4, 8]) / 15, abs=0.04)


def test_samplers_run_in_several_threads_at_once(tmp_path):
    # (each waits for the other at its first evaluation: both run at
    # once)
    started = set()
    both_started = threading.Event()

    def log_likelihood(fixed, rows):
        if threading.get_ident() not in started:
            started.add(threading.get_ident())
            if len(started) == 2:
                both_started.set()
            both_started.wait(timeout=10)
        return -float(fixed[0])

    def run(name, saves):
        files = DNest4Files(str(tmp_path / name))
        (tmp_path / name).mkdir()
        _dnest4.run(
            1, [], [], log_likelihood, particles=2,
            new_level_interval=100, save_interval=10, thread_steps=10,
            max_levels=5, lambda_=10, beta=100, max_saves=saves, seed=1,
            sample_file=files.sample(), sample_info_file=files.sample_info(),
            levels_file=files.levels())
        results[name] = len(files.read().info)

    results = {}
    threads = [threading.Thread(target=run, args=(f'run{i}', 50 * (i + 1)))
               for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == dict(run0=50, run1=100)


class StopAfter(StopControl):
    """A control that stops a fit after n evaluations."""

    def __init__(self, n):
        super().__init__()
        self._n = n

    def stopped(self):
        self._n -= 1
        return self._n < 0


def blob_objective():
    """An objective of a mock image of the galaxy, with one blob."""
    from gbkfit.dataset import Data, DatasetPixelBrightness
    from gbkfit.driver.drivers.host import DriverHost
    from gbkfit.instrument import ImageInstrument, PSFGauss
    from gbkfit.objective import Likelihoods, Objective
    from gbkfit.observation import (
        ObservationGroup, ObservationPixelBrightness)

    def group(dataset):
        return ObservationGroup(
            galaxy_parser.load(GALAXY), ObservationPixelBrightness.from_data(
                dataset, instrument=ImageInstrument(psf=PSFGauss(1.5)))
        ).plan(DriverHost())
    shape = (16, 16)
    image = group(DatasetPixelBrightness(Data(np.zeros(shape))))
    truth = {k: v for k, v in PROPERTIES.items() if not isinstance(v, dict)}
    truth |= dict(rpt_a=1.0, rpt2_r=[3, 5, 5], rpt2_t=[30, 0, 0],
                  rpt2_a=[1, 0, 0])
    model = image.model_h(
        ParamSpace.from_properties(
            image.group().pdescs(), truth).evaluate())[0]
    model = model['brightness'].data
    sigma = 0.02 * model.max()
    noise = np.random.default_rng(1).normal(0, sigma, shape)
    dataset = DatasetPixelBrightness(
        Data(model + noise, error=np.full(shape, sigma)))
    plan = group(dataset)
    return Objective(plan, Likelihoods(plan.group(), [dataset]))


def test_a_stopped_fit_keeps_its_saves():
    objective = blob_objective()
    params = ParamSpace.from_properties(objective.pdescs(), PROPERTIES)
    fitter = FitterDNest4(
        new_level_interval=200, save_interval=50, max_saves=1000)
    result = fitter.fit(objective, params, control=StopAfter(2000))
    assert not result.success and 'stopped after' in result.message
    rows = result.diagnostics['rows']['rpt2']
    assert len(rows) == 4 and sum(rows) == pytest.approx(1)
    # The rows a sample does not use are NaN
    samples = result.posterior.samples
    a = samples[:, [result.posterior.names.index(f'rpt2_a[{i}]')
                    for i in range(3)]]
    used = ~np.isnan(a)
    assert np.all(used[:, :-1] >= used[:, 1:])
    # It has every particle, whatever the number of rows it uses: the
    # weights of those of k rows are the probability of k rows
    weights = result.posterior.weights
    nrows = np.sum(used, axis=1)
    assert [np.sum(weights[nrows == k]) / np.sum(weights)
            for k in range(4)] == pytest.approx(rows)
    assert math.isfinite(result.evidence.log_z)
