"""
Tests for fits as they run: their progress and logs, and fits that are
stopped and resumed.
"""

import numpy as np
import pytest

from gbkfit.control import StopControl
from gbkfit.fitting import (
    EvaluationLog, fitter_parser, read_chain, read_evaluations)
from gbkfit.fitting.fitters.cmaes import FitterCMAES
from gbkfit.objective import Merits
from support.fits import StopAfter, bounded_properties, mock_fit


@pytest.mark.parametrize('fitter', [
    dict(type='lmfit.least_squares'), dict(type='cmaes')])
def test_a_stopped_fit_ends_with_its_best_point(fitter):
    # Evaluated once, without its covariance
    pytest.importorskip('cma')
    pytest.importorskip('lmfit')
    objective, params = mock_fit(bounded_properties())
    result = fitter_parser.load(fitter).fit(
        objective, params, control=StopAfter(30))
    assert not result.success and 'stopped' in result.message
    assert result.nevals == 30
    assert result.best().covariance is None
    assert result.diagnostics['uncertainty_nevals'] == 1


def test_a_fit_stopped_in_its_uncertainty_ends_without_it():
    pytest.importorskip('lmfit')
    objective, params = mock_fit(bounded_properties())
    control = StopControl()

    def observer(progress):
        if progress.stage == 'uncertainty':
            control.stop()
    result = fitter_parser.load(dict(type='lmfit.least_squares')).fit(
        objective, params, [observer], control=control)
    assert result.success
    assert result.best().covariance is None
    assert result.diagnostics['uncertainty_nevals'] == 1
    assert result.diagnostics['uncertainty_errors'] == [
        "no covariance: the fit was asked to stop"]


def test_a_fit_resumed_from_its_log_is_the_fit_that_did_not_stop(tmp_path):
    pytest.importorskip('cma')
    objective, params = mock_fit(bounded_properties())
    whole = FitterCMAES().fit(objective, params).best()
    filename = str(tmp_path / 'evaluations.bin')
    FitterCMAES().fit(
        objective, params, control=StopAfter(500),
        log=EvaluationLog(filename))
    log = EvaluationLog.resume(filename)
    resumed = FitterCMAES().fit(objective, params, log=log).best()
    assert log.nreplayed() == 500
    assert resumed.free == whole.free
    assert resumed.chi2 == pytest.approx(whole.chi2, rel=1e-12)
    # Not a fit of other data, whose merits it does not have
    other = [
        dataset.with_data({key: 2 * dataset[key].data() for key in dataset})
        for dataset in objective.datasets()]
    with objective.with_datasets(other) as changed:
        with pytest.raises(ValueError, match="other data"):
            FitterCMAES().fit(
                changed, params, log=EvaluationLog.resume(filename))


def test_logs_are_read_as_the_fit_writes_them(tmp_path):
    # The evaluations from a given one, and the steps of a chain of four
    # walkers; a record cut short (being written) is left out
    filename = str(tmp_path / 'evaluations.bin')
    chain_filename = str(tmp_path / 'evaluations-chain.bin')
    log = EvaluationLog(filename)
    log.begin(['a', 'b'])
    for i in range(3):
        log.append(np.array([i, -i]), Merits(10.0 * i, -5.0 * i, 20.0 * i))
    for i in range(2):
        log.record_chain(np.full((4, 2), float(i)), np.arange(4.0) - i)
    log.close()
    for name in (filename, chain_filename):
        with open(name, 'ab') as file:
            file.write(np.zeros(3).tobytes())
    evaluations = read_evaluations(filename, start=1)
    assert evaluations.names == ('a', 'b')
    np.testing.assert_array_equal(evaluations.values, [[1, -1], [2, -2]])
    np.testing.assert_array_equal(evaluations.chi2, [10, 20])
    np.testing.assert_array_equal(evaluations.log_likelihood, [-5, -10])
    np.testing.assert_array_equal(evaluations.aicp, [20, 40])
    assert len(read_evaluations(filename, start=5).chi2) == 0
    chain = read_chain(chain_filename)
    assert chain.positions.shape == (2, 4, 2)
    np.testing.assert_array_equal(chain.log_probs[1], [-1, 0, 1, 2])
    with pytest.raises(ValueError, match="not a log of a chain"):
        read_chain(filename)


def test_fits_report_their_progress():
    # Every stage (the fit, then the uncertainty), at the end a final
    # report; the evaluations grow, the best never worsens; how far the
    # fitter is (the starts of multistart) grows to its end, and is not
    # of the uncertainty
    pytest.importorskip('lmfit')
    objective, params = mock_fit(bounded_properties())
    reports = []
    result = fitter_parser.load(dict(
        type='multistart', local=dict(type='scipy.least_squares'),
        nstarts=2)).fit(objective, params, [reports.append])
    stages = list(dict.fromkeys(report.stage for report in reports))
    assert stages == ['fit', 'uncertainty']
    done = [r.done for r in reports if r.stage == 'fit' and r.done is not None]
    assert done == sorted(done) and done[-1] == 2
    assert {(r.total, r.unit) for r in reports if r.done is not None} == {
        (2, 'starts')}
    assert all(r.done is None for r in reports if r.stage == 'uncertainty')
    assert reports[-1].final and not any(r.final for r in reports[:-1])
    assert reports[-1].nevals == result.nevals
    nevals = [report.nevals for report in reports]
    best = [report.best_chi2 for report in reports]
    assert nevals == sorted(nevals) and best == sorted(best, reverse=True)
    assert set(reports[-1].best) == set(result.best().free)
    # Of least squares without priors: the chi-square
    assert {report.merit for report in reports} == {'chi2'}


def test_observers_that_fail_are_dropped(caplog):
    # The fit goes on, and the other observers receive every report
    pytest.importorskip('lmfit')
    objective, params = mock_fit(bounded_properties())
    reports = []

    def failing(progress):
        raise OSError("no space left on device")
    result = fitter_parser.load(dict(type='scipy.least_squares')).fit(
        objective, params, [failing, reports.append])
    assert result.best().chi2 < np.inf
    assert reports[-1].final
    failures = [record for record in caplog.records
                if 'progress observer failed' in record.message]
    assert len(failures) == 1
