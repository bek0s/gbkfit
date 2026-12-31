"""
Tests for fits whose models several workers evaluate, threads or
processes.
"""

import os
import signal
import threading
import time

import numpy as np
import pytest

from gbkfit.control import StopControl, Stopped
from gbkfit.driver import DriverHost
from gbkfit.fitting import EvaluationLog, FitProblem, fitter_parser
from gbkfit.fitting.fitters.cmaes import FitterCMAES
from gbkfit.parallel import WorkersThreads, processes
from gbkfit.parallel._workers import CopyParts
from support.fits import (
    bounded_properties, mock_fit, mock_objective, run_until_stopped,
    two_workers)


@pytest.mark.parametrize('kind', ['threads', 'processes'])
def test_workers_evaluate_batches_as_the_objective_does(driver, kind):
    # Copies on one device: the chi-squares differ at rounding, their
    # sums being in the order of the threads of each copy
    objective, params = mock_fit(bounded_properties(), driver)
    xs = np.random.default_rng(2).uniform(
        [-1, -1, 30, 45, 0.8, 3], [1, 1, 50, 65, 1.2, 5], (5, 6))
    alone = FitProblem(objective, params)
    with two_workers(kind, driver).start(objective) as pool:
        pooled = FitProblem(objective, params, pool=pool)
        np.testing.assert_allclose(
            pooled.chi2_batch(xs), alone.chi2_batch(xs), rtol=1e-12)
        for got, want in zip(
                pooled.residuals_batch(xs), alone.residuals_batch(xs)):
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    assert pooled.nevals() == alone.nevals() == 10
    assert pooled.best()[1] == pytest.approx(alone.best()[1], rel=1e-12)


def test_workers_take_placements_of_their_copies(driver):
    # One of other drivers of its observation, by its name, gives the
    # same values
    objective, params = mock_fit(bounded_properties(), driver, name='image')
    xs = np.random.default_rng(3).uniform(
        [-1, -1, 30, 45, 0.8, 3], [1, 1, 50, 65, 1.2, 5], (4, 6))
    workers = WorkersThreads([(driver, {}), (driver, dict(image=DriverHost()))])
    with workers.start(objective) as pool:
        np.testing.assert_allclose(
            FitProblem(objective, params, pool=pool).chi2_batch(xs),
            FitProblem(objective, params).chi2_batch(xs), rtol=1e-5)
    with pytest.raises(ValueError, match="unknown galaxies or observations"):
        WorkersThreads([(driver, dict(hi=driver))]).start(objective)


@pytest.mark.parametrize('kind', ['threads', 'processes'])
@pytest.mark.parametrize('fitter', [
    dict(type='lmfit.least_squares'), dict(type='cmaes')])
def test_a_fit_with_workers_is_the_fit_without(driver, fitter, kind):
    pytest.importorskip('cma')
    pytest.importorskip('lmfit')
    objective, params = mock_fit(bounded_properties(), driver)
    alone = fitter_parser.load(fitter).fit(objective, params)
    with two_workers(kind, driver).start(objective) as pool:
        pooled = fitter_parser.load(fitter).fit(objective, params, pool=pool)
    assert pooled.best().free == pytest.approx(alone.best().free, rel=1e-12)
    assert pooled.best().covariance.std == pytest.approx(
        alone.best().covariance.std, rel=1e-12)
    assert pooled.nevals == alone.nevals


def test_a_fit_with_workers_logs_its_evaluations_in_order(tmp_path):
    # A fit that resumes from its log without workers replays all of
    # it
    pytest.importorskip('cma')
    driver = DriverHost()
    objective, params = mock_fit(bounded_properties(), driver)
    filename = str(tmp_path / 'evaluations.bin')
    with WorkersThreads([driver, driver]).start(objective) as pool:
        pooled = FitterCMAES().fit(
            objective, params, log=EvaluationLog(filename), pool=pool)
    log = EvaluationLog.resume(filename)
    resumed = FitterCMAES().fit(objective, params, log=log)
    assert log.nreplayed() == pooled.nevals
    assert resumed.best().free == pooled.best().free


@pytest.mark.parametrize('kind', ['threads', 'processes'])
def test_workers_stop_their_sub_fits(kind):
    driver = DriverHost()
    control = StopControl()
    threading.Timer(0.5, control.stop).start()
    with two_workers(kind, driver).start(mock_objective(driver)) as pool:
        begin = time.perf_counter()
        with pytest.raises(Stopped):
            pool.map_lazily(
                run_until_stopped, lambda i: i, 10, control=control)
        # Processes take seconds to start; the sub-fits would never
        # end
        assert time.perf_counter() - begin < 30


def _failing_at_zero(copy, item, control):
    """A sub-fit of a bug at item 0 (for test_a_bug_in_an_item_...)."""
    if item == 0:
        raise ValueError("a bug")
    time.sleep(0.05)
    return item


def test_a_bug_in_an_item_stops_the_other_workers():
    # The other feeders went on with the rest of the items, e.g. ~150
    # refits of a bootstrap of 200
    driver = DriverHost()
    made = []

    def make(i):
        made.append(i)
        return i
    with two_workers('threads', driver).start(mock_objective(driver)) as pool:
        with pytest.raises(ValueError, match="a bug"):
            pool.map_lazily(_failing_at_zero, make, 40)
    assert len(made) < 5


@pytest.mark.parametrize('kind', ['threads', 'processes'])
def test_multistart_on_workers_is_multistart_without(kind):
    # Each start is a fit of its own, with its own random stream
    pytest.importorskip('cma')
    driver = DriverHost()
    objective, params = mock_fit(bounded_properties(), driver)
    fitter = dict(type='multistart', local=dict(type='cmaes'), nstarts=4)
    alone = fitter_parser.load(fitter).fit(objective, params)
    with two_workers(kind, driver).start(objective) as pool:
        pooled = fitter_parser.load(fitter).fit(objective, params, pool=pool)
    assert pooled.best().free == pytest.approx(alone.best().free, rel=1e-9)
    assert pooled.nevals == alone.nevals


def _interrupted(copy, item):
    """A function whose process gets the interrupt of a terminal."""
    os.kill(os.getpid(), signal.SIGINT)
    time.sleep(0.1)
    return item


def _run_for(seconds, item, control):
    """Return item after some seconds, or raise Stopped once stopped."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if control.stopped():
            raise Stopped("stopped")
        time.sleep(0.01)
    return item


def _running_a_second(copy, item, control):
    """A sub-fit that runs for a second."""
    return _run_for(1, item, control)


def _failing_at_one(copy, item, control):
    """A sub-fit of a bug at item 1, the others running for 3 s."""
    if item == 1:
        raise ValueError("a bug")
    return _run_for(3, item, control)


class _Alarm(Exception):
    """The error of an alarm in the thread that waits for workers."""


def test_worker_processes_leave_interrupts_to_the_program():
    # Ctrl-C reaches every process of the group of the terminal: the
    # workers raised KeyboardInterrupt as the result of their function
    driver = DriverHost()
    with two_workers('processes', driver).start(
            mock_objective(driver)) as pool:
        try:
            assert pool.map(_interrupted, [1, 2]) == [1, 2]
        except KeyboardInterrupt:
            pytest.fail("a worker process took the interrupt")


def test_a_worker_process_raises_the_error_of_its_copy(monkeypatch):
    # Its initializer raised it, which only broke the pool, without a
    # word of why. Run here: its process limits are not this one's
    monkeypatch.setattr(processes.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(
        processes.threadpoolctl, 'threadpool_limits', lambda threads: None)
    monkeypatch.setattr(processes, '_process_copy', None, raising=False)
    processes._start_process(
        CopyParts(None, {}, None), ((), ()), 1, threading.Event())
    with pytest.raises(AttributeError, match="group"):
        processes._run_in_process(_interrupted, [1])


def test_an_error_of_the_waiting_thread_stops_the_workers():
    # E.g. KeyboardInterrupt: it came once every item had run, here 8 s
    def alarm(signum, frame):
        raise _Alarm()
    driver = DriverHost()
    previous = signal.signal(signal.SIGALRM, alarm)
    try:
        with two_workers('threads', driver).start(
                mock_objective(driver)) as pool:
            begin = time.perf_counter()
            signal.setitimer(signal.ITIMER_REAL, 0.3)
            with pytest.raises(_Alarm):
                pool.map_lazily(_running_a_second, lambda i: i, 8)
            assert time.perf_counter() - begin < 2.5
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def test_a_bug_in_an_item_stops_the_items_running():
    # The item of the other worker ran to its end (3 s); the error is
    # the bug, not the Stopped of the item that it stopped
    driver = DriverHost()
    with two_workers('processes', driver).start(
            mock_objective(driver)) as pool:
        # The processes start
        assert pool.map_lazily(_running_a_second, lambda i: i, 2) == [0, 1]
        begin = time.perf_counter()
        with pytest.raises(ValueError, match="a bug"):
            pool.map_lazily(_failing_at_one, lambda i: i, 2)
        assert time.perf_counter() - begin < 2


def test_a_pool_closes_every_worker_when_one_fails_to():
    # It stopped at the first that raised
    closed = []

    class Failing(WorkersThreads):
        def launch(self, objective, placements):
            workers = super().launch(objective, placements)
            for k, worker in enumerate(workers):
                worker.close = closing(k, worker.close)
            return workers

    def closing(k, close):
        def close_and_record():
            closed.append(k)
            close()
            if k == 0:
                raise RuntimeError("cannot close")
        return close_and_record
    driver = DriverHost()
    pool = Failing([driver, driver]).start(mock_objective(driver))
    assert pool.map(lambda copy, item: item, [1, 2]) == [1, 2]
    with pytest.raises(RuntimeError, match="cannot close"):
        pool.close()
    assert closed == [0, 1]
