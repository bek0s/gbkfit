"""
Tests of the workers of clusters (see gbkfit.parallel): of Ray and Dask
in clusters of this machine, and of MPI in a job of this machine. They
evaluate batches, refit bootstraps and stop their sub-fits as the
workers of this machine do (see test_fitting).
"""

import collections
import os
import pathlib
import pickle
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from gbkfit.control import StopControl, Stopped
from gbkfit.driver.drivers.host import DriverHost
from gbkfit.fitting import (
    BootstrapBlocks, BootstrapOptions, FitProblem, fitter_parser,
    run_bootstrap)
from gbkfit.params import ParamSpace
from gbkfit.parallel import Workers, WorkersDask, WorkersRay
from gbkfit.parallel._workers import copy_parts, own_placement
from gbkfit.parallel.mpi import _message, _serve

from test_fitting import bounded_properties, mock_objective, run_until_stopped


def check_workers(workers: Workers) -> None:
    """
    Check that workers evaluate batches and refit a bootstrap as the
    objective alone, and stop their sub-fits.
    """
    objective = mock_objective(DriverHost())
    params = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties(),
        derived=dict(d='xpos + 2 * ypos'))
    xs = np.random.default_rng(2).uniform(
        [-1, -1, 30, 45, 0.8, 3], [1, 1, 50, 65, 1.2, 5], (5, 6))
    fitter = fitter_parser.load(dict(type='scipy.least_squares'))
    start = fitter.fit(objective, params).best().elements
    options = BootstrapOptions(4, BootstrapBlocks([4, 4]))
    alone = run_bootstrap(objective, params, start, fitter, options)
    with workers.start(objective) as pool:
        np.testing.assert_allclose(
            FitProblem(objective, params, pool=pool).chi2_batch(xs),
            FitProblem(objective, params).chi2_batch(xs), rtol=1e-12)
        pooled = run_bootstrap(objective, params, start, fitter, options, pool)
        np.testing.assert_allclose(pooled.samples, alone.samples, rtol=1e-9)
        control = StopControl()
        threading.Timer(1.0, control.stop).start()
        with pytest.raises(Stopped):
            pool.map_lazily(
                run_until_stopped, lambda i: i, 10, control=control)


def path_of_tests() -> str:
    """
    Return PYTHONPATH with the folder of the tests, whose modules the
    workers import (e.g. for run_until_stopped).
    """
    return os.pathsep.join(
        [str(pathlib.Path(__file__).parent), os.environ.get('PYTHONPATH', '')])


@pytest.fixture
def tests_importable(monkeypatch):
    # For the processes of the clusters, which this process starts
    monkeypatch.setenv('PYTHONPATH', path_of_tests())


def test_workers_of_ray(tests_importable):
    ray = pytest.importorskip('ray')
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    try:
        check_workers(WorkersRay(count=2))
    finally:
        ray.shutdown()


def test_workers_of_dask(tests_importable):
    distributed = pytest.importorskip('distributed')
    with distributed.LocalCluster(
            n_workers=2, threads_per_worker=1, processes=True,
            dashboard_address=None) as cluster, \
            distributed.Client(cluster):
        check_workers(WorkersDask(count=2))


def test_workers_of_dask_of_an_address_close_their_client(tests_importable):
    # The client that they made for the address used to stay open
    distributed = pytest.importorskip('distributed')
    with distributed.LocalCluster(
            n_workers=2, threads_per_worker=1, processes=True,
            dashboard_address=None) as cluster:
        check_workers(WorkersDask(count=2, address=cluster.scheduler_address))
        with pytest.raises(ValueError):
            distributed.get_client()


# The program of the job of the test of MPI
_MPI_PROGRAM = '''
from gbkfit.parallel import WorkersMPI
from test_parallel import check_workers
check_workers(WorkersMPI())
print('workers of MPI: ok')
'''


def run_mpi_job(nranks, *args, timeout, **env):
    """
    Run a job of MPI of this machine, python -m gbkfit.parallel with the
    arguments, in the environment with the variables given; or skip
    without mpi4py or mpiexec. The environment is without variables of
    MPI: a library that starts MPI in this process sets them (e.g.
    UltraNest, in a test of fitters before), and an mpiexec that
    inherits them fails at once, without a word.
    """
    pytest.importorskip('mpi4py')
    if shutil.which('mpiexec') is None:
        pytest.skip("needs mpiexec")
    clean = {
        key: value for key, value in os.environ.items()
        if not key.startswith(('OMPI_', 'PMIX_'))}
    return subprocess.run(
        ['mpiexec', '-n', str(nranks), '--oversubscribe', sys.executable,
         '-m', 'gbkfit.parallel', *args],
        capture_output=True, text=True, env=clean | env, timeout=timeout)


def test_workers_of_mpi(tmp_path):
    # A job of 3 ranks: the program and 2 workers
    program = tmp_path / 'program.py'
    program.write_text(_MPI_PROGRAM)
    result = run_mpi_job(
        3, str(program), timeout=300, PYTHONPATH=path_of_tests())
    assert 'workers of MPI: ok' in result.stdout, result.stderr[-3000:]


def test_a_wrong_command_of_the_launcher_ends_its_job():
    # The other ranks used to wait for the first, which had exited
    result = run_mpi_job(2, '-m', timeout=120)
    assert result.returncode != 0
    assert 'usage: mpiexec' in result.stderr, result.stderr[-3000:]


class FakeComm:
    """
    The communicator of a rank of workers of MPI, with the messages of
    the first rank given at once; its replies are pickled, as MPI sends
    them.
    """

    def __init__(self, messages):
        self.messages = collections.deque(messages)
        self.replies = []

    def recv(self, source, tag):
        return self.messages.popleft()

    def iprobe(self, source, tag):
        return bool(self.messages)

    def send(self, message, dest, tag):
        self.replies.append(pickle.loads(pickle.dumps(message)))


def start_message(key, objective):
    """The message that starts a copy of an objective on a rank."""
    return _message(
        'start', key, copy_parts(objective), own_placement(objective), None)


def stop_on_control(copy, item, control):
    """A function that runs until its control stops it."""
    while not control.stopped():
        time.sleep(0.01)
    return 'stopped'


def plus_one(copy, item):
    """A function of an item."""
    return item + 1


def a_function(copy, item):
    """A function whose result cannot be pickled."""
    return lambda: item


def test_a_rank_whose_copy_failed_answers_the_calls_of_its_pool():
    # It used to exit, and the first rank waited for its reply forever
    comm = FakeComm([
        _message('start', 0, None, ((), ()), None),
        _message('run', 0, stop_on_control, [1]),
        _message('run_controlled', 0, stop_on_control, 1),
        ('close', 0), ('exit',)])
    _serve(comm)
    assert [ok for ok, _ in comm.replies] == [False, False]


def test_a_rank_keeps_the_messages_that_come_as_a_function_runs():
    # A message of another pool that came before the stop used to be
    # lost
    objective = mock_objective(DriverHost())
    comm = FakeComm([
        start_message(0, objective), start_message(1, objective),
        _message('run_controlled', 0, stop_on_control, None),
        _message('run', 1, plus_one, [41]), ('stop', 0),
        ('close', 0), ('close', 1), ('exit',)])
    _serve(comm)
    assert comm.replies == [(True, 'stopped'), (True, [42])]


def test_a_rank_sends_an_error_for_a_result_it_cannot_send():
    objective = mock_objective(DriverHost())
    comm = FakeComm([
        start_message(0, objective),
        _message('run', 0, a_function, [1]),
        ('close', 0), ('exit',)])
    _serve(comm)
    [(ok, failure)] = comm.replies
    assert not ok and 'could not be sent' in str(failure.error)


def test_workers_of_mpi_are_made_outside_their_job():
    # The configuration of a cluster fit is evaluated anywhere; the job
    # is needed on first use: audit 2026-10-31 #28
    from gbkfit.parallel import WorkersMPI
    pool = WorkersMPI().start(mock_objective(DriverHost()))
    with pytest.raises(RuntimeError, match="launcher of GBKFIT"):
        pool.size()


# Code review 2026-12 (parallel pass)


def a_megabyte(copy, item):
    """A result of a megabyte."""
    return bytes(2 ** 20)


def echo(copy, item):
    """The item."""
    return item


def failing(copy, item):
    """A function that fails."""
    raise ValueError(f"item {item} failed")


def stopped_at_once(copy, item, control):
    """Whether the control of the function is stopped as it starts."""
    return control.stopped()


# The program of the job of the test of the code review: results over
# 32 KiB used to corrupt the heap of the first rank, and the job hung; a
# function of the program killed its rank (the job hung); the errors of
# the ranks came without their traceback; two pools used at once from
# threads could swap their replies; and the program could not import
# the modules next to it
_MPI_REVIEW_PROGRAM = '''
import threading
from gbkfit.driver.drivers.host import DriverHost
from gbkfit.parallel import WorkersMPI
from test_fitting import mock_objective
from test_parallel import a_megabyte, echo, failing


def of_this_program(copy, item):
    return item


objective = mock_objective(DriverHost())
with WorkersMPI().start(objective) as pool:
    print('sizes:', {len(r) for r in pool.map(a_megabyte, range(4))})
    try:
        pool.map(of_this_program, [1])
    except AttributeError as e:
        print('of the program:', 'of_this_program' in str(e))
    try:
        pool.map(failing, [1])
    except ValueError as e:
        print('traceback:', 'in failing' in str(e.__cause__))

own = {}


def use(label):
    with WorkersMPI().start(objective) as pool:
        own[label] = all(
            pool.map(echo, [(label, i), (label, i + 1)])
            == [(label, i), (label, i + 1)] for i in range(200))


threads = [threading.Thread(target=use, args=(label,)) for label in 'ab']
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print('pools at once:', dict(sorted(own.items())))
import next_to_it
print('next to it:', next_to_it.VALUE)
'''


def test_workers_of_mpi_of_the_code_review(tmp_path):
    program = tmp_path / 'program.py'
    program.write_text(_MPI_REVIEW_PROGRAM)
    (tmp_path / 'next_to_it.py').write_text("VALUE = 'found'\n")
    result = run_mpi_job(
        3, str(program), timeout=180, PYTHONPATH=path_of_tests())
    assert result.stdout.splitlines() == [
        'sizes: {1048576}', 'of the program: True', 'traceback: True',
        "pools at once: {'a': True, 'b': True}", 'next to it: found'
    ], result.stderr[-3000:]


def test_a_rank_stops_only_for_its_pool():
    # A stop of another pool stopped the function that ran
    objective = mock_objective(DriverHost())
    comm = FakeComm([
        start_message(0, objective),
        _message('run_controlled', 0, stopped_at_once, None),
        ('stop', 1), ('close', 0), ('exit',)])
    _serve(comm)
    assert comm.replies == [(True, False)]


def test_a_rank_answers_a_function_it_cannot_unpickle():
    # E.g. one of the program's __main__: the rank died, and the first
    # waited for its reply forever
    objective = mock_objective(DriverHost())
    comm = FakeComm([
        start_message(0, objective),
        ('run', 0, b'c__main__\nno_such_function\n.'),
        _message('run', 0, plus_one, [41]), ('close', 0), ('exit',)])
    _serve(comm)
    [(ok, failure), reply] = comm.replies
    assert not ok and isinstance(failure.error, AttributeError)
    assert reply == (True, [42])


def test_the_errors_of_a_rank_carry_its_traceback():
    objective = mock_objective(DriverHost())
    comm = FakeComm([
        start_message(0, objective), _message('run', 0, failing, [3]),
        ('close', 0), ('exit',)])
    _serve(comm)
    [(ok, failure)] = comm.replies
    assert not ok and str(failure.error) == "item 3 failed"
    assert failure.error.__traceback__ is None
    assert 'in failing' in failure.text
