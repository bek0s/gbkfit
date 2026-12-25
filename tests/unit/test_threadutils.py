import threading

import pytest
# (the BLAS libraries to limit: numpy's and scipy's)
import numpy  # noqa: F401
import scipy.linalg  # noqa: F401
import threadpoolctl

from gbkfit.utils import threadutils


def blas_threads() -> list[int]:
    """The number of threads of each BLAS library loaded."""
    return [
        info['num_threads'] for info in threadpoolctl.threadpool_info()
        if info['user_api'] == 'blas']


def test_blas_runs_on_one_thread_in_the_context():
    before = blas_threads()
    with threadutils.single_threaded_blas():
        assert blas_threads() == [1] * len(before)
        with threadutils.single_threaded_blas():
            assert blas_threads() == [1] * len(before)
        assert blas_threads() == [1] * len(before)
    assert blas_threads() == before


def test_contexts_at_once_take_the_fewest_threads():
    before = blas_threads()
    with threadutils.blas_limit(4):
        assert blas_threads() == [min(4, n) for n in before]
        with threadutils.single_threaded_blas():
            assert blas_threads() == [1] * len(before)
        assert blas_threads() == [min(4, n) for n in before]
    assert blas_threads() == before


def test_a_limit_does_not_raise_the_threads():
    # (e.g. of OMP_NUM_THREADS=2)
    with threadpoolctl.threadpool_limits(2, user_api='blas'):
        before = blas_threads()
        assert before and max(before) <= 2
        with threadutils.blas_limit(4):
            assert blas_threads() == before
        assert blas_threads() == before


def test_the_limit_lasts_while_any_thread_is_in_the_context():
    before = blas_threads()
    entered, leave = threading.Event(), threading.Event()

    def other_thread():
        with threadutils.single_threaded_blas():
            entered.set()
            leave.wait()

    thread = threading.Thread(target=other_thread)
    thread.start()
    entered.wait()
    with threadutils.single_threaded_blas():
        # The other thread leaves first
        leave.set()
        thread.join()
        assert blas_threads() == [1] * len(before)
    assert blas_threads() == before


def test_the_threads_of_the_process_are_those_outside_of_the_limits():
    # (e.g. those of OMP_NUM_THREADS=2)
    with threadpoolctl.threadpool_limits(2, user_api='blas'):
        threads = max(blas_threads())
        assert threadutils.process_threads() == threads
        with threadutils.single_threaded_blas():
            assert threadutils.process_threads() == threads
        assert threadutils.process_threads() == threads


def test_a_map_in_threads_keeps_the_order_and_the_threads():
    names = set()

    def square(x):
        names.add(threading.current_thread().name)
        return x * x

    with threadpoolctl.threadpool_limits(2, user_api='blas'):
        assert threadutils.thread_map(square, range(50)) \
            == [x * x for x in range(50)]
    assert 1 <= len(names) <= 2
    assert threadutils.thread_map(square, []) == []


def test_a_map_in_threads_raises_the_error_of_its_function():
    def inverse(x):
        return 1 / x

    with pytest.raises(ZeroDivisionError):
        threadutils.thread_map(inverse, [1, 0, 2])
