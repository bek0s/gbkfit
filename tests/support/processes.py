"""
Functions of the tests in processes of their own.
"""

import concurrent.futures
import multiprocessing

import pytest


def call_with_threads(count, function, *args):
    """
    Return what a function of a module returns for the arguments in a
    new process, whose kernels run on a number of threads: OpenMP reads
    it only as a process starts.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('OMP_NUM_THREADS', str(count))
        with concurrent.futures.ProcessPoolExecutor(
                1, multiprocessing.get_context('spawn')) as process:
            return process.submit(function, *args).result()
