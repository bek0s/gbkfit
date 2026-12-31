"""
Shared test configuration and fixtures.

The tests are in folders by what they need:

- unit: one piece of the library, without a model of an observation
- integration: models of observations, objectives and fits
- e2e: end to end: tasks, from files to files, and the golden cases
- native: the kernels of the drivers

each with the folders of the packages of the library. The modules that
they share are in support, and their data in data. A test file has a
name of its own in all folders.

Tests that use the `driver` fixture run once per driver (host and cuda).
A driver that is not available is skipped, unless it is listed in the
GBKFIT_REQUIRE_DRIVERS environment variable (e.g. "host" or
"host,cuda"), in which case its tests fail. This lets CI make sure the
native modules were actually built and are being tested.

Tests marked slow (e.g. full fits by samplers) run only with --runslow.
"""

import os

import pytest


REQUIRED_DRIVERS = {
    name.strip()
    for name in os.environ.get('GBKFIT_REQUIRE_DRIVERS', '').split(',')
    if name.strip()}


def pytest_addoption(parser):
    parser.addoption(
        '--runslow', action='store_true',
        help="also run the tests marked slow (e.g. full fits by samplers)")


def pytest_configure(config):
    """
    Share the cores between the workers of pytest-xdist, which are
    started later: by default, each would run the kernels on all.
    """
    if workers := len(config.getoption('tx', None) or []):
        threads = str(max(1, os.cpu_count() // workers))
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ.setdefault(name, threads)


def pytest_collection_modifyitems(config, items):
    if config.getoption('--runslow'):
        return
    skip = pytest.mark.skip(reason="slow: run with --runslow")
    for item in items:
        if 'slow' in item.keywords:
            item.add_marker(skip)


def _create_driver(name):
    """
    Create the named driver. Raise an exception if it is unavailable.
    """
    if name == 'host':
        from gbkfit.driver import DriverHost
        return DriverHost()
    if name == 'cuda':
        import cupy
        from gbkfit.driver import DriverCuda
        if not cupy.cuda.is_available():
            raise RuntimeError("no CUDA device found")
        return DriverCuda()
    raise ValueError(f"unknown driver: {name}")


@pytest.fixture(
    scope='session',
    params=['host', pytest.param('cuda', marks=pytest.mark.cuda)])
def driver(request):
    """A gbkfit driver; tests using it run once for each driver."""
    name = request.param
    try:
        return _create_driver(name)
    except Exception as e:
        message = f"{name} driver not available: {e}"
        if name in REQUIRED_DRIVERS:
            pytest.fail(message)
        pytest.skip(message)


@pytest.fixture(autouse=True)
def _run_in_tmp_path(tmp_path, monkeypatch):
    """
    Run every test inside its own temporary directory, because parts of
    gbkfit write their output files to the current working directory.
    """
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def force_evaluation(monkeypatch):
    """
    Return a function that makes the scenes of the observations planned
    from then on in the test be evaluated as given (a SceneEvaluation of
    gbkfit.model, or its value: 'plane', 'depth' or 'transfer') instead
    of as their components need (see Scene.evaluation): for the tests
    that compare the evaluations of one scene that can evaluate it
    (e.g. a thin disk on the plane of the sky and on a depth axis, which
    give the same model).
    """
    from gbkfit.model import Scene, SceneEvaluation

    def force(evaluation):
        evaluation = SceneEvaluation(evaluation)
        monkeypatch.setattr(Scene, 'evaluation', lambda self: evaluation)
    return force
