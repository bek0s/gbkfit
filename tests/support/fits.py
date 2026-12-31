"""
Fits for the tests: a mock image of known parameters, and controls that
stop a fit.
"""

import time

import numpy as np

from gbkfit.control import StopControl, Stopped
from gbkfit.dataset import Data, DatasetPixelBrightness
from gbkfit.driver import DriverHost
from gbkfit.fitting import SubFitLog
from gbkfit.instrument import ImageInstrument, PSFGauss
from gbkfit.model import galaxy_parser
from gbkfit.objective import Likelihoods, Objective
from gbkfit.observation import ObservationGroup, ObservationPixelBrightness
from gbkfit.parallel import WorkersProcesses, WorkersThreads
from gbkfit.params import ParamSpace


# A disk of rings out to beyond the image
GALAXY = dict(components=[dict(
    type='continuum_thin_disk',
    rnodes=list(range(0, 30)),
    rptraits=dict(type='exponential'))])


TRUE = dict(xpos=0.7, ypos=-0.4, posa=40.0, incl=55.0, rpt_a=1.0, rpt_s=4.0)


START = dict(
    xpos=(0.0, -4, 4), ypos=(0.0, -4, 4), posa=(30.0, 0, 90),
    incl=(45.0, 20, 80), rpt_a=(0.7, 0.1, 5), rpt_s=(3.0, 1, 10))


def mock_objective(
        driver, seed=1, error_scale=1.0, likelihood=None, name=None,
        flux_scale=None):
    """
    An objective of a mock image, seen through a PSF (without one, the
    cusp of the exponential disk makes the chi-square kink at the centre
    of a pixel), with noise of 1% of its peak, and errors of error_scale
    times it, under a likelihood, of an observation of a name and a flux
    scale (with nothing solved).
    """
    def group(dataset, flux_scale=None):
        observation = ObservationPixelBrightness.from_data(
            dataset, instrument=ImageInstrument(psf=PSFGauss(1.5)),
            flux_scale=flux_scale, name=name)
        return ObservationGroup(
            galaxy_parser.load(GALAXY), observation).plan(driver)
    shape = (32, 32)
    image = group(DatasetPixelBrightness(Data(np.zeros(shape))))
    model = image.model_h(
        ParamSpace.from_properties(image.group().pdescs(), TRUE).evaluate())[0]
    model = model['brightness'].data
    sigma = 0.01 * model.max()
    noise = np.random.default_rng(seed).normal(0, sigma, shape)
    dataset = DatasetPixelBrightness(
        Data(model + noise, error=np.full(shape, error_scale * sigma)))
    plan = group(dataset, flux_scale)
    return Objective(plan, Likelihoods(plan.group(), [dataset], likelihood))


def bounded_properties():
    """The parameters from START, within its bounds."""
    return {
        name: dict(value=value, min=lo, max=hi)
        for name, (value, lo, hi) in START.items()}


def prior_properties():
    """
    Uniform priors of +-10 errors around the truth, so that the samplers
    need few evaluations.
    """
    errors = dict(
        xpos=0.01, ypos=0.01, posa=0.25, incl=0.25, rpt_a=0.01, rpt_s=0.03)
    return {
        name: dict(min=TRUE[name] - 10 * error, max=TRUE[name] + 10 * error)
        for name, error in errors.items()}


def mock_fit(properties, driver=None, **options):
    """
    A mock objective of the given options (see mock_objective), on the
    host by default, and its parameters of the given properties.
    """
    objective = mock_objective(driver or DriverHost(), **options)
    return objective, ParamSpace.from_properties(
        objective.pdescs(), properties)


class StopAfter(StopControl):
    """A control that stops a fit after n evaluations."""

    def __init__(self, n):
        super().__init__()
        self._n = n

    def stopped(self):
        self._n -= 1
        return self._n < 0


def two_workers(kind, driver):
    """Return two workers of a kind on a driver."""
    return WorkersThreads([driver, driver]) if kind == 'threads' \
        else WorkersProcesses(drivers=[driver, driver])


class StopAfterOutcomes(SubFitLog):
    """A log of sub-fits that stops a fit once it has n outcomes."""

    def __init__(self, filename, control, n):
        super().__init__(filename)
        self._control = control
        self._n = n

    def append(self, index, outcome):
        super().append(index, outcome)
        if len(self.outcomes()) >= self._n:
            self._control.stop()


def run_until_stopped(objective, item, control):
    """A sub-fit that runs until its control stops it."""
    while not control.stopped():
        time.sleep(0.01)
    raise Stopped("stopped")
