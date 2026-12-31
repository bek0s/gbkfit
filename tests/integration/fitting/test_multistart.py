"""
Tests for the fitter that starts others from many points.
"""

import pytest

from gbkfit.control import StopControl
from gbkfit.driver import DriverHost
from gbkfit.fitting import EvaluationLog, fitter_parser
from gbkfit.fitting.fitters.cmaes import FitParamCMAES
from gbkfit.fitting.fitters.multistart import FitterMultiStart
from gbkfit.fitting.fitters.scipy import FitterScipyLeastSquares
from gbkfit.objective import LikelihoodUser
from gbkfit.params import ParamSpace
from support.fits import (
    TRUE, StopAfterOutcomes, bounded_properties, mock_fit, mock_objective)


def test_multistart_finds_the_four_minima_of_a_thin_disk():
    # The image of a thin disk is the same at posa and posa + 180, and
    # at incl and 180 - incl: in these bounds there are four minima
    pytest.importorskip('lmfit')
    objective = mock_objective(DriverHost())
    properties = bounded_properties() | dict(
        posa=dict(value=100, min=0, max=360),
        incl=dict(value=90.5, min=10, max=170))
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    fitter = fitter_parser.load(dict(
        type='multistart', local=dict(type='lmfit.least_squares'),
        nstarts=16))
    result = fitter.fit(objective, params)
    best = result.best().chi2
    minima = {
        (round(s.free['posa']), round(s.free['incl']))
        for s in result.solutions if s.chi2 < best * (1 + 1e-6)}
    assert minima == {(40, 55), (220, 55), (40, 125), (220, 125)}


class LogStoppingAfterStarts(EvaluationLog):
    """
    A log of a fit whose log of sub-fits stops it after n outcomes.
    """

    def __init__(self, filename, control, n):
        super().__init__(filename)
        self._stopping = StopAfterOutcomes(
            super().subfits().filename(), control, n)

    def subfits(self):
        return self._stopping

    def close(self):
        super().close()
        self._stopping.close()


def test_a_stopped_multistart_resumes_from_the_starts_of_its_log(tmp_path):
    # Stopped after two starts, it resumes with them, and runs the
    # others
    pytest.importorskip('cma')
    objective, params = mock_fit(bounded_properties())
    fitter = dict(type='multistart', local=dict(type='cmaes'), nstarts=4)
    whole = fitter_parser.load(fitter).fit(objective, params)
    filename = str(tmp_path / 'evaluations.bin')
    control = StopControl()
    log = LogStoppingAfterStarts(filename, control, 2)
    stopped = fitter_parser.load(fitter).fit(
        objective, params, control=control, log=log)
    log.close()
    assert not stopped.success
    log = EvaluationLog.resume(filename)
    assert sorted(log.subfits().outcomes()) == [0, 1]
    resumed = fitter_parser.load(fitter).fit(objective, params, log=log)
    log.close()
    assert resumed.best().free == whole.best().free
    assert resumed.nevals == whole.nevals
    # The starts of another seed are others
    log = EvaluationLog.resume(filename)
    with pytest.raises(ValueError, match="of another seed: delete"):
        fitter_parser.load(fitter | dict(seed=1)).fit(
            objective, params, log=log)
    log.close()


def test_multistart_skips_starts_the_parameters_reject():
    # rpt_s is nan for xpos < 0.6: the starts there fail, and are
    # skipped
    pytest.importorskip('lmfit')
    objective = mock_objective(DriverHost())
    properties = bounded_properties() | dict(
        xpos=dict(value=0.65, min=-4, max=4),
        rpt_s='np.sqrt(xpos - 0.6) * 0 + 4')
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    result = fitter_parser.load(dict(
        type='multistart', local=dict(type='scipy.least_squares'),
        nstarts=8)).fit(objective, params)
    starts = result.diagnostics['starts']
    assert any('error' in start for start in starts)
    assert result.best().free['xpos'] == pytest.approx(TRUE['xpos'], abs=0.05)


def test_multistart_needs_what_its_local_fitter_needs(tmp_path):
    # Least squares need the residuals, which a likelihood of the
    # log-likelihood has none of: refused before the starts
    (tmp_path / 'like.py').write_text(
        "import numpy as np\n"
        "def log_like(item, data, model, error, mask, params):\n"
        "    return -0.5 * np.sum(((model - data) / error) ** 2)\n")
    likelihood = LikelihoodUser.from_file(
        str(tmp_path / 'like.py'), 'log_like', 'log_likelihood')
    objective, params = mock_fit(bounded_properties(), likelihood=likelihood)
    fitter = FitterMultiStart(FitterScipyLeastSquares())
    assert fitter.info.needs == ('residuals',)
    with pytest.raises(ValueError, match="function of the log-likelihood"):
        fitter.fit(objective, params)


def test_multistart_runs_any_optimizer_with_its_options():
    # Each start keeps the options of the optimizer (here the sigma of
    # CMA-ES) at another initial value; samplers have no initial value
    pytest.importorskip('cma')
    multistart = fitter_parser.load(dict(
        type='multistart', local=dict(type='cmaes')))
    assert multistart.fit_param_class() is FitParamCMAES
    start = FitParamCMAES(1, 0, 4, sigma=0.3).with_value(2.5)
    assert (start.value(), start.sigma(), start.maximum()) == (2.5, 0.3, 4)
    pytest.importorskip('dynesty')
    with pytest.raises(ValueError, match="must be an optimizer"):
        fitter_parser.load(dict(
            type='multistart', local=dict(type='dynesty.static')))
