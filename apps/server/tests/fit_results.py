"""Results of fits, made without a fit."""

import numpy as np

from gbkfit.fitting import Covariance, FitResult, FitSolution


def fit_result(properties, best, std, periods):
    """
    Return a result of a least-squares fit.

    Parameters
    ----------
    properties
        The properties of the parameters.
    best
        The best value of each parameter.
    std
        The error of each free parameter.
    periods
        The period of each periodic parameter.
    """
    free = {name: best[name] for name in std}
    covariance = Covariance(
        names=tuple(std), matrix=np.diag([x ** 2 for x in std.values()]),
        std=std, element_std=dict.fromkeys(best, 0.0) | std, derived_std={},
        rank=len(std), unconstrained=(), at_bounds=(), scaled=True,
        raw_std={name: x / 4 for name, x in std.items()})
    solution = FitSolution(
        free=free, values=best, elements=best, derived={}, chi2=120.0,
        nresiduals=100, nfitted=len(free), dof=100 - len(free),
        reduced_chi2=120 / (100 - len(free)), log_likelihood=-60.0,
        log_prior=None, aic=124.0, bic=129.0, aicp=124.0,
        covariance=covariance, laplace=None)
    return FitResult(
        fitter=dict(type='scipy.least_squares'),
        params=dict(properties=properties), versions={},
        solutions=(solution,), posterior=None, evidence=None, nevals=42,
        time=1.5, success=True, message='it converged', diagnostics={},
        periods=periods, beam_pixels=(4.0, None))
