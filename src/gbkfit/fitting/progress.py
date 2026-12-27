"""
The progress of fits: how many models a fitter evaluates, as far as it
is known before it runs (see FitWork), and what the fit problem reports
as it runs (see FitProblem and FitProgress), to observers that the
caller of Fitter.fit passes, which decide what to show and where
(e.g. the fit task: a line on the terminal, the log, a file of JSON
lines). The fitters need not report anything: every one of them
evaluates the models through the problem.
"""

import dataclasses
from collections.abc import Callable
from typing import Literal, NamedTuple, TypeAlias


__all__ = [
    'FitProgress',
    'FitWork',
    'ProgressObserver'
]


class FitWork(NamedTuple):
    """
    How many models a fitter evaluates, as far as its options tell
    before it runs (see Fitter.work): in parts of so many models each.

    Attributes
    ----------
    models : int
        The models of a part.
    unit : {'step', 'point', 'save'}
        What a part is (e.g. a step of least squares: the model at new
        values, and those of its derivatives).
    parts : int or None
        How many parts it runs; None if it stops at a tolerance.
    """
    models: int
    unit: Literal['step', 'point', 'save']
    parts: int | None = None


@dataclasses.dataclass(frozen=True)
class FitProgress:
    """
    The state of a fit, as the fit problem reports it.

    Attributes
    ----------
    stage : str
        What the fit is doing: 'fit', or 'uncertainty' (the uncertainty
        of the solutions, after the fitter).
    nevals : int
        The model evaluations so far.
    elapsed : float
        The time since the fit started (s).
    chi2 : float
        The chi-square of the last evaluation, or of optimizers whose
        cost is not the chi-square, their cost (see merit).
    best_chi2 : float
        The lowest of those so far.
    best : dict of str to float, optional
        The free values at the lowest chi-square, by element name (None
        before a finite chi-square).
    final : bool
        Whether this is the last report of the fit.
    merit : str
        What chi2 and best_chi2 are: 'chi2', or 'cost', the cost of
        optimizers that is not the chi-square (the AICp, or a merit with
        the chi-square of the priors; see FitProblem.cost).
    done, total : int, optional
        How far the fitter is, of a fitter of a fixed length: done of
        total, in its unit (e.g. 6240 of 20000 steps); None for one that
        stops at a tolerance (e.g. least squares, nested sampling), and
        after the fitter (the stage 'uncertainty').
    unit : str, optional
        What done and total count (e.g. 'steps', 'points', 'starts',
        'saves').
    step_models : int, optional
        The models that each step of the fitter evaluates, of one that
        goes by steps (e.g. of least squares, 11 of 10 free values: the
        model, and its derivatives; see FitWork).
    """
    stage: str
    nevals: int
    elapsed: float
    chi2: float
    best_chi2: float
    best: dict[str, float] | None
    final: bool = False
    merit: str = 'chi2'
    done: int | None = None
    total: int | None = None
    unit: str | None = None
    step_models: int | None = None


# A function that receives the progress of a fit
ProgressObserver: TypeAlias = Callable[[FitProgress], None]
