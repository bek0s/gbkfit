"""
The runs of fits as the clients know them: each in one state, from the
moment it is asked for (see KnownRuns).
"""

from typing import Annotated, Literal

from pydantic import Field

from gbkfit_server.model import Model, Time

from .progress import FitProgress


__all__ = [
    'AnyRun',
    'EndedRun',
    'FitWarning',
    'FittedDataset',
    'ProgressChanged',
    'Run',
    'RunBase',
    'RunChanged',
    'RunDeleted',
    'RunStatistics',
    'RunStop',
    'RunningRun',
    'Runs',
    'StartRun',
    'UnreadableRun',
    'WaitingRun'
]


class FittedDataset(Model):
    """A dataset that a run fitted."""
    observation: int
    """The index of its observation."""
    name: str | None
    """null: it is in place, in the setup."""


class FitWarning(Model):
    """What is wrong with a result, though its fit ended."""
    kind: str
    """E.g. 'not_converged'; one not known shows its message."""
    message: str
    elements: tuple[str, ...]


class RunStatistics(Model):
    """Those of the best solution; null: not defined."""
    reduced_chi2: float | None
    bic: float | None
    npoints: int


class RunBase(Model):
    """A run of a setup of a project."""
    run: str
    """Its folder in the workspace: its name everywhere."""
    project: str
    setup: str
    number: int
    created: Time
    """When it started, or until then, when it was asked for."""
    order: int
    """Raised as its state or its files change; it never goes back."""


class WaitingRun(RunBase):
    """
    A run that waits for others, or whose process starts: its recipe is
    that of the moment it was asked for.
    """
    state: Literal['queued', 'starting']


class RunningRun(RunBase):
    """A run that is going, or was asked to stop and has not ended."""
    state: Literal['running', 'stopping']
    progress: FitProgress | None
    """null: before its first report."""
    can_resume: bool
    """Whether it could go on if it were stopped."""


class EndedRun(RunBase):
    """A run that ended, at its end or before it."""
    state: Literal['paused', 'stopped', 'complete', 'failed']
    updated: Time
    datasets: tuple[FittedDataset, ...]
    fitter: str | None
    """Its type; null: there is no result."""
    statistics: RunStatistics | None
    """null: there is no result."""
    warnings: tuple[FitWarning, ...]
    """The worst first."""
    can_resume: bool
    has_posterior: bool
    data_revision: str | None
    """
    Of the sections datasets and likelihoods of its recipe: the
    chi-squares of two runs can be compared if it is the same; null: it
    has no recipe.
    """
    problem: str | None
    """Why it failed; null: it did not."""


class UnreadableRun(Model):
    """A folder of a run that does not say what it is."""
    state: Literal['unreadable'] = 'unreadable'
    run: str
    project: str
    setup: str
    number: int
    order: int
    """Raised as this changes; it never goes back."""
    problem: str
    """Why, e.g. that it never started."""


type Run = Annotated[
    WaitingRun | RunningRun | EndedRun, Field(discriminator='state')]
type AnyRun = Annotated[
    WaitingRun | RunningRun | EndedRun | UnreadableRun,
    Field(discriminator='state')]


class Runs(Model):
    """The runs of a project, by setup and number."""
    order: int
    """They are as every event of up to this order told them."""
    runs: tuple[AnyRun, ...]


class StartRun(Model):
    """A setup to fit, as it is saved now, whatever changes later."""
    request_id: str
    """
    Made by the client: sent twice, it is run once. It is known as long
    as the server runs; with another request it is refused.
    """
    project: str
    setup: str


class RunStop(Model):
    """How a run is stopped."""
    pause: bool = False
    """It is to go on later: it is then paused, not stopped."""


class RunChanged(Model):
    """
    The state or the files of a run changed, or it is new; one that
    cannot be read is told if it could be before.
    """
    type: Literal['run'] = 'run'
    run: AnyRun


class RunDeleted(Model):
    """A run is gone: its name can be that of another later."""
    type: Literal['run-deleted'] = 'run-deleted'
    project: str
    run: str
    order: int


class ProgressChanged(Model):
    """A report of a fit; it does not raise the order of its run."""
    type: Literal['progress'] = 'progress'
    project: str
    run: str
    order: int
    progress: FitProgress
