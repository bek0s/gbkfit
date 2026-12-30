"""
The runs of fits as clients see them. A run has exactly one state from
the moment that a client asks for it (see KnownRuns).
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
    observation_index: int
    """The index of the observation of the dataset, from 0."""
    name: str | None
    """
    The name of the piece; null if the setup has the options of the
    dataset itself.
    """


class FitWarning(Model):
    """A warning about the result of a fit that ended."""
    kind: str
    """
    The kind of the warning, e.g. 'not_converged'. Other kinds can be
    added: show the message of a kind that you do not know.
    """
    message: str
    elements: tuple[str, ...]
    """The names of the elements that the warning is about."""


class RunStatistics(Model):
    """
    The statistics of the best solution. A statistic is null if it is
    not defined.
    """
    reduced_chi2: float | None
    bic: float | None
    npoints: int
    """The number of data points."""


class RunBase(Model):
    """The fields of every run that can be read."""
    id: str
    """The path of the folder of the run, in the workspace."""
    project: str
    setup: str
    number: int
    """The number of the run among the runs of the setup, from 1."""
    created: Time
    """
    When the run started. Before the start, when the run was asked for.
    """
    order: int
    """
    A number that grows each time the state or the files of the run
    change. Of two answers about a run, the one with the higher order is
    newer.
    """


class WaitingRun(RunBase):
    """
    A run that waits for its turn, or whose process is starting. It
    fits the setup as the setup was when the run was asked for.
    """
    state: Literal['queued', 'starting']


class RunningRun(RunBase):
    """
    A run whose process is fitting. A run that was asked to stop is
    'stopping' until the process ends.
    """
    state: Literal['running', 'stopping']
    progress: FitProgress | None
    """The last report of the fit; null before the first report."""
    can_resume: bool
    """Whether the run could be resumed if it were stopped now."""


class EndedRun(RunBase):
    """A run that ended, with its fit complete or not."""
    state: Literal['paused', 'stopped', 'complete', 'failed']
    updated: Time
    """When the run last wrote its manifest, usually as it ended."""
    datasets: tuple[FittedDataset, ...]
    fitter: str | None
    """The type of the fitter; null if the run has no result."""
    statistics: RunStatistics | None
    """null if the run has no result."""
    warnings: tuple[FitWarning, ...]
    """The warnings about the result, the worst first."""
    can_resume: bool
    """Whether the run can be resumed."""
    has_posterior: bool
    """Whether the run has samples of a posterior."""
    data_revision: str | None
    """
    The revision of the sections `datasets` and `likelihoods` of the
    recipe. The chi-squares of two runs can be compared only if the
    revisions are the same. null if the recipe cannot be read.
    """
    problem: str | None
    """Why the run failed; null if it did not fail."""


class UnreadableRun(Model):
    """A folder of a run whose files do not tell its state."""
    state: Literal['unreadable'] = 'unreadable'
    id: str
    project: str
    setup: str
    number: int
    order: int
    """See the order of the other runs."""
    problem: str
    """Why the state is unknown, e.g. because the fit never started."""


type Run = Annotated[
    WaitingRun | RunningRun | EndedRun, Field(discriminator='state')]
type AnyRun = Annotated[
    WaitingRun | RunningRun | EndedRun | UnreadableRun,
    Field(discriminator='state')]


class Runs(Model):
    """The runs of a project, sorted by setup and number."""
    order: int
    """
    The order of the last event that the list takes into account. An
    event with a higher order is newer than the list.
    """
    runs: tuple[AnyRun, ...]


class StartRun(Model):
    """
    A request to fit a setup. The run uses the setup and its pieces as
    they are saved now, even if they change before the run starts.
    """
    request_id: str
    """
    An id that the client makes. If the same request arrives twice, only
    one run starts. A different request with the same id is refused. The
    server forgets the ids when it ends.
    """
    project: str
    setup: str


class RunStop(Model):
    """How to stop a run."""
    is_pause: bool = False
    """
    Whether the run is to be resumed later. Its state is then 'paused',
    not 'stopped'.
    """


class RunChanged(Model):
    """
    A run is new, or its state or its files changed. An unreadable run
    is told only if the server could read the run before.
    """
    type: Literal['run'] = 'run'
    run: AnyRun


class RunDeleted(Model):
    """A run was deleted. A later run can get the same id."""
    type: Literal['run-deleted'] = 'run-deleted'
    project: str
    run_id: str
    order: int


class ProgressChanged(Model):
    """
    A fit reported its progress. The order is that of the event: a
    report does not change the order of the run.
    """
    type: Literal['progress'] = 'progress'
    project: str
    run_id: str
    order: int
    progress: FitProgress
