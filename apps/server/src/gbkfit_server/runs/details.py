"""All that there is to see of a run: what its files say of it."""

import contextlib
from collections.abc import Generator

import numpy as np

import gbkfit.outputs
from gbkfit_server.errors import NotFound, input_errors
from gbkfit_server.workspace.workspace import Workspace

from .known import KnownRuns
from .logs import Log, read_log
from .posteriors import Posterior, read_posterior
from .progress import ProgressHistory, read_history
from .results import read_result


__all__ = [
    'Details'
]


class Details:
    """
    What the files of the runs of a workspace say, for whoever looks at
    one.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    runs : KnownRuns
        What is known of the runs.
    """

    def __init__(self, workspace: Workspace, runs: KnownRuns):
        self._workspace = workspace
        self._runs = runs

    def progress(self, run: str) -> ProgressHistory:
        """Return the reports of a run, since it started."""
        files = self._open(run)
        if files is None or not files.products('progress'):
            return ProgressHistory(points=(), best=None)
        with self._reading():
            return read_history(files.filename(files.product('progress')))

    def log(self, run: str, after: int) -> Log:
        """Return the log of a run (see read_log)."""
        files = self._open(run)
        if files is None or not files.products('log'):
            return Log(lines=(), end=after)
        with self._reading():
            return read_log(
                files.filename(files.product('log')), after,
                files.state == 'running')

    def posterior(self, run: str) -> tuple[Posterior, np.ndarray]:
        """Return the samples of the posterior of a run."""
        files = self._open(run)
        if files is not None and files.products('posterior'):
            with self._reading():
                if (result := read_result(files)) is not None:
                    return read_posterior(
                        files, tuple(result['solutions'][0]['free']))
        raise NotFound(f"the run '{run}' has no posterior")

    @contextlib.contextmanager
    def _reading(self) -> Generator[None]:
        """
        In the block, read the files of a run: one that is gone is not
        found, by its name in the workspace.
        """
        with input_errors():
            try:
                yield
            except FileNotFoundError as e:
                raise NotFound(
                    f"no file '{self._workspace.relative(e.filename)}'"
                ) from e

    def _open(self, run: str) -> gbkfit.outputs.Run | None:
        """
        Open a run; None if it has written nothing yet, or failed before
        it did.
        """
        if self._runs.is_unwritten(run):
            return None
        return self._workspace.open_run(run)
