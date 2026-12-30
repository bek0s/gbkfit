"""
The progress of fits. A fit writes reports of its progress to a file of
the run, one line of JSON for each report (see gbkfit.tasks.fit).
"""

import contextlib
import json
from collections.abc import Mapping
from typing import Any, BinaryIO, Self

from pydantic import ValidationError

from gbkfit_server.model import Model


__all__ = [
    'FitProgress',
    'ProgressHistory',
    'ProgressPoint',
    'ReportFile',
    'read_history'
]


class ProgressPoint(Model):
    """A report of the progress of a fit."""
    stage: str
    """The stage, e.g. 'fit', 'uncertainty' or 'bootstrap'."""
    nevals: int
    """The number of evaluations of the model so far."""
    elapsed: float
    """The time since the fit started, in seconds."""
    merit: str
    """
    The quantity in `chi2` and `best_chi2`: 'chi2', or 'cost' if the
    fitter minimises something else.
    """
    chi2: float | None
    """The value of the last evaluation; null if it is not finite."""
    best_chi2: float | None
    """The lowest value so far; null if it is not finite."""
    done: int | None
    """
    How far the fitter is, of `total`; null if the fitter does not know
    in advance how long it takes.
    """
    total: int | None
    unit: str | None
    """What `done` and `total` count, e.g. 'steps'."""
    step_models: int | None
    """
    The number of models that each step of the fitter evaluates; null if
    the fitter does not work in steps.
    """
    is_final: bool
    """Whether this is the last report of the fit."""

    @classmethod
    def of(cls, report: Mapping[str, Any] | None) -> Self | None:
        """
        Return a report as the fit wrote it. Return None without a
        report, or if the report cannot be read (e.g. if another version
        of GBKFIT wrote it).
        """
        if report is None:
            return None
        try:
            return cls.model_validate(
                {name: report.get(name) for name in cls.model_fields}
                | dict(is_final=report.get('final')))
        except ValidationError:
            return None


class FitProgress(ProgressPoint):
    """The last report of the progress of a fit."""
    best: dict[str, float] | None
    """
    The values of the free elements at the best point so far, by the
    name of the element; null if there is no such point yet.
    """


class ProgressHistory(Model):
    """All the reports of the progress of a fit."""
    points: tuple[ProgressPoint, ...]
    """The reports, the oldest first."""
    best: dict[str, float] | None
    """The values at the best point so far (see `FitProgress`)."""


def read_history(filename: str) -> ProgressHistory:
    """Return the reports in the file of a run."""
    reports = []
    with open(filename, encoding='utf-8') as file:
        for line in file:
            # The last line can be incomplete
            with contextlib.suppress(ValueError):
                reports.append(json.loads(line))
    last = FitProgress.of(reports[-1]) if reports else None
    return ProgressHistory(
        points=tuple(
            point for report in reports
            if (point := ProgressPoint.of(report)) is not None),
        best=None if last is None else last.best)


class ReportFile:
    """
    The file of the reports of a run, read while it grows. A run that is
    resumed starts the file again from the beginning.

    Parameters
    ----------
    filename : str
        The name of the file, which need not exist yet.
    """

    def __init__(self, filename: str):
        self._filename = filename
        # Where the first report starts that was not read yet
        self._offset = 0

    def latest(self) -> dict[str, Any] | None:
        """
        Return the last report that was written since the last call.
        Return None if there is no new report.
        """
        try:
            with open(self._filename, 'rb') as file:
                if not self._is_at_line(file):
                    self._offset = 0
                file.seek(self._offset)
                # The last line can be incomplete
                lines, end, _ = file.read().rpartition(b'\n')
        except OSError:
            return None
        self._offset += len(lines) + len(end)
        # A line can be cut short, e.g. if the disk was full
        with contextlib.suppress(ValueError):
            return json.loads(lines.rpartition(b'\n')[2])
        return None

    def _is_at_line(self, file: BinaryIO) -> bool:
        """
        Return whether a line starts at the offset. If not, the run
        started the file again since the last call.
        """
        if self._offset == 0:
            return True
        file.seek(self._offset - 1)
        return file.read(1) == b'\n'
