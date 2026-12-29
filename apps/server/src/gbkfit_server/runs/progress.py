"""
The progress of the fits: the reports that a run writes as it goes
(lines of JSON; see gbkfit.tasks.fit).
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
    """A report of a fit; null: not finite, or of no fixed length."""
    stage: str
    """What it does, e.g. 'fit', 'uncertainty' or 'bootstrap'."""
    nevals: int
    elapsed: float
    merit: str
    """What chi2 and best_chi2 are: 'chi2', or 'cost'."""
    chi2: float | None
    best_chi2: float | None
    done: int | None
    total: int | None
    unit: str | None
    """What done and total count."""
    step_models: int | None
    is_final: bool

    @classmethod
    def of(cls, report: Mapping[str, Any] | None) -> Self | None:
        """
        Return a report as it is written (None: none); None of one that
        cannot be read (e.g. of another version of gbkfit).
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
    """The last report of a fit."""
    best: dict[str, float] | None
    """The free values at the best point; null: none yet."""


class ProgressHistory(Model):
    """The reports of a fit, since it started."""
    points: tuple[ProgressPoint, ...]
    best: dict[str, float] | None
    """The free values at the best point; null: none yet."""


def read_history(filename: str) -> ProgressHistory:
    """Read the reports of a run, of their file."""
    reports = []
    with open(filename, encoding='utf-8') as file:
        for line in file:
            # The last can be half written, or cut short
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
    The file of the reports of a run, read as it grows. A run that goes
    on writes it anew.

    Parameters
    ----------
    filename : str
        The file, which need not be there yet.
    """

    def __init__(self, filename: str):
        self._filename = filename
        # Where the reports not read yet start: after the end of a line
        self._offset = 0

    def latest(self) -> dict[str, Any] | None:
        """
        Return the last report written since the last call, None without
        a new one.
        """
        try:
            with open(self._filename, 'rb') as file:
                if not self._is_at_line(file):
                    self._offset = 0
                file.seek(self._offset)
                # The last line can be half written
                lines, end, _ = file.read().rpartition(b'\n')
        except OSError:
            return None
        self._offset += len(lines) + len(end)
        # A line can be cut short, e.g. of a full disk
        with contextlib.suppress(ValueError):
            return json.loads(lines.rpartition(b'\n')[2])
        return None

    def _is_at_line(self, file: BinaryIO) -> bool:
        """
        Return whether a line starts where the reports not read yet do:
        not in a file written anew since, shorter or longer.
        """
        if self._offset == 0:
            return True
        file.seek(self._offset - 1)
        return file.read(1) == b'\n'
