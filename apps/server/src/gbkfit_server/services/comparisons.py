"""
The comparisons of the projects of a workspace (pieces of the Studio,
see Workspace): the results of fits side by side. What they can compare:
the runs of the fits of a project, each with the datasets that it
fitted.
"""

import dataclasses
import os

import gbkfit.outputs

from .runs import run_status
from .workspace import Workspace, run_datasets, run_sources


__all__ = [
    'Comparisons',
    'FittedDataset',
    'FittedRun'
]


@dataclasses.dataclass
class FittedDataset:
    """
    A dataset that a run of a fit fitted: the index of its observation,
    and its name (None: it is in place, in the setup).
    """
    observation: int
    name: str | None


@dataclasses.dataclass
class FittedRun:
    """
    A run of a fit of a project: its folder (relative to the workspace),
    its setup and its number, the datasets that it fitted (several: a
    joint fit), its status (see runs.run_status), whether it has a
    result (one stopped can have one, of its best so far), and when it
    was made (ISO 8601).
    """
    run: str
    setup: str
    number: int
    datasets: list[FittedDataset]
    status: str
    has_result: bool
    created: str


class Comparisons:
    """
    The comparisons of the projects of a workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def fitted(self, project: str) -> list[FittedRun]:
        """
        Return the runs of the fits of a project, newest first, each
        with the datasets that it fitted (as its sources say, see
        gbkfit.project.Sources).

        Raises
        ------
        NotFound
            If the project does not exist.
        """
        target = self._workspace.open_project(project)
        found = []
        for ref in target.runs():
            try:
                run = gbkfit.outputs.open(ref.path)
            except ValueError:
                continue
            if run.task != 'fit' or (sources := run_sources(run)) is None:
                continue
            datasets = [
                FittedDataset(index, name)
                for index, (source, name) in enumerate(zip(
                    sources.datasets or [], run_datasets(target, sources),
                    strict=True))
                if source is not None]
            found.append(FittedRun(
                os.path.relpath(ref.path, self._workspace.root), ref.setup,
                ref.number, datasets, run_status(run),
                bool(run.products('fit_result')), run.created))
        return sorted(found, key=lambda r: r.created, reverse=True)
