"""
The comparisons of the projects of a workspace (pieces of the Studio,
see Workspace): the results of fits of one dataset side by side. What a
comparison of a dataset can compare: the runs of fits of the project
that fitted it, each with the observation that it was paired with.
"""

import dataclasses
import os

import gbkfit.outputs
import gbkfit.project

from .workspace import Workspace, run_datasets, run_sources


__all__ = [
    'Comparisons',
    'FittedRun'
]


@dataclasses.dataclass
class FittedRun:
    """
    A run of a fit of a project that fitted a dataset: its folder
    (relative to the workspace), its setup and its number, the index of
    its observation paired with the dataset, how many datasets it fitted
    (more than one: a joint fit), its status, whether it has a result
    (one stopped can have one, of its best so far), and when it was made
    (ISO 8601).
    """
    run: str
    setup: str
    number: int
    observation: int
    ndatasets: int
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

    def fitted(self, project: str, dataset: str) -> list[FittedRun]:
        """
        Return the runs of fits of a project that fitted a dataset of it
        (by name; as the sources of each run say, see gbkfit.project.
        Resolved), newest first; one for each observation paired with
        it.
        """
        try:
            target = gbkfit.project.open(self._workspace.path(project))
        except ValueError:
            return []
        found = []
        for ref in target.runs():
            try:
                run = gbkfit.outputs.open(ref.path)
            except ValueError:
                continue
            if run.task != 'fit' or (sources := run_sources(run)) is None:
                continue
            fitted = sum(1 for d in sources.datasets or [] if d is not None)
            for index, name in enumerate(run_datasets(target, sources)):
                if name == dataset:
                    found.append(FittedRun(
                        os.path.relpath(ref.path, self._workspace.root),
                        ref.setup, ref.number, index, fitted, run.state,
                        bool(run.products('fit_result')), run.created))
        return sorted(found, key=lambda r: r.created, reverse=True)
