"""
The comparisons of the projects of a workspace (pieces of the Studio,
see Workspace): the results of fits of one dataset side by side. What a
comparison of a dataset can compare: the runs of fits of the project
that fitted it, each with the observation that it was paired with.
"""

import dataclasses
import json
import os
import gbkfit.outputs
import gbkfit.project

from .workspace import Workspace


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
    (more than one: a joint fit), its status, and when it was made (ISO
    8601).
    """
    run: str
    setup: str
    number: int
    observation: int
    ndatasets: int
    status: str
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
        root = self._workspace.path(project)
        try:
            wanted = os.path.relpath(
                gbkfit.project.open(root).piece_file('datasets', dataset),
                root)
        except ValueError:
            return []
        found = []
        for folder, runs in _setup_runs(os.path.join(root, 'runs')):
            for number, path in runs:
                try:
                    run = gbkfit.outputs.open(path)
                    if run.task != 'fit':
                        continue
                    setup = run.filename(run.product('setup'))
                    with open(setup, encoding='utf-8') as f:
                        sources = json.load(f)
                except (ValueError, LookupError, OSError):
                    continue
                datasets = sources.get('datasets') or []
                for index, source in enumerate(datasets):
                    if source is None or os.path.normpath(source) != wanted:
                        continue
                    found.append(FittedRun(
                        os.path.relpath(path, self._workspace.root),
                        folder, number, index,
                        sum(1 for d in datasets if d is not None),
                        run.status, run.created))
        return sorted(found, key=lambda r: r.created, reverse=True)


def _setup_runs(root: str) -> list[tuple[str, list[tuple[int, str]]]]:
    """
    Return the numbered runs of each setup of the runs folder of a
    project (runs/<setup>/<n>; a setup of a folder, e.g.
    'ngc2403/warp'): by the name of the setup, each run by its number
    and its folder.
    """
    found: dict[str, list[tuple[int, str]]] = {}
    for directory, folders, _ in os.walk(root):
        for name in folders:
            if name.isdigit():
                setup = os.path.relpath(directory, root).replace(os.sep, '/')
                found.setdefault(setup, []).append(
                    (int(name), os.path.join(directory, name)))
    return [(setup, sorted(runs)) for setup, runs in sorted(found.items())]

