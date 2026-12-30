"""The deletion of runs, and of their names in the comparisons."""

from collections.abc import Sequence

import gbkfit.project
from gbkfit_server.errors import NotFound

from .comparisons import replace_runs
from .names import run_name_of
from .run_folders import delete_runs
from .workspace import Workspace


__all__ = [
    'delete_project_runs',
    'delete_run'
]


def delete_project_runs(
        project: gbkfit.project.Project,
        runs: Sequence[gbkfit.project.RunRef]
) -> None:
    """
    Delete runs of a project with all their files, and remove them from
    the comparisons. If one run cannot be deleted, none is.

    Raises
    ------
    WrongState
        If a run cannot be deleted (see delete_runs).
    """
    delete_runs(runs)
    replace_runs(project, dict.fromkeys(runs))


def delete_run(workspace: Workspace, relative: str) -> None:
    """
    Delete the run in a folder (see delete_project_runs).

    Raises
    ------
    NotFound
        If the folder is not a run of a project.
    WrongState
        If the folder has files, but no manifest of a run (see
        delete_runs).
    """
    with workspace.writing(relative):
        path = workspace.path(relative)
        project = workspace.project_of(path)
        runs = [] if project is None \
            else [run for run in project.runs() if run.path == path]
        if project is None or not runs:
            raise NotFound(f"{run_name_of(relative)} does not exist")
        delete_project_runs(project, runs)
