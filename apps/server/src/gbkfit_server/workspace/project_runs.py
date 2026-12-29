"""How a run of a project is deleted, with what names it."""

import gbkfit.project
from gbkfit_server.errors import NotFound

from .comparisons import replace_runs
from .run_folders import delete_runs
from .workspace import Workspace


__all__ = [
    'delete_run'
]


def delete_run(workspace: Workspace, relative: str) -> None:
    """
    Delete a run of a project by its folder, with all its files; the
    comparisons that name it lose it.

    Raises
    ------
    NotFound
        If the folder is not that of a run of a project.
    InUse
        If the run has not ended.
    Invalid
        If the folder has files but no manifest of a run
        (see delete_runs).
    """
    with workspace.writing(relative):
        path = workspace.path(relative)
        try:
            project = gbkfit.project.find(path)
        except ValueError as e:
            raise NotFound(str(e)) from e
        runs = [] if project is None \
            else [run for run in project.runs() if run.path == path]
        if project is None or not runs:
            raise NotFound(f"no run '{relative}'")
        delete_runs(runs)
        replace_runs(project, dict.fromkeys(runs))
