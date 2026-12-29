"""The runs of a project (see gbkfit.outputs): described and deleted."""

from typing import Any

from pydantic import BaseModel

import gbkfit.project
from gbkfit_server.errors import NotFound

from .comparisons import replace_runs
from .run_folders import delete_runs, run_datasets, run_sources, run_status
from .workspace import Workspace


__all__ = [
    'RunInfo',
    'delete_run',
    'describe_run'
]


class RunInfo(BaseModel):
    """
    A run: its manifest (see gbkfit.outputs), and if it is a run of a
    setup of a project, the dataset of each observation it fitted, by
    name (None: an observation without data, or with data in place). The
    status of an interrupted run that was paused, which is to go on, is
    'paused'.
    """
    path: str
    task: str
    options: dict[str, Any]
    status: str
    gbkfit_version: str
    created: str
    updated: str
    products: list[dict[str, Any]]
    datasets: list[str | None] = []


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


def describe_run(workspace: Workspace, relative: str) -> dict[str, Any]:
    """
    Return a run: its manifest, and the datasets it fitted
    (see run_datasets), if it is a run of a project.

    Raises
    ------
    NotFound
        If the folder is not a run.
    """
    run = workspace.open_run(relative)
    sources = run_sources(run)
    try:
        project = gbkfit.project.find(run.path)
    except ValueError:
        # The marker of its project cannot be read
        project = None
    return dict(
        path=workspace.relative(run.path), task=run.task, options=run.options,
        status=run_status(run), gbkfit_version=run.gbkfit_version,
        created=run.created, updated=run.updated,
        products=[p.dump() for p in run.products()],
        datasets=[] if project is None or sources is None
        else run_datasets(project, sources))
