"""
The comparisons of the projects of a workspace (pieces of the Studio,
see STUDIO_PIECES): the results of fits side by side. What they can
compare: the runs of the fits of a project, each with the datasets that
it fitted.
"""

import dataclasses
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

import gbkfit.outputs
import gbkfit.project
from gbkfit.config import config_text

from .piece_files import studio_pieces_of
from .run_folders import run_datasets, run_sources, run_status
from .text_files import read_yaml_quietly, write_text
from .workspace import Workspace


__all__ = [
    'Comparisons',
    'FittedDataset',
    'FittedDatasetInfo',
    'FittedRun',
    'FittedRunInfo',
    'comparison_links',
    'replace_runs'
]


class FittedDatasetInfo(BaseModel):
    """
    A dataset that a run fitted: the index of its observation, and its
    name (null: it is in place, in the setup).
    """
    observation: int
    name: str | None


class FittedRunInfo(BaseModel):
    """
    A run of a fit (see Comparisons.fitted): its folder (relative to the
    workspace), its setup and number, the datasets that it fitted, its
    status (see RunInfo), whether it has a result, and when it was made.
    """
    run: str
    setup: str
    number: int
    datasets: list[FittedDatasetInfo]
    status: str
    has_result: bool
    created: str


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
    joint fit), its status (see run_status), whether it has a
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


def comparison_links(
        project: gbkfit.project.Project
) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    """
    Return the links of the comparisons of a project
    (see gbkfit.project.Project.links): each with the datasets of the
    project that its runs fitted, once each. A file that cannot be read
    has none.
    """
    datasets = set(project.names('datasets'))
    found: dict[tuple[tuple[str, str], tuple[str, str]], None] = {}
    for name, path in studio_pieces_of(project.path, 'comparisons'):
        for run in _compared_runs(read_yaml_quietly(path)):
            for dataset in _fitted_datasets(project, run):
                if dataset in datasets:
                    found[('comparisons', name), ('datasets', dataset)] = None
    return list(found)


def _compared_runs(comparison: Any) -> list[str]:
    """
    Return the runs that a comparison of the given options compares, by
    their folders relative to the project (see STUDIO_PIECES).
    """
    runs = comparison.get('runs') if isinstance(comparison, dict) else None
    if not isinstance(runs, list):
        return []
    return [run for run in runs if isinstance(run, str)]


def _fitted_datasets(
        project: gbkfit.project.Project, relative: str
) -> list[str | None]:
    """
    Return the datasets that a run of a project fitted, by its folder
    relative to it (see run_datasets); none of one that cannot be read.
    """
    try:
        run = gbkfit.outputs.open(os.path.join(project.path, relative))
    except ValueError:
        return []
    sources = run_sources(run)
    return [] if sources is None else run_datasets(project, sources)


def replace_runs(
        project: gbkfit.project.Project,
        replaced: Mapping[
            gbkfit.project.RunRef, gbkfit.project.RunRef | None]
) -> None:
    """
    Replace runs of a project in the comparisons that name them (see
    STUDIO_PIECES): each with that it moved to, or with none if it is
    deleted.
    """
    def named(run: gbkfit.project.RunRef) -> str:
        return Path(os.path.relpath(run.path, project.path)).as_posix()

    names = {
        named(old): None if new is None else named(new)
        for old, new in replaced.items()}
    for _, path in studio_pieces_of(project.path, 'comparisons'):
        content = read_yaml_quietly(path)
        runs = _compared_runs(content)
        if names.keys().isdisjoint(runs):
            continue
        now = [names.get(run, run) for run in runs]
        content = content | dict(runs=[run for run in now if run is not None])
        write_text(path, config_text(content))
