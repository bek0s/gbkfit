"""
The comparisons of a project. A comparison is a piece of the Studio (see
STUDIO_PIECES) that shows the results of fits side by side.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gbkfit.outputs
import gbkfit.project
from gbkfit.config import config_text
from gbkfit_server.files.text import read_yaml_quietly, write_text

from .piece_files import studio_pieces_of
from .run_folders import run_datasets, run_sources


__all__ = [
    'comparison_links',
    'replace_runs'
]


def comparison_links(
        project: gbkfit.project.Project) -> list[gbkfit.project.Link]:
    """
    Return the links from the comparisons of a project to datasets.

    A comparison is linked to each dataset of the project that one of
    its runs has fitted (see gbkfit.project.Project.links). A comparison
    whose file cannot be read has no links.
    """
    datasets = set(project.names('datasets'))
    found: dict[gbkfit.project.Link, None] = {}
    for name, path in studio_pieces_of(project.path, 'comparisons'):
        for run in _compared_runs(read_yaml_quietly(path)):
            for dataset in _fitted_datasets(project, run):
                if dataset in datasets:
                    found[gbkfit.project.Link(
                        gbkfit.project.PieceRef('comparisons', name),
                        gbkfit.project.PieceRef('datasets', dataset))] = None
    return list(found)


def _compared_runs(comparison: Any) -> list[str]:
    """
    Return the runs that a comparison names, as folders relative to the
    project (see STUDIO_PIECES).
    """
    runs = comparison.get('runs') if isinstance(comparison, dict) else None
    if not isinstance(runs, list):
        return []
    return [run for run in runs if isinstance(run, str)]


def _fitted_datasets(
        project: gbkfit.project.Project, relative: str
) -> list[str | None]:
    """
    Return the names of the datasets that a run has fitted (see
    run_datasets). The list is empty if the run cannot be read.

    Parameters
    ----------
    project : Project
        The project of the run.
    relative : str
        The folder of the run, relative to the project.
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
    Replace runs in the comparisons that name them.

    Parameters
    ----------
    project : Project
        The project of the runs.
    replaced : Mapping
        The new run for each old one, or None for a deleted run, which
        is removed from the comparisons.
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
