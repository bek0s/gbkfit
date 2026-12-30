"""
The comparisons of the projects of a workspace (pieces of the Studio,
see STUDIO_PIECES): the results of fits side by side.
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
    Return the links of the comparisons of a project
    (see gbkfit.project.Project.links): each with the datasets of the
    project that its runs fitted, once each. A file that cannot be read
    has none.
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
