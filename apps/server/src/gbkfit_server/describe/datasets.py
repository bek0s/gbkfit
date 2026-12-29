"""
The datasets of the projects, as the library checks them: how their
files fit together, and their values.
"""

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import gbkfit.dataset
from gbkfit.config import ConfigProblem, config_leaves, paths_relative_to
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'check_dataset',
    'check_dataset_values'
]


def check_dataset(
        workspace: Workspace, project: str, options: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """
    Check how the files of a dataset of the options of a piece of a
    project (its files relative to the project) fit together, from
    their headers alone (see gbkfit.dataset.check_files): its
    problems, each at the path of its option.

    Raises
    ------
    Invalid
        If a file is out of the workspace.
    """
    return _check(workspace, project, options, gbkfit.dataset.check_files)


def check_dataset_values(
        workspace: Workspace, project: str, options: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """
    Check the values of a dataset, as check_dataset its files
    (see gbkfit.dataset.check_values).

    Raises
    ------
    Invalid
        If a file is out of the workspace.
    """
    return _check(workspace, project, options, gbkfit.dataset.check_values)


def _check(
        workspace: Workspace,
        project: str,
        options: Mapping[str, Any],
        check: Callable[[Mapping[str, Any]], Sequence[ConfigProblem]]
) -> list[dict[str, Any]]:
    """
    Return the problems that a check finds of a dataset of a project
    (see check_dataset).
    """
    folder = workspace.open_project(project).path
    for leaf in config_leaves(options, gbkfit.dataset.Dataset):
        if leaf.kind == 'file':
            workspace.path(os.path.join(project, leaf.value))
    with paths_relative_to(folder):
        problems = check(options)
    return [problem._asdict() for problem in problems]
