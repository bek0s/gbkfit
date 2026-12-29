"""
What the library says of a dataset: how its files fit together, and what
is wrong with their values.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import gbkfit.dataset
from gbkfit.config import ConfigProblem, paths_relative_to
from gbkfit_server.model import Problems
from gbkfit_server.workspace.drafts import Draft
from gbkfit_server.workspace.named_pieces import piece_options
from gbkfit_server.workspace.workspace import Workspace

from .problems import problem_of


__all__ = [
    'dataset_problems',
    'dataset_value_problems'
]


def dataset_problems(workspace: Workspace, draft: Draft) -> Problems:
    """
    Return the problems of the files of a dataset, from their headers
    alone (see gbkfit.dataset.check_files).
    """
    return _problems(workspace, draft, gbkfit.dataset.check_files)


def dataset_value_problems(workspace: Workspace, draft: Draft) -> Problems:
    """
    Return the problems of the values of a dataset whose files have none
    (see gbkfit.dataset.check_values).
    """
    return _problems(workspace, draft, gbkfit.dataset.check_values)


def _problems(
        workspace: Workspace, draft: Draft,
        check: Callable[[Mapping[str, Any]], Sequence[ConfigProblem]]
) -> Problems:
    """Return the problems that a check finds in a dataset."""
    project = workspace.open_project(draft.project)
    options = piece_options(project, 'datasets', draft.content)
    with paths_relative_to(project.path):
        problems = check(options)
    return Problems(problems=tuple(map(problem_of, problems)))
