"""
What a dataset of a project is, by the headers of its files, and what is
wrong with it, for a list of them.
"""

import time

import gbkfit.project
from gbkfit.tasks.prep import preparation_path
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.files.states import NO_FILES, FileStates
from gbkfit_server.model import Model, Problem
from gbkfit_server.workspace.drafts import Draft
from gbkfit_server.workspace.named_pieces import resolve_pieces
from gbkfit_server.workspace.workspace import Workspace

from .checks import Found
from .datasets import DatasetDescription, describe_dataset, named_arrays


__all__ = [
    'DatasetCheck',
    'DatasetChecks',
    'check_dataset'
]


class DatasetCheck(DatasetDescription):
    """What a dataset is, as it is saved."""
    dataset: str


class DatasetChecks(Model):
    """The datasets of a project, checked."""
    checks: tuple[DatasetCheck, ...]
    """In the order of their names, but those not checked yet."""
    nleft: int
    """How many these are: they are checked as it is asked again."""


def check_dataset(
        workspace: Workspace, project: gbkfit.project.Project, name: str
) -> Found[DatasetCheck]:
    """Check a dataset of a project, from the headers of its files."""
    since = time.time_ns()
    try:
        with input_errors():
            resolved = resolve_pieces(project, dict(datasets=[name]))
    except Invalid as e:
        problem = Problem(severity='error', path=(), message=str(e))
        return Found(
            DatasetCheck(dataset=name, problems=(problem,), files=()),
            NO_FILES, is_of_these=False)
    options = resolved.config['datasets'][0]
    described = describe_dataset(workspace, Draft(
        project=workspace.relative(project.path), content=options))
    records = map(preparation_path, named_arrays(options, project).values())
    return Found(
        DatasetCheck(
            dataset=name, problems=described.problems, files=described.files),
        resolved.files + FileStates.of(records, since),
        is_of_these=True)
