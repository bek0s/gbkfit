"""What is wrong with a setup of a project, for a list of them."""

import os
import time

import gbkfit.project
import gbkfit.setup
from gbkfit_server.errors import message_of
from gbkfit_server.model import Model, Problem, Problems
from gbkfit_server.workspace.file_states import NO_FILES, FileStates
from gbkfit_server.workspace.named_files import named_files

from .checks import Found
from .setups import setup_problems


__all__ = [
    'SetupCheck',
    'SetupChecks',
    'check_setup'
]


class SetupCheck(Problems):
    """Whether a setup can be fitted, as it is saved."""
    setup: str
    fit_problem: str | None
    """See SetupDescription."""


class SetupChecks(Model):
    """The setups of a project, checked."""
    checks: tuple[SetupCheck, ...]
    """In the order of their names, but those not checked yet."""
    nleft: int
    """How many these are: they are checked as it is asked again."""


def check_setup(
        project: gbkfit.project.Project, name: str) -> Found[SetupCheck]:
    """Check a setup of a project."""
    since = time.time_ns()
    try:
        file = project.piece_file('setups', name)
    except ValueError as e:
        # Of two files
        problem = Problem(severity='error', path=(), message=message_of(e))
        return Found(
            SetupCheck(setup=name, problems=(problem,), fit_problem=None),
            NO_FILES, is_of_these=False)
    description = gbkfit.setup.describe(file)
    problems = setup_problems(description)
    files = []
    if description.sources is not None:
        files += [
            os.path.join(project.path, source)
            for source in description.sources.files()]
    if description.config is not None:
        files += [
            named.path
            for named in named_files(description.config, project.path)]
    return Found(
        SetupCheck(
            setup=name, problems=problems,
            fit_problem=description.fit_refusal()),
        FileStates.of(files, since),
        is_of_these=not any(
            problem.severity == 'error' for problem in problems))
