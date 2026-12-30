"""The checks of the setups of a project, for a list of them."""

import os
import time

import gbkfit.project
import gbkfit.setup
from gbkfit_server.errors import message_of
from gbkfit_server.files.states import NO_FILES, FileStates
from gbkfit_server.model import Model, Problem, Problems
from gbkfit_server.workspace.named_files import named_files

from .checks import Found
from .setups import setup_problems


__all__ = [
    'SetupCheck',
    'SetupChecks',
    'check_setup'
]


class SetupCheck(Problems):
    """
    Whether a fit of a setup can start, with the setup as it is saved.
    """
    setup: str
    fit_problem: str | None
    """See SetupDescription."""


class SetupChecks(Model):
    """The checks of the setups of a project."""
    checks: tuple[SetupCheck, ...]
    """
    The checks, sorted by the names of the setups. Setups that are not
    checked yet are missing.
    """
    nleft: int
    """
    The number of setups that are not checked yet. Repeat the request to
    get their checks.
    """


def check_setup(
        project: gbkfit.project.Project, name: str) -> Found[SetupCheck]:
    """Check a setup of a project."""
    since = time.time_ns()
    try:
        file = project.piece_file('setups', name)
    except ValueError as e:
        # Two files have the name of the setup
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
