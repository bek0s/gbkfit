"""
What is wrong with the setups of a project, for a list of them (see
SetupChecks).
"""

import os
import threading
import time
from typing import NamedTuple

import gbkfit.project
import gbkfit.setup
from gbkfit_server.errors import message_of
from gbkfit_server.model import Model, Problem, Problems
from gbkfit_server.workspace.file_states import NO_FILES, FileStates
from gbkfit_server.workspace.named_files import named_files
from gbkfit_server.workspace.revisions import project_revision
from gbkfit_server.workspace.workspace import Workspace

from .setups import setup_problems


__all__ = [
    'SetupCheck',
    'SetupChecker',
    'SetupChecks'
]


# How long an answer checks setups that were not (s)
_SOON = 0.5


class SetupCheck(Problems):
    """Whether a setup can be fitted, as it is saved."""
    name: str
    fit_problem: str | None
    """See SetupDescription."""


class SetupChecks(Model):
    """The setups of a project, checked."""
    checks: tuple[SetupCheck, ...]
    """In the order of their names, but those not checked yet."""
    nleft: int
    """How many these are: they are checked as it is asked again."""


class _Checked(NamedTuple):
    """
    A setup, checked.

    Attributes
    ----------
    check : SetupCheck
        What was found.
    files : FileStates
        The files that it was found of, as far as they are known.
    revision : str or None
        That of the project then, of one with an error: what is missing
        for it is not among these files. None without one.
    """
    check: SetupCheck
    files: FileStates
    revision: str | None

    def is_current(self, revision: str) -> bool:
        """
        Check whether the same would be found now, of a project of a
        revision.
        """
        return self.revision in (None, revision) and self.files.are_current()


class SetupChecker:
    """
    What checks the setups of the projects of a workspace: each again
    only once it, a piece or a file that it names has changed.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace
        # One checks at a time: another that asks meanwhile has them too
        self._lock = threading.Lock()
        # Of each project (its folder), by the names of the setups
        self._checked: dict[str, dict[str, _Checked]] = {}

    def of(self, project: str) -> SetupChecks:
        """
        Return the setups of a project, checked, as many as can be soon.

        Raises
        ------
        NotFound
            If there is no such project.
        """
        opened = self._workspace.open_project(project)
        with self._lock:
            until = time.monotonic() + _SOON
            revision = project_revision(opened.path) or ''
            before = self._checked.get(opened.path, {})
            names = opened.names('setups')
            checked = {
                name: before[name] for name in names
                if name in before and before[name].is_current(revision)}
            for name in names:
                if name in checked:
                    continue
                checked[name] = _checked(opened, name, revision)
                if time.monotonic() > until:
                    break
            self._checked[opened.path] = checked
        return SetupChecks(
            checks=tuple(
                checked[name].check for name in names if name in checked),
            nleft=len(names) - len(checked))


def _checked(
        project: gbkfit.project.Project, name: str, revision: str
) -> _Checked:
    """Check a setup of a project of a revision."""
    since = time.time_ns()
    try:
        file = project.piece_file('setups', name)
    except ValueError as e:
        # Of two files
        problem = Problem(severity='error', path=(), message=message_of(e))
        return _Checked(
            SetupCheck(name=name, problems=(problem,), fit_problem=None),
            NO_FILES, revision)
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
    return _Checked(
        SetupCheck(
            name=name, problems=problems,
            fit_problem=description.fit_refusal()),
        FileStates.of(files, since),
        revision if any(
            problem.severity == 'error' for problem in problems) else None)
