"""
What is found of each piece of a kind of a project, for a list of them
(see Checker): kept as long as what it was found of stays as it was.
"""

import dataclasses
import threading
import time
from collections.abc import Callable, Sequence

import gbkfit.project
from gbkfit_server.files.states import FileStates
from gbkfit_server.workspace.revisions import project_revision
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'Checker',
    'Found'
]


@dataclasses.dataclass(frozen=True)
class Found[Check]:
    """
    What was found of a piece.

    Attributes
    ----------
    check : Check
        What was found.
    files : FileStates
        The files that it was found of, as far as they are known.
    is_of_these : bool
        Whether nothing else can change it. Of a piece with an error it
        is not known: what is missing for it is not among its files.
    """
    check: Check
    files: FileStates
    is_of_these: bool


@dataclasses.dataclass(frozen=True)
class _Kept[Check]:
    """What was found of a piece, of a project of a revision."""
    found: Found[Check]
    revision: str

    def is_current(self, revision: str) -> bool:
        """
        Check whether the same would be found now, of the project of a
        revision.
        """
        return (self.found.is_of_these or self.revision == revision) \
            and self.found.files.are_current()


class Checker[Check]:
    """
    What checks the pieces of a folder (or the setups) of the projects
    of a workspace: each again only once it, a piece or a file that it
    names has changed.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    folder : str
        The folder of the pieces in their project (e.g. 'setups').
    check : Callable
        What checks one, given its project and its name.
    seconds : float
        How long an answer checks pieces that were not (see of).
    """

    def __init__(
            self, workspace: Workspace, folder: str,
            check: Callable[[gbkfit.project.Project, str], Found[Check]],
            seconds: float
    ):
        self._workspace = workspace
        self._folder = folder
        self._check = check
        self._seconds = seconds
        # One checks at a time: another that asks meanwhile has them too
        self._lock = threading.Lock()
        # Of each project (its folder), by the names of the pieces
        self._kept: dict[str, dict[str, _Kept[Check]]] = {}

    def one(self, project: gbkfit.project.Project, name: str) -> Check:
        """Check a piece of a project."""
        with self._lock:
            revision = project_revision(project.path) or ''
            kept = self._kept.setdefault(project.path, {})
            if name not in kept or not kept[name].is_current(revision):
                kept[name] = _Kept(self._check(project, name), revision)
            return kept[name].found.check

    def of(
            self, project: str, first: Sequence[str] = ()
    ) -> tuple[tuple[Check, ...], int]:
        """
        Check the pieces of a project, as many as can be soon.

        Parameters
        ----------
        project : str
            The project.
        first : Sequence of str, optional
            The names of those to check first, in that order (e.g. that
            are on the screen), if the project has them.

        Returns
        -------
        tuple
            What was found, in the order of their names, but of those
            not checked yet; and how many these are.

        Raises
        ------
        NotFound
            If there is no such project.
        """
        opened = self._workspace.open_project(project)
        with self._lock:
            until = time.monotonic() + self._seconds
            revision = project_revision(opened.path) or ''
            before = self._kept.get(opened.path, {})
            names = opened.names(self._folder)
            kept = {
                name: before[name] for name in names
                if name in before and before[name].is_current(revision)}
            left = {name: None for name in names if name not in kept}
            wanted = [name for name in first if name in left]
            for name in dict.fromkeys([*wanted, *left]):
                kept[name] = _Kept(self._check(opened, name), revision)
                if time.monotonic() > until:
                    break
            self._kept[opened.path] = kept
        return (
            tuple(kept[name].found.check for name in names if name in kept),
            len(names) - len(kept))
