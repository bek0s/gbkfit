"""
The checks of all pieces of a folder of a project, for a list of them
(see Checker). A check is kept until a file changes that it depends on.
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
    The result of a check of a piece.

    Attributes
    ----------
    check : Check
        The check.
    files : FileStates
        The files that the check depends on, as far as they are known.
    is_of_these : bool
        Whether the check depends on these files only. It is false for a
        piece with an error, because the file that solves the error can
        be one that is missing now.
    """
    check: Check
    files: FileStates
    is_of_these: bool


@dataclasses.dataclass(frozen=True)
class _Kept[Check]:
    """
    The result of a check of a piece, and the revision of the project at
    that time.
    """
    found: Found[Check]
    revision: str

    def is_current(self, revision: str) -> bool:
        """
        Check whether the result still holds, for a project that now has
        the given revision.
        """
        return (self.found.is_of_these or self.revision == revision) \
            and self.found.files.are_current()


class Checker[Check]:
    """
    Checks the pieces of a folder of the projects of a workspace. A
    piece is checked again only if it has changed, or a piece or a file
    that it names.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    folder : str
        The folder of the pieces in a project, e.g. 'setups'.
    check : Callable
        The function that checks a piece, given its project and its
        name.
    seconds : float
        The time after which an answer starts no more checks (see of).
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
        # Only one request checks at a time. Another request waits, and
        # then finds the checks of the first.
        self._lock = threading.Lock()
        # By the folder of the project, then by the name of the piece
        self._kept: dict[str, dict[str, _Kept[Check]]] = {}

    def one(self, project: gbkfit.project.Project, name: str) -> Check:
        """Return the check of a piece of a project."""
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
        Return the checks of the pieces of a project. The pieces that
        have no check yet are checked until the time is up. At least one
        is checked.

        Parameters
        ----------
        project : str
            The path of the project.
        first : Sequence of str, optional
            The names of the pieces to check first, in this order, e.g.
            those on the screen. Names that the project does not have
            are ignored.

        Returns
        -------
        tuple
            The checks, sorted by the names of the pieces.
        int
            The number of pieces that are not checked yet.

        Raises
        ------
        NotFound
            If the project does not exist.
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
