"""The event of a write in a project."""

from typing import Literal

from gbkfit_server.model import Model

from .piece_files import PieceRef


__all__ = [
    'ProjectChanged',
    'RenamedPiece'
]


class RenamedPiece(PieceRef):
    """A piece (or a setup) that was renamed: by its name now."""
    before: str
    """Its name before."""


class ProjectChanged(Model):
    """
    The event of a write in a project through the server; what is
    changed there by others (e.g. an editor) is not followed.
    """
    type: Literal['project'] = 'project'
    project: str
    revision: str | None
    """That of the project now; null if it is no longer there."""
    moved_from: str | None = None
    """Its path before, if it was moved; that one is told of next."""
    renamed: RenamedPiece | None = None
    """The piece that was renamed there; null: none was."""
