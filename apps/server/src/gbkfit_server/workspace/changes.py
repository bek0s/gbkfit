"""The event that tells clients about a write in a project."""

from typing import Literal

from gbkfit_server.model import Model

from .piece_files import PieceRef


__all__ = [
    'ProjectChange',
    'ProjectChanged',
    'RenamedPiece'
]


class RenamedPiece(PieceRef):
    """A renamed piece, with its new name."""
    before: str
    """The old name."""


class ProjectChange(Model):
    """A write in a project."""
    project: str
    revision: str | None
    """The new revision of the project; null if the project is gone."""
    moved_from: str | None = None
    """
    The old path of a project that was moved. The next event says that
    the project is gone from there.
    """
    renamed: RenamedPiece | None = None
    """The piece that was renamed in the write; null if none was."""


class ProjectChanged(ProjectChange):
    """
    The event of a write in a project through the server. Changes by
    other programs, e.g. an editor, cause no event.
    """
    type: Literal['project'] = 'project'
    order: int
