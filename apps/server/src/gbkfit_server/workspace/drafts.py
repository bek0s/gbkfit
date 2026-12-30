"""
Pieces of a project as clients give them to the server: by the name of a
saved piece, or as the options of a piece that is being edited.
"""

from gbkfit_server.model import Model, Options


__all__ = [
    'Draft',
    'GalaxyDraft',
    'ObservationDraft',
    'PieceOrOptions',
    'SetupDraft'
]


# The name of a saved piece of a project, or the options of a piece
type PieceOrOptions = str | Options


class Draft(Model):
    """A piece of a project."""
    project: str
    content: PieceOrOptions


class GalaxyDraft(Draft):
    """A galaxy of a project."""
    values: Options = {}
    """
    The values of the parameters. For a saved galaxy, parameters without
    a value here have their saved value, or else their default.
    """


class ObservationDraft(Draft):
    """An observation of a project."""
    dataset: PieceOrOptions | None = None
    """
    The dataset that gives the observation its sampling; null if no
    dataset does.
    """


class SetupDraft(Model):
    """A setup of a project."""
    project: str
    setup: str
    """The name of the setup, which need not be saved yet."""
    content: Options | None = None
    """The options of the setup; null for those that are saved."""
