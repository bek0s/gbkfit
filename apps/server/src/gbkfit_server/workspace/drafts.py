"""
Pieces of a project as a client has them: saved, by name, or as they are
edited, by their options.
"""

from gbkfit_server.model import Model, Options


__all__ = [
    'Draft',
    'GalaxyDraft',
    'ObservationDraft',
    'PieceOrOptions',
    'SetupDraft'
]


# A piece of a project, by its name or by its options
type PieceOrOptions = str | Options


class Draft(Model):
    """A piece of a project."""
    project: str
    content: PieceOrOptions


class GalaxyDraft(Draft):
    """A galaxy of a project."""
    values: Options = {}
    """
    Those of its parameters. The others have those that it is saved
    with, if it is asked for by its name, or else their defaults.
    """


class ObservationDraft(Draft):
    """An observation of a project."""
    dataset: PieceOrOptions | None = None
    """
    What gives it the sampling that it takes from data; null: nothing.
    """


class SetupDraft(Model):
    """A setup of a project."""
    project: str
    setup: str
    """Its name, whether it is saved or not."""
    content: Options | None = None
    """null: as it is saved."""
