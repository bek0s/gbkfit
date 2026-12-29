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


# A piece of a project by its name, or the options of one
type PieceOrOptions = str | Options


class Draft(Model):
    """A piece of a project, by its options."""
    project: str
    content: Options


class GalaxyDraft(Model):
    """A galaxy of a project."""
    project: str
    content: PieceOrOptions
    values: Options = {}
    """Those of its parameters; the defaults for the others."""


class ObservationDraft(Model):
    """An observation of a project."""
    project: str
    content: PieceOrOptions
    dataset: PieceOrOptions | None = None
    """
    What gives it the sampling that it takes from data; null: nothing.
    """


class SetupDraft(Model):
    """A setup of a project."""
    project: str
    name: str
    """Its place among the setups, whether it is saved or not."""
    content: Options | None = None
    """null: as it is saved."""
