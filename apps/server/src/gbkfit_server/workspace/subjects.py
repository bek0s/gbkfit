"""
What a model is evaluated of (see Subject): a galaxy, alone or through
an observation, a setup, or a run at its best fit.
"""

from typing import Annotated, Literal

from pydantic import Field

from gbkfit_server.model import Model, Point

from .drafts import GalaxyDraft, PieceOrOptions, SetupDraft


__all__ = [
    'GalaxyAlone',
    'GalaxyModel',
    'GalaxyThrough',
    'GalaxyView',
    'RunModel',
    'SetupModel',
    'Subject'
]


# The side that a galaxy is seen from
type GalaxyView = Literal['sky', 'face-on', 'edge-on']


class GalaxyModel(GalaxyDraft):
    """A galaxy to evaluate."""
    title: str | None = None
    """What it is called while it is evaluated, if that takes long."""

    @property
    def full_title(self) -> str:
        """What people call it, e.g. 'galaxy ngc2403'."""
        return f"galaxy {self.title}" if self.title else "a galaxy"


class GalaxyAlone(GalaxyModel):
    """The ideal cube of the lines of a galaxy, about it."""
    kind: Literal['galaxy'] = 'galaxy'
    view: GalaxyView = 'sky'
    size: int = Field(160, ge=16, le=512)
    """The pixels across."""


class GalaxyThrough(GalaxyModel):
    """A galaxy as an observation of the project would see it."""
    kind: Literal['galaxy-through'] = 'galaxy-through'
    observation: PieceOrOptions
    dataset: PieceOrOptions | None = None
    """What it is paired with, whose sampling wins; null: no data."""
    shift: Point | Literal['into-field'] = (0, 0)
    """
    What it is moved by on the sky, arcsec; into-field: to the middle of
    the field, if it is all out of it.
    """
    with_mock: bool = False
    """Whether the model comes with the noise of the observation too."""


class SetupModel(SetupDraft):
    """
    A setup through one of its observations, at the starts of its
    parameters.
    """
    kind: Literal['setup'] = 'setup'
    observation_index: int = Field(0, ge=0)
    part: str | None = None
    """The part whose light is seen alone; null: all of it."""


class RunModel(Model):
    """A run through one of its observations, at its best fit."""
    kind: Literal['run'] = 'run'
    run_id: str
    observation_index: int = Field(0, ge=0)
    part: str | None = None
    """The part whose light is seen alone; null: all of it."""


type Subject = Annotated[
    GalaxyAlone | GalaxyThrough | SetupModel | RunModel,
    Field(discriminator='kind')]
