"""
The things that a model can be evaluated for (see Subject): a galaxy
alone, a galaxy through an observation, a setup, or the best fit of a
run.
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


# The side from which a galaxy is seen
type GalaxyView = Literal['sky', 'face-on', 'edge-on']


class GalaxyModel(GalaxyDraft):
    """A galaxy to evaluate."""
    title: str | None = None
    """
    The name of the galaxy, shown while a long evaluation is going.
    """

    @property
    def full_title(self) -> str:
        """The title in a message, e.g. 'galaxy ngc2403'."""
        return f"galaxy {self.title}" if self.title else "a galaxy"


class GalaxyAlone(GalaxyModel):
    """
    The ideal cube of the lines of a galaxy, centred on the galaxy.
    """
    kind: Literal['galaxy'] = 'galaxy'
    view: GalaxyView = 'sky'
    size: int = Field(160, ge=16, le=512)
    """The number of pixels across."""


class GalaxyThrough(GalaxyModel):
    """A galaxy as an observation of the project would record it."""
    kind: Literal['galaxy-through'] = 'galaxy-through'
    observation: PieceOrOptions
    dataset: PieceOrOptions | None = None
    """
    The dataset paired with the observation. Its sampling is used in
    place of the observation's own; null if there is no dataset.
    """
    shift: Point | Literal['into-field'] = (0, 0)
    """
    The shift of the galaxy on the sky, in arcsec. With 'into-field', a
    galaxy that is completely outside the field is moved to its middle.
    """
    with_mock: bool = False
    """
    Whether the evaluation also gives a mock: the model with the noise
    of the observation.
    """


class SetupModel(SetupDraft):
    """
    A setup through one of its observations, at the start values of its
    parameters.
    """
    kind: Literal['setup'] = 'setup'
    observation_index: int = Field(0, ge=0)
    part: str | None = None
    """
    The name of the part whose light is evaluated alone; null for all
    parts.
    """


class RunModel(Model):
    """The best fit of a run, through one of its observations."""
    kind: Literal['run'] = 'run'
    run_id: str
    observation_index: int = Field(0, ge=0)
    part: str | None = None
    """
    The name of the part whose light is evaluated alone; null for all
    parts.
    """


type Subject = Annotated[
    GalaxyAlone | GalaxyThrough | SetupModel | RunModel,
    Field(discriminator='kind')]
