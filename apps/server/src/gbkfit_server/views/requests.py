"""
The views that can be asked for of cubes (see ViewRequest): their
channels, spectra, moments, profiles and position-velocity diagrams.
"""

from typing import Annotated, Literal, Self, get_args

from pydantic import Field, model_validator

from gbkfit_server.model import Model, Point
from gbkfit_server.workspace.subjects import Subject

from .cubes import ArrayKind


__all__ = [
    'LIGHT_KINDS',
    'AnyView',
    'ArraysRequest',
    'Box',
    'LightKind',
    'MomentName',
    'MomentsRequest',
    'PVRequest',
    'Pixel',
    'PlanesRequest',
    'ProfilesRequest',
    'SpectraRequest',
    'ViewRequest',
    'WholeField'
]


# The kinds of the arrays that hold light, whose moments can be measured
# and whose colours have a range
type LightKind = Literal['data', 'model', 'mock']

LIGHT_KINDS: tuple[LightKind, ...] = get_args(LightKind.__value__)

type MomentName = Literal[
    'moment0', 'moment1', 'moment2', 'skewness', 'excess_kurtosis',
    'h3', 'h4']


class ViewRequest(Model):
    """A view of the cubes of an item, one of each kind."""
    item: str | None = None
    """E.g. 'moment1'; null: the first."""


class ArraysRequest(ViewRequest):
    """A view that can be of arrays of any kind."""
    kinds: tuple[ArrayKind, ...] = ('data',)
    """
    Those that are not there are left out; a file of data has `data`
    alone.
    """


class PlanesRequest(ArraysRequest):
    """A channel of a cube, or a map."""
    view: Literal['planes'] = 'planes'
    channel: int = Field(0, ge=0)
    """From 0."""


class Pixel(Model):
    """One pixel, counted from 0."""
    kind: Literal['pixel'] = 'pixel'
    x: int
    y: int


class Box(Model):
    """The pixels between two corners, both in it."""
    kind: Literal['box'] = 'box'
    x0: int
    x1: int
    y0: int
    y1: int


class WholeField(Model):
    """All the pixels."""
    kind: Literal['field'] = 'field'


class SpectraRequest(ArraysRequest):
    """The spectrum of a pixel, or the sum over a region."""
    view: Literal['spectra'] = 'spectra'
    region: Annotated[Pixel | Box | WholeField, Field(discriminator='kind')]


class MomentsRequest(ViewRequest):
    """The moment maps of cubes of velocities, measured quickly."""
    view: Literal['moments'] = 'moments'
    kinds: tuple[LightKind, ...] = ('data',)
    """Those that are not there are left out."""
    maps: tuple[MomentName, ...] = Field(min_length=1)
    """`h3` and `h4` need a fit of every spectrum."""
    seed_snr: float = Field(5, ge=0)
    """
    The signal-to-noise ratio of the seeds of the mask of the signal; 0
    takes every voxel. In the spectra of regions, the mask has the
    channels with at least this ratio, and does not grow from them.
    """
    line: str | None = None
    """That they are about; null: all the channels are of one."""
    channels: tuple[int, int] | None = None
    """
    The first and the last, from 0; null: all, or those of the line.
    """
    mask_of: Subject | None = None
    """
    What has the data whose signal is the mask; null: this. Without
    data, a model is masked by its own signal.
    """

    @model_validator(mode='after')
    def _check_channels(self) -> Self:
        """Check that the channels are not given twice."""
        if self.line is not None and self.channels is not None:
            raise ValueError("a line has its own channels: give one of them")
        return self


class ProfilesRequest(ArraysRequest):
    """The sums over the pixels where the data have signal."""
    view: Literal['profiles'] = 'profiles'
    seed_snr: float = Field(5, ge=0)
    """That of the seeds of the mask of the signal; 0: every voxel."""
    mask_of: Subject | None = None
    """What has the data whose signal is the mask; null: this."""


class PVRequest(ArraysRequest):
    """A position-velocity diagram, along a slit."""
    view: Literal['pv'] = 'pv'
    position_angle: float
    """Degrees."""
    centre_pixel: Point | None = None
    """null: the middle of the cube."""
    width: int = Field(1, ge=1)
    """Pixels."""


type AnyView = Annotated[
    PlanesRequest | SpectraRequest | MomentsRequest | ProfilesRequest
    | PVRequest, Field(discriminator='view')]
