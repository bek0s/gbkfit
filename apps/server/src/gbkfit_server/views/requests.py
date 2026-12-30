"""
The requests for views of cubes: channels, spectra, moments, profiles
and position-velocity diagrams.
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


# The kinds of arrays with light. Only these arrays have moments and a
# range for their colours.
type LightKind = Literal['data', 'model', 'mock']

LIGHT_KINDS: tuple[LightKind, ...] = get_args(LightKind.__value__)

type MomentName = Literal[
    'moment0', 'moment1', 'moment2', 'skewness', 'excess_kurtosis',
    'h3', 'h4']


class ViewRequest(Model):
    """A request for a view of an item."""
    item: str | None = None
    """The name of the item, e.g. 'moment1'; null for the first item."""


class ArraysRequest(ViewRequest):
    """A request for a view that can show arrays of any kind."""
    kinds: tuple[ArrayKind, ...] = ('data',)
    """
    The kinds of arrays to show. Kinds that the item does not have are
    left out. A data file has only `data`.
    """


class PlanesRequest(ArraysRequest):
    """A request for one channel of a cube, or for a map."""
    view: Literal['planes'] = 'planes'
    channel: int = Field(0, ge=0)
    """The index of the channel, from 0."""


class Pixel(Model):
    """A pixel. x and y count from 0."""
    kind: Literal['pixel'] = 'pixel'
    x: int
    y: int


class Box(Model):
    """
    A box of pixels, from x0 to x1 and from y0 to y1, all included. x
    and y count from 0.
    """
    kind: Literal['box'] = 'box'
    x0: int
    x1: int
    y0: int
    y1: int


class WholeField(Model):
    """All pixels."""
    kind: Literal['field'] = 'field'


class SpectraRequest(ArraysRequest):
    """
    A request for the spectrum of a pixel, or for the sum of the spectra
    of a region.
    """
    view: Literal['spectra'] = 'spectra'
    region: Annotated[Pixel | Box | WholeField, Field(discriminator='kind')]


class MomentsRequest(ViewRequest):
    """
    A request for moment maps, which are measured quickly, for a look.
    The cubes must have a spectral axis of velocities.
    """
    view: Literal['moments'] = 'moments'
    kinds: tuple[LightKind, ...] = ('data',)
    """
    The kinds of cubes to measure. Kinds that the item does not have are
    left out.
    """
    maps: tuple[MomentName, ...] = Field(min_length=1)
    """
    The maps to measure. `h3` and `h4` are slower, because they need a
    fit to each spectrum.
    """
    seed_snr: float = Field(5, ge=0)
    """
    The signal-to-noise ratio of the seeds of the mask. With 0, all
    voxels are used. For the spectra of regions, the mask has the
    channels with at least this ratio, and does not grow from them.
    """
    line: str | None = None
    """
    The name of the line to measure, if the cube has several lines. null
    to choose the channels with `channels`.
    """
    channels: tuple[int, int] | None = None
    """
    The first and the last channel to use, from 0. null for all
    channels, or for the channels of `line`.
    """
    mask_of: Subject | None = None
    """
    The subject with the data whose signal is the mask; null for the
    subject of the view itself. If there are no data, a model is masked
    by its own signal.
    """

    @model_validator(mode='after')
    def _check_channels(self) -> Self:
        """Check that only one of `line` and `channels` is given."""
        if self.line is not None and self.channels is not None:
            raise ValueError("a line has its own channels: give one of them")
        return self


class ProfilesRequest(ArraysRequest):
    """
    A request for the sums of the spectra over the pixels where the data
    have signal.
    """
    view: Literal['profiles'] = 'profiles'
    seed_snr: float = Field(5, ge=0)
    """
    The signal-to-noise ratio of the seeds of the mask. With 0, all
    pixels are used.
    """
    mask_of: Subject | None = None
    """
    The subject with the data whose signal is the mask; null for the
    subject of the view itself.
    """


class PVRequest(ArraysRequest):
    """A request for a position-velocity diagram along a slit."""
    view: Literal['pv'] = 'pv'
    position_angle: float
    """The position angle of the slit, in degrees."""
    centre_pixel: Point | None = None
    """
    The pixel (x, y) at the centre of the slit; null for the middle of
    the cube.
    """
    width: int = Field(1, ge=1)
    """The width of the slit, in pixels."""


type AnyView = Annotated[
    PlanesRequest | SpectraRequest | MomentsRequest | ProfilesRequest
    | PVRequest, Field(discriminator='view')]
