"""
The answers to views (see cut). An answer describes the view and its
arrays. The values of the arrays follow it (see gbkfit_server.arrays).
"""

from typing import Annotated, Literal

from pydantic import Field

from gbkfit_server.arrays import Arrays
from gbkfit_server.model import Model, Quantity, Series, Unit
from gbkfit_server.scene.axes import SpectralAxis

from .cubes import ArrayKind
from .requests import LightKind, MomentName


__all__ = [
    'PV',
    'MaskKind',
    'MomentMap',
    'MomentsView',
    'PVView',
    'Plane',
    'PlanesView',
    'ProfilesView',
    'RefusedView',
    'SpectraView',
    'Spectrum',
    'ViewAnswer',
    'Views'
]


type MaskKind = Literal['signal', 'data', 'none']


class Plane(Model):
    """A channel of a cube, or a map."""
    kind: ArrayKind
    array: str
    """The name of the array, whose shape is (ny, nx)."""
    unit: Unit
    display_range: tuple[float, float] | None
    """
    The range of the colours, which is the same for all channels of the
    cube. null for a kind that is not light, e.g. errors, or if the cube
    has no value.
    """
    data_range: tuple[float, float] | None
    """
    The lowest and the highest value of the cube; null if the cube has
    no value.
    """


class PlanesView(Model):
    """The maps of an item, or one channel of its cubes."""
    view: Literal['planes'] = 'planes'
    channel: int
    """The index of the channel, from 0."""
    nchannels: int
    position: Quantity | None
    """
    The position of the channel on the spectral axis; null if the axis
    is not known.
    """
    planes: tuple[Plane, ...]


class Spectrum(Model):
    """Values along the spectral axis."""
    kind: ArrayKind
    unit: Unit
    values: Series


class SpectraView(Model):
    """The spectra of a pixel, or their sums over a region."""
    view: Literal['spectra'] = 'spectra'
    spectral_axis: SpectralAxis | None
    """null if the axis is not known."""
    reduction: Literal['pixel', 'sum']
    npixels: int
    """
    The number of pixels in the region. A sum has the same unit as the
    value of a pixel.
    """
    spectra: tuple[Spectrum, ...]


class ProfilesView(Model):
    """
    The sums of the spectra over the pixels where the data have signal.
    """
    view: Literal['profiles'] = 'profiles'
    spectral_axis: SpectralAxis | None
    """null if the axis is not known."""
    npixels: int
    """
    The number of pixels with signal. A sum has the same unit as the
    value of a pixel.
    """
    spectra: tuple[Spectrum, ...]


class MomentMap(Model):
    """A map of one moment of a cube."""
    kind: LightKind
    name: MomentName
    array: str
    """
    The name of the array, whose shape is (ny, nx); (1, regions) for the
    spectra of regions.
    """
    unit: Unit


class MomentsView(Model):
    """Moment maps, with the choices that were made to measure them."""
    view: Literal['moments'] = 'moments'
    maps: tuple[MomentMap, ...]
    mask: MaskKind
    """
    The voxels that the moments use. With `signal`, these are the voxels
    with signal in the data. With `data`, these are all voxels with a
    value in the data, because the data have nothing but signal. With
    `none`, these are all voxels, e.g. for a model without data.
    """
    seed_snr: float
    """
    The signal-to-noise ratio of the seeds of the mask, as it was asked
    for.
    """
    grown_to_snr: float
    """
    The signal-to-noise ratio to which the mask grew from its seeds;
    `seed_snr` for regions, whose mask does not grow.
    """
    noise: Literal['given', 'measured'] | None
    """
    Whether the noise of the data is given by their errors, or was
    measured. null if the noise was not needed.
    """
    line: str | None
    """
    The name of the line that the moments belong to; null if no line was
    asked for.
    """
    channels: tuple[int, int]
    """The first and the last channel that the moments use, from 0."""


class PV(Model):
    """A position-velocity diagram of a cube."""
    kind: ArrayKind
    array: str
    """
    The name of the array, whose shape is (channels, positions).
    """
    unit: Unit


class PVView(Model):
    """Position-velocity diagrams along one slit."""
    view: Literal['pv'] = 'pv'
    positions: tuple[float, ...]
    """
    The positions along the slit, in pixels from its centre. They are
    positive in the direction of the position angle.
    """
    pixel_scale: float | None
    """The size of a pixel, in arcsec; null if it is not known."""
    spectral_axis: SpectralAxis | None
    """null if the axis is not known."""
    diagrams: tuple[PV, ...]


class RefusedView(Model):
    """
    A view that cannot be made. The other views of the request are not
    affected.
    """
    view: Literal['refused'] = 'refused'
    problem: str


type ViewAnswer = Annotated[
    PlanesView | SpectraView | ProfilesView | MomentsView | PVView
    | RefusedView, Field(discriminator='view')]


class Views(Arrays):
    """
    The answers to the views, in the order of the request. The names of
    the arrays start with the index of the view: `0/` for the first.
    """
    revision: str
    """
    A text that depends on what the views show and on the files that
    were read for it. If the text differs from an earlier answer about
    the same thing, a file has changed.
    """
    views: tuple[ViewAnswer, ...]
