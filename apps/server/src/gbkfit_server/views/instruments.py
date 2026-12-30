"""
The pictures of the responses of an instrument: a PSF on pixels, and an
LSF on channels. A response is a piece of a project, or options that are
not saved.
"""

import math
from typing import Any

import numpy as np

from gbkfit.config import TypedParser, paths_relative_to
from gbkfit.instrument.lsfs import lsf_parser
from gbkfit.instrument.psfs import psf_parser
from gbkfit_server.arrays import Arrays
from gbkfit_server.errors import input_errors
from gbkfit_server.model import Model, Point
from gbkfit_server.scene.axes import KMS, PSFWidth
from gbkfit_server.scene.responses import (
    LSFChannels,
    draw_lsf,
    draw_psf,
    psf_width,
)
from gbkfit_server.workspace.drafts import Draft
from gbkfit_server.workspace.named_pieces import draft_options
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'LSFRequest',
    'LSFView',
    'PSFRequest',
    'PSFView',
    'view_lsf',
    'view_psf'
]


class PSFRequest(Draft):
    """A PSF to draw."""
    pixel_scale: Point | None = None
    """
    The size of the pixels (x, y), in arcsec; null for a size that suits
    the PSF.
    """


class PSFView(Arrays):
    """
    A PSF drawn on pixels. The array `values` has the shape (ny, nx),
    with y upwards, and its sum is 1.
    """
    pixel_scale: Point
    """The size of the pixels (x, y), in arcsec."""
    beam_area: float | None
    """
    The solid angle of the beam, in arcsec^2; null if the PSF is a
    point.
    """
    fwhm: float | None
    """
    The full width at half maximum of a round beam with the same area,
    in arcsec; null if the PSF is a point.
    """
    width: PSFWidth | None
    """null if the PSF is a point."""


class LSFRequest(Draft):
    """An LSF to draw."""
    channel_width: float | None = None
    """
    The width of the channels of the drawing, in `unit`; null for a
    width that suits the LSF.
    """
    rest: str | None = None
    """
    The rest of the line, e.g. '6562.8 Angstrom'. It is needed if the
    channels are velocities and the LSF has its width in wavelength or
    frequency.
    """
    unit: str = KMS
    """
    The unit of the channels: a velocity, the unit of the widths of the
    LSF, or 'pix' for the channels of the data.
    """
    data_channel_width: float | None = None
    """
    The width of the channels of the data, in `unit`. It is needed if
    the LSF has widths in pixels or a Hanning smoothing. null if the
    drawing has the channels of the data.
    """


class LSFView(Model):
    """An LSF drawn on channels."""
    values: tuple[float, ...]
    """The values of the channels. Their sum is 1."""
    channel_width: float
    """The width of the channels, in `unit`."""
    fwhm: float | None
    """
    The full width at half maximum, in `unit`; null if the LSF is a
    point, or has several peaks.
    """
    unit: str


def view_psf(
        workspace: Workspace, request: PSFRequest
) -> tuple[PSFView, dict[str, np.ndarray]]:
    """
    Draw a PSF. Return its description and the array of its values.

    Raises
    ------
    NotFound
        If the project or the PSF does not exist.
    Invalid
        If the options are not those of a PSF, or if the PSF cannot be
        drawn (see draw_psf).
    """
    psf = _read(workspace, request, 'psfs', psf_parser)
    drawing = draw_psf(psf, request.pixel_scale)
    try:
        area = psf.beam_area()
        beam = psf.beam()
        fwhm = math.sqrt(beam.bmaj * beam.bmin)
    # The PSF is a point, which has no beam
    except ValueError:
        area, fwhm = None, None
    return PSFView(
        pixel_scale=drawing.pixel_scale, beam_area=area, fwhm=fwhm,
        width=psf_width(psf)), dict(values=drawing.values)


def view_lsf(workspace: Workspace, request: LSFRequest) -> LSFView:
    """
    Draw an LSF.

    Raises
    ------
    NotFound
        If the project or the LSF does not exist.
    Invalid
        If the options are not those of an LSF, or if the LSF cannot be
        drawn (see draw_lsf).
    """
    drawing = draw_lsf(
        _read(workspace, request, 'lsfs', lsf_parser), LSFChannels(
            request.channel_width, request.rest, request.unit,
            request.data_channel_width))
    return LSFView(
        values=tuple(drawing.values.tolist()),
        channel_width=drawing.channel_width, fwhm=drawing.fwhm,
        unit=request.unit)


def _read(
        workspace: Workspace, draft: Draft, folder: str, parser: TypedParser
) -> Any:
    """
    Load a response of an instrument.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    draft : Draft
        The response, by its name or its options. Its files are relative
        to the folder of its project.
    folder : str
        The folder of the project for such responses, e.g. 'psfs'.
    parser : TypedParser
        The parser of the library for such responses.

    Raises
    ------
    NotFound
        If the project or the piece does not exist.
    Invalid
        If its options are not valid.
    """
    project, options = draft_options(workspace, draft, folder)
    with input_errors(str), paths_relative_to(project.path):
        return parser.load(dict(options))
