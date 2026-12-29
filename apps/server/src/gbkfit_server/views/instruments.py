"""
The pictures of the responses of instruments: of a PSF on pixels, and of
an LSF on channels, of their options as a piece of a project gives them.
"""

import math
import os
from typing import Any

import numpy as np

from gbkfit.config import TypedParser, config_leaves, paths_relative_to
from gbkfit.instrument.lsfs import LSF, lsf_parser
from gbkfit.instrument.psfs import PSF, psf_parser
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
from gbkfit_server.workspace.named_pieces import piece_options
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
    """The size of the pixels, arcsec; null: of its own scale."""


class PSFView(Arrays):
    """
    A PSF drawn on pixels: the array 'values' (ny, nx; y up), which sums
    to 1.
    """
    pixel_scale: Point
    """arcsec"""
    beam_area: float | None
    """The solid angle of its beam, arcsec^2; null: a point."""
    fwhm: float | None
    """Of the round Gaussian of that area, arcsec; null: a point."""
    width: PSFWidth | None
    """As measured; null: a point."""


class LSFRequest(Draft):
    """An LSF to draw."""
    channel_width: float | None = None
    """In the unit; null: of its own scale."""
    rest: str | None = None
    """
    That of the line it is drawn at, as text (e.g. '6562.8 Angstrom'),
    which widths of wavelength or frequency need; null: none.
    """
    unit: str = KMS
    """
    That of the channels: of velocities, or of its widths, or 'pix', of
    channels of the data.
    """
    data_channel_width: float | None = None
    """
    That of the data, which widths in pixels and a Hanning smoothing are
    of, in the unit; null: they are those it is drawn on.
    """


class LSFView(Model):
    """An LSF drawn on channels."""
    values: tuple[float, ...]
    """They sum to 1."""
    channel_width: float
    fwhm: float | None
    """null: a point, or it has several peaks."""
    unit: str
    """Of the widths."""


def view_psf(
        workspace: Workspace, request: PSFRequest
) -> tuple[PSFView, dict[str, np.ndarray]]:
    """
    Draw a PSF, and return what is said of it and its values.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If it is not a PSF, or it cannot be drawn.
    """
    psf = _read(workspace, request, 'psfs', psf_parser, PSF)
    drawing = draw_psf(psf, request.pixel_scale)
    try:
        area = psf.beam_area()
        beam = psf.beam()
        fwhm = math.sqrt(beam.bmaj * beam.bmin)
    # A point has none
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
        If the project does not exist.
    Invalid
        If it is not an LSF, or it cannot be drawn (see draw_lsf).
    """
    drawing = draw_lsf(
        _read(workspace, request, 'lsfs', lsf_parser, LSF), LSFChannels(
            request.channel_width, request.rest, request.unit,
            request.data_channel_width))
    return LSFView(
        values=tuple(drawing.values.tolist()),
        channel_width=drawing.channel_width, fwhm=drawing.fwhm,
        unit=request.unit)


def _read(
        workspace: Workspace, draft: Draft, folder: str, parser: TypedParser,
        base: type
) -> Any:
    """
    Return a response, a piece of a folder, of a family (its parser and
    its class), its files relative to its project.

    Raises
    ------
    NotFound
        If the project or the piece does not exist.
    Invalid
        If its options are not valid, or a file is out of the workspace.
    """
    project = workspace.open_project(draft.project)
    options = piece_options(project, folder, draft.content)
    for leaf in config_leaves(options, base):
        if leaf.kind == 'file':
            workspace.path(os.path.join(draft.project, leaf.value))
    with input_errors(str), paths_relative_to(project.path):
        return parser.load(dict(options))
