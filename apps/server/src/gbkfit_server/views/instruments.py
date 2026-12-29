"""
The responses of instruments, to look at them as they are made: a PSF
drawn on pixels, and an LSF on channels (see gbkfit.instrument), of
their options as a piece of a project gives them (their files relative
to it), with what they amount to: the solid angle of the beam of a PSF,
and the full widths at half maximum of both.
"""

import dataclasses
import os
from collections.abc import Mapping
from typing import Any

import numpy as np
from pydantic import BaseModel

from gbkfit.config import TypedParser, config_leaves, paths_relative_to
from gbkfit.instrument.lsfs import LSF, lsf_parser
from gbkfit.instrument.psfs import PSF, psf_parser
from gbkfit_server.errors import input_errors
from gbkfit_server.scene.axes import KMS
from gbkfit_server.scene.responses import (
    LSFChannels,
    draw_lsf,
    draw_psf,
    psf_width,
)
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'LSFView',
    'LSFViewInfo',
    'PSFView',
    'PSFViewInfo',
    'Responses'
]


class PSFViewInfo(BaseModel):
    """
    A PSF drawn on pixels (see Responses.psf): its values (rows of y,
    from the bottom; they sum to 1), the size of the pixels (x, y;
    arcsec), the solid angle of its beam (arcsec^2) and the full width
    at half maximum of the circular Gaussian of that beam (arcsec; none
    for a point), and its full widths at half maximum along its major
    and minor axes (arcsec) and the position angle of its major axis
    (degrees; none if round), as measured (none for a point).
    """
    values: list[list[float]]
    step: tuple[float, float]
    beam_area: float | None
    fwhm: float | None
    axes: tuple[float, float, float | None] | None


class LSFViewInfo(BaseModel):
    """
    An LSF drawn on channels (see Responses.lsf): its values (they sum
    to 1), the width of the channels, its full width at half maximum
    (none for a point), and the unit of both (e.g. 'km/s').
    """
    values: list[float]
    step: float
    fwhm: float | None
    unit: str


@dataclasses.dataclass
class PSFView:
    """
    A PSF drawn on pixels: its values (ny, nx; they sum to 1), the size
    of the pixels (x, y; arcsec), the solid angle of its beam (arcsec^2)
    and the full width at half maximum of the circular Gaussian of that
    beam (arcsec; none for a point), and its full widths at half maximum
    along its major and minor axes (arcsec) and the position angle of
    the major axis (degrees, from north through east; none if it is
    round), as measured (see psf_width; none for a point).
    """
    values: np.ndarray
    step: tuple[float, float]
    beam_area: float | None
    fwhm: float | None
    axes: tuple[float, float, float | None] | None


@dataclasses.dataclass
class LSFView:
    """
    An LSF drawn on channels: its values (they sum to 1), the width of
    the channels, its full width at half maximum (see draw_lsf), and the
    unit of both (e.g. 'km/s').
    """
    values: np.ndarray
    step: float
    fwhm: float | None
    unit: str


class Responses:
    """
    The responses of the instruments of the projects of a workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def psf(
            self,
            project: str,
            options: Mapping[str, Any],
            step: tuple[float, float] | None = None
    ) -> PSFView:
        """
        Draw a PSF of the options of a piece of a project: on pixels of
        a size (e.g. those of the data; arcsec), or of its own scale
        (see draw_psf).

        Raises
        ------
        NotFound
            If the project does not exist.
        Invalid
            If the options are not those of a PSF, or one that varies
            along the spectral axis, or it needs too many pixels.
        """
        psf = self._load(psf_parser, PSF, project, options)
        drawn = draw_psf(psf, step)
        try:
            beam_area = psf.beam_area()
        # A point has none
        except ValueError:
            beam_area = None
        # That of the round Gaussian of its solid angle
        fwhm = None
        if beam_area is not None:
            beam = psf.beam()
            fwhm = float(np.sqrt(beam.bmaj * beam.bmin))
        width = psf_width(psf)
        return PSFView(
            np.asarray(drawn.values, dtype=np.float32), drawn.pixel_scale,
            beam_area, fwhm, None if width is None else (
                width.fwhm_major, width.fwhm_minor, width.position_angle))

    def lsf(
            self,
            project: str,
            options: Mapping[str, Any],
            step: float | None = None,
            rest: str | None = None,
            unit: str | None = None,
            channel: float | None = None
    ) -> LSFView:
        """
        Draw an LSF of the options of a piece of a project: on channels
        of a width (e.g. those of the data), or of its own scale, of an
        axis of velocities (km/s), at the rest of a line if given (e.g.
        '6562.8 Angstrom'; that of the data), which its widths in a unit
        of wavelength or frequency need; or of an axis of another unit,
        if given (e.g. 'Angstrom', or 'pix': of channels of the data,
        each of width 1), which draws it as its widths give it. Its
        widths in pixels and its Hanning smoothing are of the channels
        of the data: of a width, if given (in the unit of the axis; e.g.
        those of a dataset, it drawn on finer ones), or else those it is
        drawn on.

        Raises
        ------
        NotFound
            If the project does not exist.
        Invalid
            If the options are not those of an LSF, or one that varies
            along the spectral axis, or it needs too many channels or a
            rest that is not given, or the rest or the unit is not one,
            or both are given, or a width of the channels is not
            positive or is given of an axis of pixels.
        """
        lsf = self._load(lsf_parser, LSF, project, options)
        drawn = draw_lsf(lsf, LSFChannels(step, rest, unit or KMS, channel))
        return LSFView(
            drawn.values, drawn.channel_width, drawn.fwhm, unit or 'km/s')

    def _load(
            self,
            parser: TypedParser,
            base: type,
            project: str,
            options: Mapping[str, Any]
    ) -> Any:
        """
        Load a response of a family (its parser and its base class) of
        the options of a piece of a project, its files relative to the
        project (and in the workspace).

        Raises
        ------
        NotFound
            If the project does not exist.
        Invalid
            If the options are invalid, or a file is out of the
            workspace.
        """
        folder = self._workspace.open_project(project).path
        for leaf in config_leaves(options, base):
            if leaf.kind == 'file':
                self._workspace.path(os.path.join(project, leaf.value))
        with input_errors(str), paths_relative_to(folder):
            return parser.load(dict(options))
