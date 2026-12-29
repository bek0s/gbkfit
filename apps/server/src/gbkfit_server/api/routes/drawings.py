"""The routes of the drawings of PSFs, LSFs and lenses."""

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from gbkfit_server.api.dependencies import ServerDep
from gbkfit_server.views.instruments import LSFViewInfo, PSFViewInfo
from gbkfit_server.views.lenses import LensViewInfo, draw_lens


__all__ = [
    'router'
]


router = APIRouter()


class LensViewRequest(BaseModel):
    """
    A lens to view (see Lenses.view): as LensRequest, with the
    properties of its parameters (by the names of the lens), the number
    of points across the field, its half-width and its centre (x and y;
    arcsec; by default, fitted to the lens), and the pieces hidden in it
    (by index).
    """
    project: str
    lens: dict[str, Any]
    properties: dict[str, Any]
    size: int = Field(96, ge=16, le=256)
    half: float | None = Field(None, gt=0)
    centre: tuple[float, float] | None = None
    hidden: list[int] = []


class PSFRequest(BaseModel):
    """
    A PSF to draw: the project of its piece, its options (its files
    relative to the project), and the size of the pixels (x, y; arcsec;
    none: of its own scale).
    """
    project: str
    options: dict[str, Any]
    step: tuple[float, float] | None = None


class LSFRequest(BaseModel):
    """
    An LSF to draw: the project of its piece, its options (its files
    relative to the project), the width of the channels (none: of its
    own scale), the rest of the line it is drawn at
    (e.g. '6562.8 Angstrom'; widths in a unit of wavelength or frequency
    need it), the unit of the channels: km/s (velocities) by default, or
    another, which draws it as its widths give it (e.g. 'Angstrom', or
    'pix': channels of the data; without a rest), and the width of the
    channels of the data, which its widths in pixels and its Hanning
    smoothing are of (none: those it is drawn on).
    """
    project: str
    options: dict[str, Any]
    step: float | None = None
    rest: str | None = None
    unit: str | None = None
    channel: float | None = None


@router.post('/views/psf')
def view_psf(server: ServerDep, request: PSFRequest) -> PSFViewInfo:
    """
    Draw a PSF of the options of a piece of a project, on pixels of a
    size or of its own scale, with the solid angle of its beam and its
    width.
    """
    view = server.responses.psf(request.project, request.options, request.step)
    return PSFViewInfo(
        values=view.values.tolist(), step=view.step,
        beam_area=view.beam_area, fwhm=view.fwhm, axes=view.axes)


@router.post('/views/lsf')
def view_lsf(server: ServerDep, request: LSFRequest) -> LSFViewInfo:
    """
    Draw an LSF of the options of a piece of a project, on channels of a
    width or of its own scale, of velocities (at the rest of a line, if
    given) or of a unit given, with its width.
    """
    view = server.responses.lsf(
        request.project, request.options, request.step, request.rest,
        request.unit, request.channel)
    return LSFViewInfo(
        values=view.values.tolist(), step=view.step, fwhm=view.fwhm,
        unit=view.unit)


@router.post('/views/lens')
def view_lens(server: ServerDep, request: LensViewRequest) -> LensViewInfo:
    """
    Return what a lens makes of a source behind it: its deflection over
    a field, its critical curves and its caustics.
    """
    view = draw_lens(
        server.workspace, request.project, request.lens, request.properties,
        request.size, request.half, request.centre, request.hidden)
    return LensViewInfo.model_validate(view, from_attributes=True)
