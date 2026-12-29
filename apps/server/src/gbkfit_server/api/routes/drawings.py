"""The route of the drawings of lenses."""

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from gbkfit_server.api.dependencies import ServerDep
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
