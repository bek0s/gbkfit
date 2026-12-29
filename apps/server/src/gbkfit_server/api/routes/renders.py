"""
The routes of pictures and curves of options. Those that evaluate a
model work in a worker (see RenderPool), are cancelled if the client
goes away, and once they run long can be stopped by anyone.
"""

import asyncio
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Path, Response, status

from gbkfit_server.api.arrays import ArraysResponse, arrays_of
from gbkfit_server.api.dependencies import GoneDep, ServerDep
from gbkfit_server.arrays import Arrays, encode_arrays
from gbkfit_server.describe.observations import Regions
from gbkfit_server.rendering.curves import GalaxyCurves, draw_curves
from gbkfit_server.rendering.extra import (
    GalaxyExtra,
    GalaxyExtraRequest,
    draw_extra,
)
from gbkfit_server.rendering.loaded_setup import setup_key
from gbkfit_server.rendering.maps import (
    GalaxyMaps,
    GalaxyMapsRequest,
    draw_maps,
)
from gbkfit_server.rendering.request import RenderTask, galaxy_title
from gbkfit_server.rendering.setup_curves import (
    SetupCurves,
    SetupCurvesRequest,
    draw_setup_curves,
)
from gbkfit_server.rendering.volume import (
    GalaxyVolume,
    GalaxyVolumeRequest,
    draw_volume,
)
from gbkfit_server.views.datasets import (
    Thumbnail,
    ThumbnailRequest,
)
from gbkfit_server.views.instruments import (
    LSFRequest,
    LSFView,
    PSFRequest,
    PSFView,
    view_lsf,
    view_psf,
)
from gbkfit_server.views.lenses import LensRequest, LensView, view_lens
from gbkfit_server.workspace.drafts import ObservationDraft
from gbkfit_server.workspace.subjects import GalaxyModel


__all__ = [
    'router'
]


router = APIRouter()


@router.post(
    '/renders/galaxy-maps', response_class=ArraysResponse,
    responses=arrays_of(GalaxyMaps))
async def render_galaxy_maps(
        server: ServerDep, body: GalaxyMapsRequest, gone: GoneDep
) -> ArraysResponse:
    """
    Draw the maps of a galaxy, through an ideal observation: the light,
    the velocities and the dispersion of each of its components and of
    all of them.
    """
    title = f"{galaxy_title(body.title)}, {body.view}"
    return await _arrays(
        *await server.renders.render(RenderTask(title, draw_maps, body), gone))


@router.post('/renders/galaxy-curves')
async def render_galaxy_curves(
        server: ServerDep, body: GalaxyModel, gone: GoneDep) -> GalaxyCurves:
    """
    Draw the curves of a galaxy along its radius (e.g. the rotation of
    its disks and the circular velocity of its mass), with the scales of
    its mass.
    """
    title = f"the curves of {galaxy_title(body.title)}"
    return await server.renders.render(
        RenderTask(title, draw_curves, body), gone)


@router.post(
    '/renders/galaxy-volume', response_class=ArraysResponse,
    responses=arrays_of(GalaxyVolume))
async def render_galaxy_volume(
        server: ServerDep, body: GalaxyVolumeRequest, gone: GoneDep
) -> ArraysResponse:
    """Draw the light of a galaxy in 3d, face-on."""
    title = f"{galaxy_title(body.title)} in 3d"
    return await _arrays(*await server.renders.render(
        RenderTask(title, draw_volume, body), gone))


@router.post(
    '/renders/galaxy-extra', response_class=ArraysResponse,
    responses=arrays_of(GalaxyExtra))
async def render_galaxy_extra(
        server: ServerDep, body: GalaxyExtraRequest, gone: GoneDep
) -> ArraysResponse:
    """
    Draw an extra output of a galaxy, one of those that its maps come
    with.
    """
    title = f"{galaxy_title(body.title)}, {body.name} {body.view}"
    return await _arrays(
        *await server.renders.render(RenderTask(title, draw_extra, body), gone))


@router.post('/renders/setup-curves')
async def render_setup_curves(
        server: ServerDep, body: SetupCurvesRequest, gone: GoneDep
) -> SetupCurves:
    """
    Draw the curves of a galaxy of a setup, as it is saved or as it is
    edited, at the starts of its parameters.
    """
    title = f"the curves of {body.setup}"
    key = setup_key(body.project, body.setup, body.content)
    return await server.renders.render(
        RenderTask(title, draw_setup_curves, body, key), gone)


@router.post(
    '/renders/lens', response_class=ArraysResponse,
    responses=arrays_of(LensView))
def render_lens(server: ServerDep, body: LensRequest) -> ArraysResponse:
    """
    Draw what a lens makes of a source behind it: its deflection over a
    field, its critical curves and its caustics.
    """
    return ArraysResponse(encode_arrays(*view_lens(server.workspace, body)))


@router.post(
    '/renders/psf', response_class=ArraysResponse,
    responses=arrays_of(PSFView))
def render_psf(server: ServerDep, body: PSFRequest) -> ArraysResponse:
    """
    Draw a PSF, on pixels of a size or of its own scale, with the solid
    angle of its beam and its widths.
    """
    return ArraysResponse(encode_arrays(*view_psf(server.workspace, body)))


@router.post('/renders/lsf')
def render_lsf(server: ServerDep, body: LSFRequest) -> LSFView:
    """
    Draw an LSF, on channels of a width or of its own scale, with its
    width.
    """
    return view_lsf(server.workspace, body)


@router.post(
    '/renders/regions', response_class=ArraysResponse,
    responses=arrays_of(Regions))
def render_regions(
        server: ServerDep, body: ObservationDraft) -> ArraysResponse:
    """Draw the regions of an observation of data in regions."""
    return ArraysResponse(encode_arrays(*server.descriptions.regions(body)))


@router.post(
    '/renders/dataset-thumbnail', response_class=ArraysResponse,
    responses=arrays_of(Thumbnail))
def render_dataset_thumbnail(
        server: ServerDep, body: ThumbnailRequest) -> ArraysResponse:
    """
    Draw a dataset small, as a picture of what it is: of a cube, its
    light; of maps, its velocities, if it has them, else its first map.
    """
    return ArraysResponse(encode_arrays(*server.thumbnails.of(body)))


@router.post(
    '/renders/{id}/stop', status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response)
async def stop_render(
        server: ServerDep, id_: Annotated[str, Path(alias='id')]) -> None:
    """
    Stop a render that runs long, whoever asked for it: its request is
    answered with 'cancelled'. One that has ended stays as it is.
    """
    server.renders.stop(id_)


async def _arrays(
        header: Arrays, arrays: dict[str, np.ndarray]) -> ArraysResponse:
    """Return the answer of a render of arrays."""
    return ArraysResponse(
        await asyncio.to_thread(encode_arrays, header, arrays))
