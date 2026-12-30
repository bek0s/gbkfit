"""
The routes that draw pictures and curves from options. A render that
evaluates a model works in another process (see RenderPool). It is
cancelled if its client closes the connection. Any client can stop a
render that takes long.
"""

import asyncio
import gzip

import numpy as np
from fastapi import APIRouter, Response, status

from gbkfit_server.api.arrays import ArraysResponse, arrays_of
from gbkfit_server.api.dependencies import GoneDep, ServerDep
from gbkfit_server.arrays import Arrays, ByteArrays, encode_arrays
from gbkfit_server.describe.observations import Regions, draw_regions
from gbkfit_server.drawing.curves import GalaxyCurves, curves_task
from gbkfit_server.drawing.extra import (
    GalaxyExtra,
    GalaxyExtraRequest,
    extra_task,
)
from gbkfit_server.drawing.light_in_3d import (
    GalaxyLight,
    GalaxyLightRequest,
    light_task,
)
from gbkfit_server.drawing.maps import GalaxyMaps, GalaxyMapsRequest, maps_task
from gbkfit_server.drawing.slices import (
    GalaxySlices,
    GalaxySlicesRequest,
    slices_task,
)
from gbkfit_server.drawing.volume import (
    GalaxyVolume,
    GalaxyVolumeRequest,
    volume_task,
)
from gbkfit_server.evaluation.setup_curves import (
    SetupCurves,
    SetupCurvesRequest,
    setup_curves_task,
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
from gbkfit_server.views.thumbnails import (
    Thumbnail,
    ThumbnailRequest,
)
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
    Draw the maps of a galaxy as an ideal observation sees it: the
    light, the velocity and the dispersion of each component, and of all
    components together.
    """
    return await _arrays(*await server.renders.render(maps_task(body), gone))


@router.post('/renders/galaxy-curves')
async def render_galaxy_curves(
        server: ServerDep, body: GalaxyModel, gone: GoneDep) -> GalaxyCurves:
    """
    Draw curves of a galaxy along its radius, e.g. the rotation of a
    disk and the circular velocity of the mass. The answer also has the
    scales of the mass, e.g. the mass of a halo, and the length of an
    arcsec at the galaxy.
    """
    return await server.renders.render(curves_task(body), gone)


@router.post(
    '/renders/galaxy-light', response_class=ArraysResponse,
    responses=arrays_of(GalaxyLight))
async def render_galaxy_light(
        server: ServerDep, body: GalaxyLightRequest, gone: GoneDep
) -> ArraysResponse:
    """
    Draw the light of a galaxy in 3D, to look at from any side. The
    answer is compressed with gzip.
    """
    header, arrays = await server.renders.render(light_task(body), gone)
    return ArraysResponse(
        await asyncio.to_thread(_compressed, header, arrays),
        headers={'Content-Encoding': 'gzip'})


@router.post(
    '/renders/galaxy-slices', response_class=ArraysResponse,
    responses=arrays_of(GalaxySlices))
async def render_galaxy_slices(
        server: ServerDep, body: GalaxySlicesRequest, gone: GoneDep
) -> ArraysResponse:
    """
    Draw slices of the light of a galaxy, in its plane and above it,
    seen face-on.
    """
    return await _arrays(*await server.renders.render(slices_task(body), gone))


@router.post(
    '/renders/galaxy-volume', response_class=ArraysResponse,
    responses=arrays_of(GalaxyVolume))
async def render_galaxy_volume(
        server: ServerDep, body: GalaxyVolumeRequest, gone: GoneDep
) -> ArraysResponse:
    """Draw the light of a galaxy in 3D, seen face-on."""
    return await _arrays(*await server.renders.render(volume_task(body), gone))


@router.post(
    '/renders/galaxy-extra', response_class=ArraysResponse,
    responses=arrays_of(GalaxyExtra))
async def render_galaxy_extra(
        server: ServerDep, body: GalaxyExtraRequest, gone: GoneDep
) -> ArraysResponse:
    """
    Draw one extra output of a galaxy. The answer of
    `/renders/galaxy-maps` lists the extra outputs of the galaxy.
    """
    return await _arrays(*await server.renders.render(extra_task(body), gone))


@router.post('/renders/setup-curves')
async def render_setup_curves(
        server: ServerDep, body: SetupCurvesRequest, gone: GoneDep
) -> SetupCurves:
    """
    Draw the curves of a galaxy of a setup, saved or as it is edited, at
    the start values of its parameters.
    """
    return await server.renders.render(setup_curves_task(body), gone)


@router.post(
    '/renders/lens', response_class=ArraysResponse,
    responses=arrays_of(LensView))
def render_lens(server: ServerDep, body: LensRequest) -> ArraysResponse:
    """
    Draw the effect of a lens on a source behind it: the deflection over
    a field, the critical curves and the caustics.
    """
    return ArraysResponse(encode_arrays(*view_lens(server.workspace, body)))


@router.post(
    '/renders/psf', response_class=ArraysResponse,
    responses=arrays_of(PSFView))
def render_psf(server: ServerDep, body: PSFRequest) -> ArraysResponse:
    """
    Draw a PSF, with its widths and the solid angle of its beam. The
    pixels have the given size, or a size that suits the PSF.
    """
    return ArraysResponse(encode_arrays(*view_psf(server.workspace, body)))


@router.post('/renders/lsf')
def render_lsf(server: ServerDep, body: LSFRequest) -> LSFView:
    """
    Draw an LSF, with its width. The channels have the given width, or a
    width that suits the LSF.
    """
    return view_lsf(server.workspace, body)


@router.post(
    '/renders/regions', response_class=ArraysResponse,
    responses=arrays_of(Regions))
def render_regions(
        server: ServerDep, body: ObservationDraft) -> ArraysResponse:
    """
    Draw the regions of an observation whose data are in regions, e.g.
    bins or fibres.
    """
    return ArraysResponse(encode_arrays(*draw_regions(server.workspace, body)))


@router.post(
    '/renders/dataset-thumbnail', response_class=ArraysResponse,
    responses=arrays_of(Thumbnail))
def render_dataset_thumbnail(
        server: ServerDep, body: ThumbnailRequest) -> ArraysResponse:
    """
    Draw a small picture of a dataset. The picture of a cube shows its
    light. The picture of maps shows the velocity, or the first map if
    there is no velocity.
    """
    return ArraysResponse(encode_arrays(*server.thumbnails.of(body)))


@router.post(
    '/renders/{render_id}/stop', status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response)
async def stop_render(server: ServerDep, render_id: str) -> None:
    """
    Stop a render, whoever asked for it. The request that asked for it
    gets the error `cancelled`. A render that has ended does not change.
    """
    server.renders.stop(render_id)


def _compressed(
        header: ByteArrays, arrays: dict[str, np.ndarray]) -> bytes:
    """
    Return the bytes of an answer with arrays, compressed with gzip. The
    higher levels of gzip take several times longer, and save little.
    """
    return gzip.compress(encode_arrays(header, arrays), compresslevel=1)


async def _arrays(
        header: Arrays, arrays: dict[str, np.ndarray]) -> ArraysResponse:
    """Return the response of a render that draws arrays."""
    return ArraysResponse(
        await asyncio.to_thread(encode_arrays, header, arrays))
