"""The routes of the renders, each in a worker (see RenderPool)."""

from typing import Annotated

from fastapi import APIRouter, Path, Response, status

from gbkfit_server.api.arrays import ArraysResponse, arrays_of
from gbkfit_server.api.dependencies import GoneDep, ServerDep
from gbkfit_server.processes.arrays import encode_arrays
from gbkfit_server.rendering.extra import GalaxyExtraInfo, GalaxyExtraRequest
from gbkfit_server.rendering.fit_curves import (
    FitCurvesInfo,
    RunCurvesRequest,
    SetupCurvesRequest,
)
from gbkfit_server.rendering.maps import GalaxyRenderInfo, GalaxyRenderRequest
from gbkfit_server.rendering.volume import (
    GalaxyVolumeInfo,
    GalaxyVolumeRequest,
)


__all__ = [
    'router'
]


router = APIRouter()


@router.post(
    '/views/galaxy', response_class=ArraysResponse,
    responses=arrays_of(GalaxyRenderInfo))
async def view_galaxy(
        server: ServerDep, request: GalaxyRenderRequest,
        gone: GoneDep) -> Response:
    """
    Render a galaxy of the options of a piece of a project at values of
    its parameters, through an ideal observation (see Renders.galaxy;
    over a field of a width and centre, if given): its maps ('light',
    'velocity', 'vx', 'vy', 'dispersion' and '{component}/{map}'; NaN
    where there is no light), and its curves (by name, with 'radius';
    null where not defined). The render is cancelled if the client goes
    away (see RenderPool).
    """
    render = await server.renders.render(request, gone)
    return ArraysResponse(encode_arrays(
        GalaxyRenderInfo.model_validate(render, from_attributes=True),
        render.maps))


@router.post(
    '/views/galaxy-volume', response_class=ArraysResponse,
    responses=arrays_of(GalaxyVolumeInfo))
async def view_galaxy_volume(
        server: ServerDep, request: GalaxyVolumeRequest,
        gone: GoneDep) -> Response:
    """
    Render the light of a galaxy in 3d, face-on (see Renders.volume).
    The render is cancelled if the client goes away (see RenderPool).
    """
    volume = await server.renders.render(request, gone)
    return ArraysResponse(encode_arrays(
        GalaxyVolumeInfo.model_validate(volume, from_attributes=True),
        dict(light=volume.values)))


@router.post(
    '/views/galaxy-extra', response_class=ArraysResponse,
    responses=arrays_of(GalaxyExtraInfo))
async def view_galaxy_extra(
        server: ServerDep, request: GalaxyExtraRequest,
        gone: GoneDep) -> Response:
    """
    Render an extra output of the evaluation of a galaxy (see
    Renders.extra). The render is cancelled if the client goes away
    (see RenderPool).
    """
    extra = await server.renders.render(request, gone)
    return ArraysResponse(encode_arrays(
        GalaxyExtraInfo.model_validate(extra, from_attributes=True),
        {extra.name: extra.values}))


@router.post('/views/run-curves')
async def view_run_curves(
        server: ServerDep, request: RunCurvesRequest,
        gone: GoneDep) -> FitCurvesInfo:
    """
    Return the curves of a galaxy of a run at its best fit, and their
    bands of the samples of its parameters, if it has any
    (see Renders.run_curves). The render is cancelled if the client goes
    away (see RenderPool).
    """
    curves = await server.renders.render(request, gone)
    return FitCurvesInfo.model_validate(curves, from_attributes=True)


@router.post('/views/setup-curves')
async def view_setup_curves(
        server: ServerDep, request: SetupCurvesRequest,
        gone: GoneDep) -> FitCurvesInfo:
    """
    Return the curves of a galaxy of a setup of a project of the given
    options at the starts of its parameters (see Renders.setup_curves).
    The render is cancelled if the client goes away (see RenderPool).
    """
    curves = await server.renders.render(request, gone)
    return FitCurvesInfo.model_validate(curves, from_attributes=True)


@router.post('/renders/{id}/stop', status_code=status.HTTP_204_NO_CONTENT)
async def stop_render(
        server: ServerDep, id_: Annotated[str, Path(alias='id')]) -> None:
    """
    Stop a render that runs long, whoever asked for it: its request is
    answered with 'cancelled'.
    """
    server.renders.stop(id_)
