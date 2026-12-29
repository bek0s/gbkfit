"""The routes of the renders, each in a worker (see RenderPool)."""

import numpy as np
from fastapi import APIRouter, Response, status

from gbkfit_server.api.arrays import ArraysResponse, arrays_of
from gbkfit_server.api.dependencies import GoneDep, ServerDep
from gbkfit_server.processes.arrays import encode_arrays
from gbkfit_server.rendering.cube import CubeRenderInfo, GalaxyCubeRequest
from gbkfit_server.rendering.extra import GalaxyExtraInfo, GalaxyExtraRequest
from gbkfit_server.rendering.fit_curves import (
    FitCurvesInfo,
    RunCurvesRequest,
    SetupCurvesRequest,
)
from gbkfit_server.rendering.maps import GalaxyRenderInfo, GalaxyRenderRequest
from gbkfit_server.rendering.observed import (
    MeritsInfo,
    ObservationMeritsInfo,
    Observed,
    ObservedArrayInfo,
    ObservedInfo,
    ObservedRequest,
)
from gbkfit_server.rendering.pool import RenderInfo
from gbkfit_server.rendering.setup import (
    SetupFluxesRequest,
    SetupObservedRequest,
)
from gbkfit_server.rendering.volume import (
    GalaxyVolumeInfo,
    GalaxyVolumeRequest,
)
from gbkfit_server.scene.fluxes import FluxesInfo
from gbkfit_server.scene.placement import PlacementInfo
from gbkfit_server.scene.rotation import RotationInfo
from gbkfit_server.server import Server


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


@router.post('/views/galaxy-cube')
async def view_galaxy_cube(
        server: ServerDep, request: GalaxyRenderRequest,
        gone: GoneDep) -> CubeRenderInfo:
    """
    Render the cube of a galaxy (see Renders.cube), of its components
    that emit lines, and keep it for the views of cubes (channel,
    spectrum and moments) at the path returned; with where the galaxy
    is for it and its rotation along its major axis. The render is
    cancelled if the client goes away (see RenderPool).
    """
    rendered = await server.renders.render(
        GalaxyCubeRequest(request), gone)
    cube = rendered.cube
    # Known, of a cube that is rendered
    assert cube.step is not None
    nchannels, ny, nx = cube.values.shape
    rotation = None if rendered.rotation is None \
        else RotationInfo.model_validate(
            rendered.rotation, from_attributes=True)
    return CubeRenderInfo(
        path=server.views.put(cube), shape=[nx, ny, nchannels],
        unit=cube.unit or '', step=cube.step,
        placement=PlacementInfo.model_validate(
            rendered.placement, from_attributes=True),
        rotation=rotation)


@router.post('/views/observed')
async def view_observed(
        server: ServerDep, request: ObservedRequest,
        gone: GoneDep) -> ObservedInfo:
    """
    Evaluate a galaxy through an observation of its project (by name, or
    its options), paired with a dataset if given (see Renders.observed),
    and keep its arrays (the model of each item, and the data and errors
    of the dataset, if any) for the views of cubes (channel, spectrum
    and moments), each at the path returned; with where the galaxy is
    for the observation. The render is cancelled if the client goes away
    (see RenderPool).
    """
    observed = await server.renders.render(request, gone)
    return _observed_info(server, observed)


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


@router.post('/views/setup-observed')
async def view_setup_observed(
        server: ServerDep, request: SetupObservedRequest,
        gone: GoneDep) -> ObservedInfo:
    """
    Evaluate a setup of a project of the given options (or of its file)
    at the starts of its parameters, as a fit evaluates it, through one
    of its observations (see Renders.setup_observed), or a part of its
    model alone: keep its arrays as /views/observed does, and return
    them with its merits.
    """
    observed = await server.renders.render(request, gone)
    return _observed_info(server, observed)


@router.post('/views/setup-fluxes')
async def view_setup_fluxes(
        server: ServerDep, request: SetupFluxesRequest,
        gone: GoneDep) -> FluxesInfo | None:
    """
    Return the fluxes of the light of the model of a setup of a project
    of the given options (or of its file), at the starts of its
    parameters, as one of its observations sees it
    (see Renders.setup_fluxes): of all of it, and of each line of each
    component; null of an observation without light in pixels on the
    sky.
    """
    fluxes = await server.renders.render(request, gone)
    return None if fluxes is None else FluxesInfo.model_validate(
        fluxes, from_attributes=True)


def _observed_info(server: Server, observed: Observed) -> ObservedInfo:
    """
    Keep the arrays of what an observation sees (see Renders.observed)
    for the views of cubes, and return them with where they are kept.
    """
    arrays = []
    for array in observed.arrays:
        nchannels, ny, nx = array.cube.values.shape
        arrays.append(ObservedArrayInfo(
            kind=array.kind, item=array.item,
            path=server.views.put(array.cube),
            shape=[nx, ny, nchannels], unit=array.unit,
            step=list(observed.step), rpix=list(observed.rpix)))
    placement = None if observed.placement is None \
        else PlacementInfo.model_validate(
            observed.placement, from_attributes=True)
    merits = None if observed.merits is None else MeritsInfo(
        reduced_chi2=_finite(observed.merits.reduced_chi2),
        observations=[
            ObservationMeritsInfo(label=label, reduced_chi2=_finite(chi2))
            for label, chi2 in observed.merits.observations])
    velocities = None if observed.velocities is None \
        else observed.velocities.tolist()
    rotation = None if observed.rotation is None \
        else RotationInfo.model_validate(
            observed.rotation, from_attributes=True)
    return ObservedInfo(
        type=observed.type, arrays=arrays, notes=observed.notes,
        lines=[line.name for line in observed.lines], rota=observed.rota,
        psf=observed.psf, placement=placement, rotation=rotation,
        merits=merits, parts=observed.parts, velocities=velocities,
        middle=observed.middle)


def _finite(value: float) -> float | None:
    """Return a number, or None if it is not finite (e.g. NaN)."""
    return float(value) if np.isfinite(value) else None


@router.get('/renders')
async def renders(server: ServerDep) -> list[RenderInfo]:
    """
    Return the renders that run long (see RenderPool), in the order they
    started; the events 'render' tell their changes.
    """
    return [RenderInfo.model_validate(r) for r in server.renders.running()]


@router.post('/renders/{id_}/cancel', status_code=status.HTTP_204_NO_CONTENT)
async def cancel_render(server: ServerDep, id_: str) -> None:
    """Cancel a render: drop it if it waits, and stop it if it runs."""
    server.renders.cancel(id_)
