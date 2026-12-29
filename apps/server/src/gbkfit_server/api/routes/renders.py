"""
The routes of the renders, each in a worker (see RenderPool). Arrays are
frames (see frames).
"""

import dataclasses
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel, Field

from gbkfit_server.api.dependencies import FRAME_RESPONSES, ServerDep
from gbkfit_server.processes import frames
from gbkfit_server.rendering.cube import CubeRenderInfo
from gbkfit_server.rendering.fit_curves import FitCurvesInfo
from gbkfit_server.rendering.observed import (
    MeritsInfo,
    ObservationMeritsInfo,
    ObservedArrayInfo,
    ObservedInfo,
)
from gbkfit_server.rendering.pool import RenderInfo
from gbkfit_server.scene.fluxes import FluxesInfo
from gbkfit_server.scene.placement import PlacementInfo
from gbkfit_server.scene.rotation import RotationInfo
from gbkfit_server.server import Server
from gbkfit_server.views.cube import Cube


__all__ = [
    'router'
]


router = APIRouter()


class SetupFluxesRequest(BaseModel):
    """
    A setup whose fluxes to give at the starts of its parameters
    (see Renders.setup_fluxes): as SetupRequest (without its options,
    as its file has it: e.g. the best fit of a run, its
    fit/restart.yaml), with the index of its observation that sees it.
    """
    path: str
    setup: dict[str, Any] | None = None
    observation: int = 0


class SetupCurvesRequest(BaseModel):
    """
    A setup whose curves to give at the starts of its parameters
    (see Renders.setup_curves): as SetupRequest, with the index of its
    galaxy whose they are.
    """
    path: str
    setup: dict[str, Any]
    galaxy: int = Field(0, ge=0)


class SetupObservedRequest(SetupFluxesRequest):
    """
    A setup to observe at the starts of its parameters
    (see Renders.setup_observed), with the part of its model whose light
    to see alone, by name (one of those of ObservedInfo; null: all of
    it).
    """
    part: str | None = None


class GalaxyVolumeRequest(BaseModel):
    """
    A galaxy to render in 3d (see Renders.volume): as
    GalaxyRenderRequest, but always face-on.
    """
    project: str
    galaxy: dict[str, Any]
    properties: dict[str, Any] = {}
    size: int = 96
    label: str | None = None


class GalaxyExtraRequest(BaseModel):
    """
    An extra output of a galaxy to render (see Renders.extra): as
    GalaxyRenderRequest, with the name and the ids of the output
    (see the list of a render of the galaxy).
    """
    project: str
    galaxy: dict[str, Any]
    properties: dict[str, Any] = {}
    name: str
    ids: dict[str, str] = {}
    view: Literal['sky', 'face-on', 'edge-on'] = 'sky'
    size: int = 160
    label: str | None = None


class GalaxyRenderRequest(BaseModel):
    """
    A galaxy to render (see Renders.galaxy): the project of its piece,
    its options (its files relative to the project), the values of its
    parameters (numbers, or lists of them for vectors; the defaults for
    those not given), how it is seen ('sky', 'face-on' or 'edge-on'),
    the pixels across, and the width and the centre of its field
    (arcsec; x and y as the model measures them), if given (by default,
    about the galaxy, and as wide as it); and what it is, for the
    pages that show the renders that run long (e.g. the name of its
    piece).
    """
    project: str
    galaxy: dict[str, Any]
    properties: dict[str, Any] = {}
    view: Literal['sky', 'face-on', 'edge-on'] = 'sky'
    size: int = 160
    field: float | None = None
    centre: tuple[float, float] | None = None
    label: str | None = None


class ObservedRequest(BaseModel):
    """
    A galaxy to observe (see Renders.observed): the project of its
    piece, its options and the values of its parameters (as a galaxy to
    render; the defaults for those not given, also of the observation),
    the observation of the project that sees it, by name, or its options
    (e.g. as it is edited), and the dataset it is paired with, if any (a
    piece of the project by name, or its options); a shift of the galaxy
    on the sky, if any (x, y; arcsec: e.g. as it is dragged in a
    picture; see Renders.observed); whether its model is given with the
    noise of the observation too, if it has one; and what the galaxy is,
    for the pages that show the renders that run long.
    """
    project: str
    galaxy: dict[str, Any]
    properties: dict[str, Any] = {}
    observation: str | dict[str, Any]
    dataset: str | dict[str, Any] | None = None
    shift: tuple[float, float] | None = None
    noise: bool = False
    label: str | None = None


class RunCurvesRequest(BaseModel):
    """
    A run whose curves to give (see Renders.run_curves): its folder,
    relative to the workspace, the index of its galaxy whose they are,
    and the most samples of its parameters of their bands.
    """
    run: str
    galaxy: int = Field(0, ge=0)
    samples: int = Field(100, ge=1, le=1000)


def _what(label: str | None) -> str:
    """Return what a render of a galaxy renders, for the pages."""
    return f"galaxy {label}" if label else "a galaxy"


@router.post('/views/galaxy', response_class=Response, responses=FRAME_RESPONSES)
async def view_galaxy(
        server: ServerDep, request: GalaxyRenderRequest,
        connection: Request) -> Response:
    """
    Render a galaxy of the options of a piece of a project at values of
    its parameters, through an ideal observation (see Renders.galaxy;
    over a field of a width and centre, if given): a frame of its maps
    (ny, nx; named 'light', 'velocity', 'vx', 'vy', 'dispersion' and
    '{component}/{map}'; NaN where there is no light), whose header has
    the size of the pixels (step, arcsec), the pixels across (size), the
    centre of its maps (x, y; arcsec), its systemic velocity (vsys;
    km/s, null without one), its curves (by name, with 'radius'; null
    where not defined), the problems of those that could not be drawn,
    and the scales of the components of its mass (masses,
    see MassScale). The render is cancelled if the client goes away
    (see RenderPool).
    """
    render = await server.renders.render('galaxy', dict(
        project=request.project, options=request.galaxy,
        properties=request.properties, view=request.view,
        size=request.size, field=request.field, centre=request.centre),
        f"{_what(request.label)}, {request.view}",
        connection.is_disconnected)
    header = dict(
        step=render.step, size=render.size, centre=render.centre,
        vsys=render.vsys, curves=render.curves, problems=render.problems,
        extras=render.extras,
        masses=[dataclasses.asdict(scale) for scale in render.masses])
    arrays = [(dict(name=name), data) for name, data in render.maps.items()]
    return Response(
        frames.array_frame(header, arrays),
        media_type='application/octet-stream')


@router.post(
    '/views/galaxy-volume', response_class=Response, responses=FRAME_RESPONSES)
async def view_galaxy_volume(
        server: ServerDep, request: GalaxyVolumeRequest,
        connection: Request) -> Response:
    """
    Render the light of a galaxy in 3d, face-on (see Renders.volume): a
    frame of one array, 'light' (nz, ny, nx), whose header has the size
    of its voxels across (step) and along z (depth_step; arcsec) and the
    voxel of its plane (zero). The render is cancelled if the client
    goes away (see RenderPool).
    """
    volume = await server.renders.render('volume', dict(
        project=request.project, options=request.galaxy,
        properties=request.properties, size=request.size),
        f"{_what(request.label)} in 3d", connection.is_disconnected)
    header = dict(
        step=volume.step, depth_step=volume.depth_step, zero=volume.zero)
    return Response(
        frames.array_frame(header, [(dict(name='light'), volume.values)]),
        media_type='application/octet-stream')


@router.post(
    '/views/galaxy-extra', response_class=Response, responses=FRAME_RESPONSES)
async def view_galaxy_extra(
        server: ServerDep, request: GalaxyExtraRequest,
        connection: Request) -> Response:
    """
    Render an extra output of the evaluation of a galaxy (see
    Renders.extra): a frame of one array, its values, whose header has
    its name, ids, title, description and unit, the size of its pixels
    across (step) and along its depth (depth_step; null without one),
    and the centre of its maps (x, y; arcsec). The render is cancelled
    if the client goes away (see RenderPool).
    """
    extra = await server.renders.render('extra', dict(
        project=request.project, options=request.galaxy,
        properties=request.properties, name=request.name, ids=request.ids,
        view=request.view, size=request.size),
        f"{_what(request.label)}, {request.name} {request.view}",
        connection.is_disconnected)
    header = dict(
        name=extra.name, ids=extra.ids, title=extra.title,
        description=extra.description, unit=extra.unit, step=extra.step,
        depth_step=extra.depth_step, centre=extra.centre)
    return Response(
        frames.array_frame(header, [(dict(name=extra.name), extra.values)]),
        media_type='application/octet-stream')


@router.post('/views/galaxy-cube')
async def view_galaxy_cube(
        server: ServerDep, request: GalaxyRenderRequest,
        connection: Request) -> CubeRenderInfo:
    """
    Render the cube of a galaxy (see Renders.cube), of its components
    that emit lines, and keep it for the views of cubes (channel,
    spectrum and moments) at the path returned; with where the galaxy
    is for it and its rotation along its major axis. The render is
    cancelled if the client goes away (see RenderPool).
    """
    rendered = await server.renders.render('cube', dict(
        project=request.project, options=request.galaxy,
        properties=request.properties, view=request.view,
        size=request.size),
        f"{_what(request.label)}, cube {request.view}",
        connection.is_disconnected)
    cube = rendered.cube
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
        connection: Request) -> ObservedInfo:
    """
    Evaluate a galaxy through an observation of its project (by name, or
    its options), paired with a dataset if given (see Renders.observed),
    and keep its arrays (the model of each item, and the data and errors
    of the dataset, if any) for the views of cubes (channel, spectrum
    and moments), each at the path returned; with where the galaxy is
    for the observation. The render is cancelled if the client goes away
    (see RenderPool).
    """
    seen = request.observation if isinstance(request.observation, str) \
        else "an observation"
    observed = await server.renders.render('observed', dict(
        project=request.project, options=request.galaxy,
        properties=request.properties, observation=request.observation,
        dataset=request.dataset, shift=request.shift, noise=request.noise),
        f"{_what(request.label)} through {seen}",
        connection.is_disconnected)
    return _observed_info(server, observed)


@router.post('/views/run-curves')
async def view_run_curves(
        server: ServerDep, request: RunCurvesRequest,
        connection: Request) -> FitCurvesInfo:
    """
    Return the curves of a galaxy of a run at its best fit, and their
    bands of the samples of its parameters, if it has any
    (see Renders.run_curves). The render is cancelled if the client goes
    away (see RenderPool).
    """
    curves = await server.renders.render('run_curves', dict(
        run=request.run, samples=request.samples, galaxy=request.galaxy),
        f"the curves of {request.run.split('/runs/')[-1]}",
        connection.is_disconnected)
    return FitCurvesInfo.model_validate(curves, from_attributes=True)


@router.post('/views/setup-curves')
async def view_setup_curves(
        server: ServerDep, request: SetupCurvesRequest,
        connection: Request) -> FitCurvesInfo:
    """
    Return the curves of a galaxy of a setup of a project of the given
    options at the starts of its parameters (see Renders.setup_curves).
    The render is cancelled if the client goes away (see RenderPool).
    """
    curves = await server.renders.render(
        'setup_curves', request.model_dump(),
        f"the curves of {request.path.rsplit('/', 1)[-1]}",
        connection.is_disconnected)
    return FitCurvesInfo.model_validate(curves, from_attributes=True)


@router.post('/views/setup-observed')
async def view_setup_observed(
        server: ServerDep, request: SetupObservedRequest,
        connection: Request) -> ObservedInfo:
    """
    Evaluate a setup of a project of the given options (or of its file)
    at the starts of its parameters, as a fit evaluates it, through one
    of its observations (see Renders.setup_observed), or a part of its
    model alone: keep its arrays as /views/observed does, and return
    them with its merits.
    """
    observed = await server.renders.render(
        'setup_observed', request.model_dump(),
        f"{request.path.rsplit('/', 1)[-1]} at its start",
        connection.is_disconnected)
    return _observed_info(server, observed)


@router.post('/views/setup-fluxes')
async def view_setup_fluxes(
        server: ServerDep, request: SetupFluxesRequest,
        connection: Request) -> FluxesInfo | None:
    """
    Return the fluxes of the light of the model of a setup of a project
    of the given options (or of its file), at the starts of its
    parameters, as one of its observations sees it
    (see Renders.setup_fluxes): of all of it, and of each line of each
    component; null of an observation without light in pixels on the
    sky.
    """
    fluxes = await server.renders.render(
        'setup_fluxes', request.model_dump(),
        f"the fluxes of {request.path.rsplit('/', 1)[-1]}",
        connection.is_disconnected)
    return None if fluxes is None else FluxesInfo.model_validate(
        fluxes, from_attributes=True)


def _observed_info(server: Server, observed: Any) -> ObservedInfo:
    """
    Keep the arrays of what an observation sees (see Renders.observed)
    for the views of cubes, and return them with where they are kept.
    """
    arrays = []
    for array in observed.arrays:
        values = array.values[(np.newaxis,) * (3 - array.values.ndim)]
        spectral = observed.velocities if array.values.ndim == 3 else None
        cube = Cube.of(
            values, spectral, 'km/s' if spectral is not None else None,
            record=array.record, lines=observed.lines)
        nchannels, ny, nx = values.shape
        arrays.append(ObservedArrayInfo(
            kind=array.kind, item=array.item, path=server.views.put(cube),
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
