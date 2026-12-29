"""
The routes of the API (version 1): thin, over the services of the
server. Paths are relative to its workspace. Arrays and the results of
sessions are frames (see gbkfit_server.services.frames). The routes of
the files run in threads (they block); those of the jobs, renders,
events and sessions in the event loop of their services.
"""

import asyncio
import dataclasses
import functools
import os
import tempfile
import urllib.parse
from collections.abc import AsyncIterator, Iterator
from typing import IO, Annotated, Any, Literal

import astropy.units
import numpy as np
from fastapi import (
    APIRouter,
    Body,
    Depends,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketException,
    status,
)
from fastapi.responses import (
    FileResponse,
    PlainTextResponse,
    StreamingResponse,
)
from fastapi.sse import EventSourceResponse, ServerSentEvent
from starlette.requests import HTTPConnection

import gbkfit
import gbkfit.config
import gbkfit.model
import gbkfit.project
from gbkfit.grid import (
    AIR_MIN_WAVELENGTH,
    DopplerConvention,
    Medium,
    SpectralKind,
    VelocityConvention,
    air_refractive_index,
)
from gbkfit.io import SpectralReading
from gbkfit_server.services import frames
from gbkfit_server.services.devices import devices as list_devices
from gbkfit_server.services.errors import (
    Failed,
    Invalid,
    NotFound,
    input_errors,
)
from gbkfit_server.services.server import Server
from gbkfit_server.services.sessions import Latest
from gbkfit_server.services.views import Cube, Reading
from gbkfit_server.services.workspace import rest_text

from .models import (
    ArrayInfo,
    CatalogueLine,
    ChangeInfo,
    ChangesRequest,
    CheckRequest,
    CheckResult,
    ComponentPartInfo,
    ComponentType,
    CopyRequest,
    CubeRenderInfo,
    DatasetGivesInfo,
    DatasetGivesRequest,
    DatasetMapRequest,
    DatasetMomentsRequest,
    DatasetPictureInfo,
    DatasetPictureRequest,
    DatasetRequest,
    DeviceInfo,
    FitCurvesInfo,
    FittedRunInfo,
    FitterKindInfo,
    FitterRequest,
    FluxesInfo,
    FolderInfo,
    GalaxyExtraRequest,
    GalaxyInfo,
    GalaxyRenderRequest,
    GalaxyRequest,
    GalaxyValuesRequest,
    GalaxyVolumeRequest,
    HeaderInfo,
    ImportRequest,
    JobInfo,
    JobRequest,
    LensInfo,
    LensRequest,
    LensViewInfo,
    LensViewRequest,
    LSFRequest,
    LSFViewInfo,
    MeritsInfo,
    ObservationInfo,
    ObservationMeritsInfo,
    ObservationRequest,
    ObservedArrayInfo,
    ObservedInfo,
    ObservedRequest,
    PartInfo,
    PartRequest,
    PieceContent,
    PieceFolder,
    PieceReference,
    PieceRename,
    PieceRequest,
    PlacementInfo,
    PreferencesInfo,
    PreparationInfo,
    Problem,
    ProfilesView,
    ProjectInfo,
    ProjectRename,
    ProjectRequest,
    PSFRequest,
    PSFViewInfo,
    RecipeInfo,
    RenderInfo,
    RotationInfo,
    RunCurvesRequest,
    RunInfo,
    RunningInfo,
    SamplingInfo,
    SessionInfo,
    SessionRequest,
    SetupCurvesRequest,
    SetupFluxesRequest,
    SetupInfo,
    SetupObservedRequest,
    SetupRequest,
    SpectrumView,
    WorkspaceInfo,
)


__all__ = [
    'router'
]


router = APIRouter()


def _server(connection: HTTPConnection) -> Server:
    """Return the server of the app (see create_app)."""
    return connection.app.state.server


ServerDep = Annotated[Server, Depends(_server)]


def _reading(
        spectral_rest: str | None = None,
        spectral_convention: DopplerConvention | None = None,
        spectral_kind: SpectralKind | None = None,
        spectral_unit: str | None = None,
        spectral_medium: Medium | None = None,
        unit: str | None = None,
        plane: Annotated[int | None, Query(ge=0)] = None
) -> Reading:
    """
    Return how a cube of a file is read, as a dataset of it reads it
    (see Reading), of the query: spectral_*, the option spectral of the
    dataset (see SpectralReading; the library says which values it
    takes), e.g. spectral_rest='6562.8 Angstrom' or
    spectral_kind='air_wavelength'; unit, the unit of the values, which
    replaces that of the header (e.g. 'Jy/beam' for a BUNIT 'JY/BEAM',
    which is not a unit); and plane, the image read of an array of
    several (from 0; see ArrayInfo.planes).
    """
    return Reading(SpectralReading(
        rest=spectral_rest, convention=spectral_convention,
        kind=spectral_kind, unit=spectral_unit, medium=spectral_medium),
        unit, plane)


ReadingDep = Annotated[Reading, Depends(_reading)]

# The responses of frames of arrays
_FRAME = {200: {'content': {'application/octet-stream': {}}}}


@router.get('/workspace')
def workspace(server: ServerDep) -> WorkspaceInfo:
    """Return the folder that the server serves."""
    folder = server.workspace.root
    return WorkspaceInfo(
        folder=folder, name=os.path.basename(folder) or folder,
        is_project=server.workspace.is_project)


@router.get('/projects')
def projects(server: ServerDep) -> list[str]:
    """List the paths of the projects of the workspace."""
    return server.workspace.projects()


@router.post('/projects', status_code=status.HTTP_201_CREATED)
def create_project(server: ServerDep, request: ProjectRequest) -> ProjectInfo:
    """Create a project, with the folders of its pieces."""
    return ProjectInfo.model_validate(
        server.workspace.create_project(request.path), from_attributes=True)


@router.post('/pieces', status_code=status.HTTP_201_CREATED)
def create_piece(server: ServerDep, request: PieceRequest) -> str:
    """
    Create a piece (or a setup) of a project, with its content or from
    its template; return its path.
    """
    return server.workspace.create_piece(
        request.project, request.folder, request.name, request.content)


@router.get('/pieces/{path:path}')
def piece(server: ServerDep, path: str) -> dict[str, Any]:
    """Return a piece (or a setup) of a project: its options."""
    return server.workspace.piece(path)


@router.get('/projects/{path:path}')
def project(server: ServerDep, path: str) -> ProjectInfo:
    """
    Return a project: its pieces, setups and runs, which are followed
    from then on (see events).
    """
    info = server.workspace.project(path)
    server.runs.watch(path)
    return ProjectInfo.model_validate(info, from_attributes=True)


@router.patch('/projects/{path:path}')
def rename_project(
        server: ServerDep, path: str, request: ProjectRename) -> ProjectInfo:
    """
    Move a project to another folder of the workspace; not while jobs of
    it are queued, or a run of it is running.
    """
    _idle(server, path)
    return ProjectInfo.model_validate(
        server.workspace.rename_project(path, request.path),
        from_attributes=True)


@router.delete('/projects/{path:path}', status_code=status.HTTP_204_NO_CONTENT)
def delete_project(server: ServerDep, path: str) -> None:
    """
    Delete a project and all its files (its data and runs too); not
    while jobs of it are queued, or a run of it is running.
    """
    _idle(server, path)
    server.workspace.delete_project(path)


@router.post('/migrations', status_code=status.HTTP_201_CREATED)
def migrate_project(server: ServerDep, request: ProjectRequest) -> str:
    """
    Update a project made with an older GBKFIT to the current format, in
    place; return the path of a copy of it as it was, made beside it.
    Not while jobs of it are queued, or a run of it is running.
    """
    _idle(server, request.path)
    return server.workspace.migrate_project(request.path)


def _idle(server: Server, path: str) -> None:
    """Raise Invalid if jobs of a folder are queued or running."""
    if busy := server.jobs.busy(path):
        raise Invalid(
            f"'{path}' has {len(busy)} job(s) queued or running; stop them "
            f"first")


@router.patch('/pieces/{path:path}')
def rename_piece(server: ServerDep, path: str, request: PieceRename) -> str:
    """
    Rename a piece (or a setup) of a project, and the pieces and setups
    that name it with it, and a setup with its runs; return its new
    path. Not while jobs of a setup are queued or running.
    """
    _idle(server, path)
    return server.workspace.rename_piece(path, request.name)


@router.post('/copies', status_code=status.HTTP_201_CREATED)
def copy_piece(server: ServerDep, request: CopyRequest) -> PieceReference:
    """
    Copy a piece (or a setup) of a project under a new name (e.g.
    disk_copy), with the values of the parameters of a galaxy or a lens,
    and without the runs of a setup; return the copy.
    """
    folder, name = server.workspace.copy_piece(request.path)
    return PieceReference(folder=folder, name=name)


@router.put('/pieces/{path:path}', status_code=status.HTTP_204_NO_CONTENT)
def update_piece(
        server: ServerDep,
        path: str,
        content: Annotated[dict[str, Any], Body()]
) -> None:
    """
    Write the content of a piece (or a setup) of a project: its options
    that change (its comments stay).
    """
    server.workspace.update_piece(path, content)


@router.delete('/pieces/{path:path}', status_code=status.HTTP_204_NO_CONTENT)
def delete_piece(server: ServerDep, path: str, runs: bool = False) -> None:
    """
    Delete a piece (or a setup) of a project; the pieces and setups that
    name it still do (see references), and its files of data stay, as do
    the runs of a setup, unless they are to go with it (runs). Not while
    jobs of a setup are queued or running.
    """
    _idle(server, path)
    server.workspace.delete_piece(path, runs)


@router.get('/references/{path:path}')
def references(server: ServerDep, path: str) -> list[PieceReference]:
    """
    Return the pieces and setups of a project that name one of its
    pieces.
    """
    return [
        PieceReference.model_validate(reference)
        for reference in server.workspace.references(path)]


@router.get('/folders/{path:path}')
def folder(server: ServerDep, path: str) -> FolderInfo:
    """
    Return a folder: its folders and its files ('.': the workspace).
    """
    return FolderInfo.model_validate(
        server.workspace.folder(path), from_attributes=True)


@router.get('/describe/{path:path}')
def describe(
        server: ServerDep, path: str, reading: ReadingDep,
        stated: Annotated[list[str] | None, Query()] = None
) -> list[ArrayInfo]:
    """
    Describe a file of data from its headers, without reading its data:
    each of its arrays (see ArrayInfo), and what a dataset of it refuses
    or needs given, its spectral axis and its unit read so
    (see _reading; of a plane, each array that has it as that image of
    it); stated, the options of the grid that the dataset
    states (e.g. 'step', 'rpix' or 'spectral.rval'), which its headers
    need not have.
    """
    return [
        ArrayInfo.model_validate(array)
        for array in server.workspace.describe(
            path, reading.spectral, reading.unit, stated or (),
            reading.plane)]


@router.post('/datasets/check')
def check_dataset(server: ServerDep, request: DatasetRequest) -> list[Problem]:
    """
    Check how the files of a dataset of the options of a piece of a
    project fit together, from their headers alone, without reading
    their data (e.g. errors of another shape than their data): its
    problems, each at the path of its option (see gbkfit's check_files).
    """
    return [
        Problem.model_validate(problem)
        for problem in server.workspace.check_dataset(
            request.project, request.dataset)]


@router.post('/datasets/check-values')
def check_dataset_values(
        server: ServerDep, request: DatasetRequest) -> list[Problem]:
    """
    Check the values of a dataset of the options of a piece of a
    project, which are read, for one whose files have no errors
    (see check_dataset; e.g. a cube with a continuum): its problems,
    each at the path of its option (see gbkfit's check_values).
    """
    return [
        Problem.model_validate(problem)
        for problem in server.workspace.check_dataset_values(
            request.project, request.dataset)]


@router.get('/fitted/{project:path}')
def fitted_runs(server: ServerDep, project: str) -> list[FittedRunInfo]:
    """
    Return the runs of the fits of a project, newest first, each with
    the datasets that it fitted (see Comparisons.fitted): what a
    comparison can compare.
    """
    return [
        FittedRunInfo.model_validate(run, from_attributes=True)
        for run in server.comparisons.fitted(project)]


@router.post('/datasets/picture')
def dataset_picture(
        server: ServerDep, request: DatasetPictureRequest
) -> DatasetPictureInfo:
    """
    Draw a dataset of a project small (see Datasets.picture): of a cube,
    its light summed over its channels; of maps, its velocities, if it
    has them, else its first map.
    """
    return DatasetPictureInfo.model_validate(
        server.datasets.picture(
            request.project, request.dataset, request.size),
        from_attributes=True)


@router.post(
    '/datasets/map', response_class=Response, responses=_FRAME)
def dataset_map(server: ServerDep, request: DatasetMapRequest) -> Response:
    """
    Return a map of a dataset of a project as a fit has it (see
    Datasets.map): a frame of one array, by the name of its item (ny,
    nx; NaN where a value is left out), whose header has its unit.
    """
    values, unit = server.datasets.map(
        request.project, request.dataset, request.item)
    return Response(
        frames.array_frame(
            dict(unit=unit), [(dict(name=request.item), values)]),
        media_type='application/octet-stream')


@router.post(
    '/datasets/moments', response_class=Response, responses=_FRAME)
def dataset_moments(
        server: ServerDep, request: DatasetMomentsRequest) -> Response:
    """
    Return the quick moment maps of a dataset of a cube of a project, as
    a fit has it (see Datasets.moments), as a frame of arrays (ny, nx)
    named so (as /views/moments), whose header says whether they are of
    all the voxels the dataset keeps, whatever the signal-to-noise
    ratio, as these are its signal alone (is_signal_alone; e.g. by the
    mask of its light).
    """
    moments = server.datasets.moments(
        request.project, request.dataset, request.snr, request.method,
        request.channels)
    return Response(
        frames.array_frame(
            dict(is_signal_alone=moments.is_signal_alone),
            [(dict(name=name), data) for name, data in moments.maps.items()]),
        media_type='application/octet-stream')


@router.get('/header/{path:path}')
def header(
        server: ServerDep, path: str, hdu: int | str | None = None
) -> HeaderInfo:
    """
    Return the header of an HDU of a file of data, as it is in the file
    (one header per HDU: the data and the errors of one file have each
    their own): of the HDU given, its index or its name (EXTNAME), or by
    default the first with data.
    """
    return HeaderInfo(cards=server.workspace.header(path, hdu))


@router.post('/piece-text', response_class=PlainTextResponse)
def piece_text(request: PieceContent) -> str:
    """
    Return the text of a piece of its options (e.g. of a dataset, to
    copy it), as a project writes it: YAML in block style.
    """
    return gbkfit.config.config_text(request.content)



@router.get(
    '/views/channel/{path:path}', response_class=Response, responses=_FRAME)
def view_channel(
        server: ServerDep, path: str, hdu: int, channel: int,
        reading: ReadingDep
) -> Response:
    """
    Return a channel of a cube (an array of a file of data, in the
    orientation of the model, its spectral axis read so, see _reading)
    as a frame of one array (ny, nx), with the number of channels of the
    cube, the coordinate of the channel along the spectral axis and its
    unit (null if unknown; see SpectrumView), the range of the values of
    the cube for colours, and the least and the greatest of its values
    (extent; null if it has none).
    """
    cube = server.views.cube(path, hdu, reading)
    plane = server.views.channel(path, hdu, channel, reading)
    spectral = None if cube.spectral is None \
        else float(cube.spectral[channel])
    header = dict(
        path=path, hdu=hdu, channel=channel,
        nchannels=cube.values.shape[0], spectral=spectral, unit=cube.unit,
        range=list(cube.range),
        extent=None if cube.extent is None else list(cube.extent))
    return Response(
        frames.array_frame(header, [({}, plane)]),
        media_type='application/octet-stream')


@router.get('/views/spectrum/{path:path}')
def view_spectrum(
        server: ServerDep, path: str, hdu: int, reading: ReadingDep,
        x: int | None = None, y: int | None = None, x0: int | None = None,
        x1: int | None = None, y0: int | None = None, y1: int | None = None,
        errors: Literal['sigma', 'variance', 'inverse_variance']
        | None = None
) -> SpectrumView:
    """
    Return the spectrum of a pixel (x, y) of a cube, or its total
    spectrum (the sum of its pixels in each channel): of all of them, or
    of a region (x0 to x1, y0 to y1, inclusive); of a cube of errors of
    a kind (errors), the error of that sum; its spectral axis read so
    (see _reading).
    """
    region = None if None in (x0, x1, y0, y1) else (x0, x1, y0, y1)
    values = server.views.spectrum(path, hdu, x, y, region, reading, errors)
    cube = server.views.cube(path, hdu, reading)
    return SpectrumView(
        values=_listed(values),
        spectral=None if cube.spectral is None else cube.spectral.tolist(),
        unit=cube.unit)


@router.get(
    '/views/moments/{path:path}', response_class=Response, responses=_FRAME)
def view_moments(
        server: ServerDep, path: str, hdu: int, reading: ReadingDep,
        snr: float = 5,
        method: Literal['moments', 'gauss_hermite'] = 'moments',
        data: str | None = None, line: str | None = None,
        error: str | None = None,
        c0: int | None = None, c1: int | None = None
) -> Response:
    """
    Return the quick moment maps of a cube (NaN where they are not
    defined) as a frame of arrays (ny, nx), named so, of the voxels of
    the mask of its signal grown from seeds of signal-to-noise ratio snr
    (0: of all of them), or, of the model of the data of the cube at the
    path data, if given, where the data or the model has signal
    (see model_moments_of): measured as moments, its flux, velocity,
    dispersion, skewness and kurtosis; or of a Gauss-Hermite series
    fitted to each spectrum, its h3 and h4. The noise is that of the
    cube at the path error, if given, else measured. Its spectral axis
    is read so (see _reading): its channels must be velocities; all of
    them, or from c0 to c1 (inclusive), if given. Of a cube of an
    observation, they are about one of its lines, by name, if given (see
    ObservedInfo).
    """
    channels = None if c0 is None or c1 is None else (c0, c1)
    maps = server.views.moments(
        path, hdu, snr, method, reading, data, line, error, channels)
    arrays = [(dict(name=name), data) for name, data in maps.items()]
    return Response(
        frames.array_frame(dict(path=path, hdu=hdu), arrays),
        media_type='application/octet-stream')


@router.get('/views/profiles')
def view_profiles(
        server: ServerDep, data: str, model: str, error: str | None = None,
        snr: float = 5
) -> ProfilesView:
    """
    Return the global profiles of the data of an observation and its
    model, and the error of that of the data, if given: cubes of one
    shape, each at its path (its array 0, e.g. of
    /views/setup-observed), summed over the pixels of the footprint of
    the signal of the data (its mask grown from seeds of signal-to-noise
    ratio snr, in any channel; see Views.profiles), with the coordinates
    of the channels.
    """
    profiles = server.views.profiles(data, model, error, snr)
    return ProfilesView(
        data=_listed(profiles.data), model=_listed(profiles.model),
        error=None if profiles.error is None else _listed(profiles.error),
        npixels=profiles.npixels,
        spectral=None if profiles.spectral is None
        else profiles.spectral.tolist(),
        unit=profiles.unit)


def _listed(values: np.ndarray) -> list[float | None]:
    """Return values as a list, None where they are not finite."""
    return [float(v) if np.isfinite(v) else None for v in values]


@router.get(
    '/views/fits/{path:path}', response_class=Response,
    responses={200: {'content': {'application/fits': {}}}})
def view_fits(
        server: ServerDep, path: str, kind: str = 'model'
) -> Response:
    """
    Return a cube kept of an array of an observation (e.g. the model of
    /views/setup-observed) as a FITS file, as the observation records
    it, with its world coordinates, and the provenance of a product of
    the kind (see Views.fits).
    """
    return Response(
        server.views.fits(path, kind), media_type='application/fits')


@router.get(
    '/views/pv/{path:path}', response_class=Response, responses=_FRAME)
def view_pv(
        server: ServerDep, path: str, hdu: int, pa: float,
        reading: ReadingDep, x: float | None = None, y: float | None = None,
        width: int = 1
) -> Response:
    """
    Return the position-velocity diagram of a cube along a slit through
    the pixel (x, y; by default its centre) at the position angle pa
    (degrees, as the posa of the models), of the width (pixels;
    see Views.pv): a frame of one array, 'pv' (channels, positions; NaN
    where the slit has no pixel), whose header has the positions (pixels
    from the centre, positive towards pa), the coordinates of the
    channels and their unit (none without them), and the size of the
    pixels of the cube (arcsec; none if not known); its spectral axis
    read so (see _reading).
    """
    centre = None if x is None or y is None else (x, y)
    diagram = server.views.pv(path, hdu, pa, centre, width, reading)
    cube = server.views.cube(path, hdu, reading)
    header = dict(
        positions=diagram.positions.tolist(),
        spectral=diagram.velocities.tolist(),
        unit=cube.unit if cube.spectral is not None else None,
        step=cube.step)
    return Response(
        frames.array_frame(
            header, [(dict(name='pv'), diagram.data.astype(np.float32))]),
        media_type='application/octet-stream')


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


@router.post('/parameters')
def galaxy_parameters(server: ServerDep, request: GalaxyRequest) -> GalaxyInfo:
    """
    Describe a galaxy of the options of a piece of a project, as the
    library does without devices: the parameters it has, its problems,
    and its scale.
    """
    return GalaxyInfo.model_validate(
        server.galaxies.describe(request.project, request.galaxy),
        from_attributes=True)


@router.post('/galaxies/check-values')
def check_galaxy_values(
        server: ServerDep, request: GalaxyValuesRequest) -> list[Problem]:
    """
    Check the options of a galaxy of a piece of a project at the values
    of its parameters (e.g. a largest height that cuts the density of a
    disk): its problems, each at the path of its option (see gbkfit's
    Galaxy.value_problems).
    """
    return [
        Problem.model_validate(problem)
        for problem in server.galaxies.check_values(
            request.project, request.galaxy, request.properties)]


@router.post('/lenses/describe')
def lens_parameters(server: ServerDep, request: LensRequest) -> LensInfo:
    """
    Describe a lens of the options of a piece of a project: its
    parameters (by the names of the lens) and its problems.
    """
    return LensInfo.model_validate(
        server.lenses.describe(request.project, request.lens),
        from_attributes=True)


@router.post('/observations/describe')
def describe_observation(
        server: ServerDep, request: ObservationRequest) -> ObservationInfo:
    """
    Describe an observation of a project alone, without data, as the
    library does: its problems, each at the path of its option (see
    gbkfit's describe_observation), and what it takes from the data of a
    fit (see ObservationInfo). The problems of the data it is paired
    with are of the setups that pair them (see /setups/describe).
    """
    return ObservationInfo.model_validate(
        server.observations.describe(request.project, request.observation),
        from_attributes=True)


@router.post('/observations/sampling')
def observation_sampling(
        server: ServerDep, request: ObservationRequest) -> SamplingInfo:
    """
    Return the sampling of an observation of the options of a piece of a
    project alone (with the pieces it names): its field on the sky (its
    centre as the model measures positions, which galaxies are placed
    by, and its size), its slit or its regions, and its channels, as far
    as the library can make it (see Observations.sampling).
    """
    return SamplingInfo.model_validate(
        server.observations.sampling(request.project, request.observation),
        from_attributes=True)


@router.post('/observations/of-dataset')
def observation_of_dataset(
        server: ServerDep, request: DatasetGivesRequest) -> DatasetGivesInfo:
    """
    Return what a dataset gives an observation of a type (by default
    that of such data), to copy into it (e.g. a mock observation like
    those data, without them): the options of its sampling and the
    Gaussian of its beam (see Observations.of_dataset).
    """
    return DatasetGivesInfo.model_validate(
        server.observations.of_dataset(
            request.project, request.dataset, request.type),
        from_attributes=True)


@router.post('/observations/parts/describe')
def describe_part(server: ServerDep, request: PartRequest) -> PartInfo:
    """
    Describe a part that observations share (a PSF, an LSF or a noise)
    of the options of a piece of a project: its problems, each at the
    path of its option, and the units of the widths of an LSF.
    """
    return PartInfo.model_validate(
        server.observations.describe_part(
            request.project, request.family, request.part),
        from_attributes=True)


@router.get('/fitters')
def fitter_kinds(server: ServerDep) -> list[FitterKindInfo]:
    """
    Return the kinds of fitters of the library, as each declares itself
    (see the library's FitterInfo): what it is and gives, what it needs,
    whether it evaluates points in batches, and what the free elements
    of its fits take.
    """
    return [
        FitterKindInfo.model_validate(kind, from_attributes=True)
        for kind in server.fitters.kinds()]


@router.post('/fitters/describe')
def fitter_problems(
        server: ServerDep, request: FitterRequest) -> list[Problem]:
    """
    Describe a fitter of the options of a piece of a project: its
    problems, each at the path of its option.
    """
    return [
        Problem.model_validate(problem)
        for problem in server.fitters.describe(
            request.project, request.fitter)]


@router.post('/views/lens')
def view_lens(server: ServerDep, request: LensViewRequest) -> LensViewInfo:
    """
    Return what a lens makes of a source behind it: its deflection over
    a field, its critical curves and its caustics.
    """
    view = server.lenses.view(
        request.project, request.lens, request.properties, request.size,
        request.half, request.centre, request.hidden)
    return LensViewInfo.model_validate(view, from_attributes=True)


def _what(label: str | None) -> str:
    """Return what a render of a galaxy renders, for the pages."""
    return f"galaxy {label}" if label else "a galaxy"


@router.post('/views/galaxy', response_class=Response, responses=_FRAME)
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
    '/views/galaxy-volume', response_class=Response, responses=_FRAME)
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
    '/views/galaxy-extra', response_class=Response, responses=_FRAME)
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


@router.post('/setups/describe')
def setup_description(server: ServerDep, request: SetupRequest) -> SetupInfo:
    """
    Describe a setup of a project of the given options (e.g. as it is
    edited), as the library does without devices: its parameters, each
    with the properties its layers give it and the file of the layer
    that does, its problems, and the errors of the data of each of its
    observations, as its fits count them.
    """
    return SetupInfo.model_validate(
        server.setups.describe(request.path, request.setup),
        from_attributes=True)


@router.post('/setups/changes')
def setup_changes(
        server: ServerDep, request: ChangesRequest
) -> list[ChangeInfo] | None:
    """
    Return what changed in the recipe of a setup (its file as saved,
    with the pieces it names in place), or of a run (as it ran), since
    another run (one that waits: as its job was submitted); null if
    either cannot be read.
    """
    waiting = next(
        (job for job in server.jobs.all() if job.id == request.since), None)
    changes = server.setups.changes(request.path, request.since) \
        if waiting is None else server.setups.changes(
            request.path, waiting.options['config'], waiting.texts)
    return None if changes is None else [
        ChangeInfo.model_validate(change, from_attributes=True)
        for change in changes]


@router.get('/recipes/{path:path}')
def recipe(server: ServerDep, path: str) -> RecipeInfo:
    """
    Return what the recipe of a setup is exported with (its file, as
    saved; see /recipe-zips): its name, and the files that it names.
    """
    return RecipeInfo.model_validate(
        server.recipes.recipe(path), from_attributes=True)


@router.get(
    '/recipe-zips/{path:path}', response_class=StreamingResponse,
    responses={200: {'content': {'application/zip': {}}}})
def recipe_zip(
        server: ServerDep, path: str, files: bool = True
) -> StreamingResponse:
    """
    Return the recipe of a setup as a zip that runs on another computer
    (see Recipe.write_zip): its configuration, with the files that it
    names, if so asked. It is made on the disk: the files can be large.
    """
    exported = server.recipes.recipe(path)
    # Closed once it is sent
    stream = tempfile.TemporaryFile()  # noqa: SIM115
    exported.write_zip(stream, files)
    size = stream.tell()
    stream.seek(0)
    name = urllib.parse.quote(f'{exported.name}.zip')
    return StreamingResponse(
        _blocks(stream), media_type='application/zip', headers={
            'Content-Length': str(size),
            'Content-Disposition': f"attachment; filename*=UTF-8''{name}"})


def _blocks(stream: IO[bytes]) -> Iterator[bytes]:
    """Yield the bytes of a stream in blocks of 1 MiB, and close it."""
    with stream:
        while block := stream.read(1 << 20):
            yield block


@router.get('/devices')
def devices() -> list[DeviceInfo]:
    """
    Return the devices of the machine that evaluate models: its
    processor, then its graphics cards that can be used, with their free
    memory now.
    """
    return [
        DeviceInfo.model_validate(device, from_attributes=True)
        for device in list_devices()]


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


@router.get('/schema')
def config_schema() -> dict[str, Any]:
    """
    Return the JSON Schema of the configurations of GBKFIT, from the
    options of the library (see gbkfit.schema): the forms of the pieces
    are made of it.
    """
    return _schema()


@router.get('/piece-folders')
def piece_folders() -> list[PieceFolder]:
    """
    Return the folders of the pieces and setups of projects, each with
    the family of its pieces in the schema, if any (see the route
    /schema).
    """
    return [
        PieceFolder(name=folder, family=gbkfit.project.piece_family(folder))
        for folder in gbkfit.project.FOLDERS]


@router.get('/lines')
def catalogue_lines(
        unit: str | None = None, medium: Medium | None = None,
        near: str | None = None
) -> list[CatalogueLine]:
    """
    Return the emission lines of the catalogue of GBKFIT, which
    emissions name and a spectral axis of wavelengths or frequencies
    takes the rest of; if given, with their rests in the unit of such an
    axis and the medium of its wavelengths (vacuum by default), and
    their velocities from a rest of it (near, e.g. '6562.8 Angstrom',
    in that medium; see CatalogueLine).

    Raises
    ------
    Invalid
        If the unit is not one of wavelengths or frequencies, or near is
        not a rest of them (see gbkfit's make_rest).
    """
    with input_errors(str):
        in_unit = None if unit is None else astropy.units.Unit(unit)
        convention = None if near is None else VelocityConvention(
            near, medium)
    if in_unit is not None \
            and in_unit.physical_type not in ('length', 'frequency'):
        raise Invalid(
            f"the unit of the rests must be one of wavelengths or "
            f"frequencies; it is {unit!r}")
    catalogue = gbkfit.model.LineCatalogue()
    return [
        _catalogue_line(catalogue.line(name), in_unit, medium, convention)
        for name in catalogue.names()]


def _catalogue_line(
        line: Any, unit: astropy.units.UnitBase | None,
        medium: Medium | None, near: VelocityConvention | None
) -> CatalogueLine:
    """
    Return a line of the catalogue (see CatalogueLine), with its rest in
    a unit and medium, and its velocity from a rest, if given.
    """
    rest = line.rest()
    value = None
    if unit is not None and unit.physical_type == rest.unit.physical_type:
        if medium != Medium.AIR or rest.unit.physical_type != 'length':
            value = rest.to_value(unit)
        elif (metres := rest.to_value('m')) >= AIR_MIN_WAVELENGTH:
            air = metres / air_refractive_index(metres)
            value = (air * astropy.units.m).to_value(unit)
    velocity = None if near is None else float(near.velocity_at(
        rest.to_value(astropy.units.Hz, astropy.units.spectral())))
    return CatalogueLine(
        name=line.name(), rest=rest_text(rest), value=value,
        velocity=velocity)


@router.get('/components')
def component_types() -> dict[str, ComponentType]:
    """
    Return each type of component, by its type, in the order of the
    library (see ComponentType): its parts, and the traits it takes
    (see Component.trait_table). The schema has the options of each
    type, with their titles; and every type of each kind of trait, as
    the library reads them, of which a component takes some.
    """
    registered = gbkfit.model.component_parser.registered_classes()
    types = {}
    for type_, cls in registered.items():
        table = cls.trait_table()
        types[type_] = ComponentType(
            role=cls.role_name, role_title=cls.role_title,
            shape=cls.shape_name, shape_title=cls.shape_title,
            parts=[
                ComponentPartInfo(option=part.option, heights=part.heights)
                for part in cls.parts()],
            traits={} if table is None else {
                kind: [trait.type() for trait in classes]
                for kind, classes in table.classes.items()},
            directions=[] if table is None else list(table.directions),
            dispersion_directions=[] if table is None
            else list(table.dispersion_directions))
    return types


@functools.cache
def _schema() -> dict[str, Any]:
    """Return the JSON Schema of the configurations (once)."""
    return gbkfit.schema()


@router.post('/imports', status_code=status.HTTP_201_CREATED)
def import_data(server: ServerDep, request: ImportRequest) -> str:
    """
    Copy a file of data of the workspace into a project; return the path
    of the copy (that of the same file if it has one).
    """
    return server.workspace.import_data(request.project, request.path)


@router.post(
    '/uploads', status_code=status.HTTP_201_CREATED,
    openapi_extra={'requestBody': {
        'required': True,
        'content': {'application/octet-stream': {}}}})
async def upload_data(
        server: ServerDep, request: Request, project: str, name: str
) -> str:
    """
    Write a file of data sent in the body (e.g. from the computer of the
    page) into a project, by its name; return its path (that of the same
    file if it has one).
    """
    return await server.workspace.receive_data(
        project, name, request.stream())


@router.get('/files/{path:path}', response_class=PlainTextResponse)
def read_file(server: ServerDep, path: str) -> str:
    """Return the text of a file (e.g. a piece or a setup)."""
    return server.workspace.read_text(path)


@router.put('/files/{path:path}', status_code=status.HTTP_204_NO_CONTENT)
def write_file(
        server: ServerDep,
        path: str,
        text: Annotated[str, Body(media_type='text/plain')] = ''
) -> None:
    """
    Write the text of a file, and its folders; no text (an empty body)
    writes an empty file (e.g. notes cleared).
    """
    server.workspace.write_text(path, text)


@router.get(
    '/raw/{path:path}', response_class=FileResponse,
    responses={200: {'content': {'application/octet-stream': {}}}})
def raw(server: ServerDep, path: str) -> FileResponse:
    """
    Return a file as it is, of the type of its name (e.g. a figure, to
    show in a page with the token in the query).
    """
    return FileResponse(server.workspace.file(path))


@router.post('/check')
async def check(server: ServerDep, request: CheckRequest) -> CheckResult:
    """
    Check the text of a file (e.g. as it is edited) as its task would:
    a configuration itself, a piece of a project in the setups that name
    it; and return its problems, by line.
    """
    return CheckResult.model_validate(dict(
        diagnostics=await server.checks.check(request.path, request.text)))


@router.get('/runs/{path:path}')
def run(server: ServerDep, path: str) -> RunInfo:
    """Return a run: its manifest."""
    return RunInfo.model_validate(server.workspace.run(path))


@router.delete('/runs/{path:path}', status_code=status.HTTP_204_NO_CONTENT)
def delete_run(server: ServerDep, path: str) -> None:
    """
    Delete a run of a project, with all its files; the comparisons that
    name it lose it. Not while it runs.
    """
    _idle(server, path)
    server.workspace.delete_run(path)


@router.get(
    '/arrays/{path:path}', response_class=Response,
    responses={200: {'content': {'application/octet-stream': {}}}})
def array(server: ServerDep, path: str, plane: int | None = None) -> Response:
    """
    Return the data of a FITS file, or one plane of them (along their
    first axis), as a frame of one array (float32).
    """
    data = server.workspace.array(path, plane)
    return Response(
        frames.array_frame(dict(path=path, plane=plane), [({}, data)]),
        media_type='application/octet-stream')


@router.get('/jobs')
async def jobs(server: ServerDep) -> list[JobInfo]:
    """List the jobs, oldest first."""
    return [JobInfo.model_validate(job.info()) for job in server.jobs.all()]


@router.post('/jobs', status_code=status.HTTP_201_CREATED)
async def submit_job(server: ServerDep, request: JobRequest) -> JobInfo:
    """Queue a job, which starts when there is room."""
    job = server.jobs.submit(request.task, request.options, request.preview)
    return JobInfo.model_validate(job.info())


@router.get('/jobs/{id_}')
async def job(server: ServerDep, id_: str) -> JobInfo:
    """Return a job."""
    return JobInfo.model_validate(server.jobs.get(id_).info())


@router.post('/jobs/{id_}/stop')
async def stop_job(server: ServerDep, id_: str) -> JobInfo:
    """
    Stop a job: cancel it if queued, or interrupt it if running, as
    Ctrl-C does (e.g. a fit ends with its best so far).
    """
    return JobInfo.model_validate(server.jobs.stop(id_).info())


@router.get('/running')
async def running(server: ServerDep) -> list[RunningInfo]:
    """
    List the runs that are running, the oldest first, whoever started
    them: those of the jobs, and those of the projects asked for since
    the server started (e.g. started from the command line).
    """
    return [
        RunningInfo.model_validate(run, from_attributes=True)
        for run in server.runs.running()]


@router.post(
    '/running/{path:path}/stop', status_code=status.HTTP_204_NO_CONTENT)
async def stop_run(
        server: ServerDep, path: str, pause: bool = False) -> None:
    """
    Interrupt a run that is running, whoever started it, as Ctrl-C does
    (e.g. a fit ends with its best so far). With pause, it is then
    paused (see RunInfo), until it is resumed or its pause ends
    (DELETE /pauses/{run}).
    """
    server.runs.stop(path, pause)


@router.delete('/pauses/{path:path}', status_code=status.HTTP_204_NO_CONTENT)
async def end_pause(server: ServerDep, path: str) -> None:
    """End the pause of a run: it is then stopped."""
    server.runs.end_pause(path)


@router.post('/jobs/{id_}/keep')
async def keep_job(server: ServerDep, id_: str) -> JobInfo:
    """
    Keep the files of a preview of prep into the folder of its
    output_dir (see JobRequest); the job then gives the files kept.
    """
    return JobInfo.model_validate(server.jobs.keep(id_).info())


@router.get('/preparations/{path:path}')
def preparation(server: ServerDep, path: str) -> PreparationInfo | None:
    """
    Return how a file of data was prepared (see PreparationInfo); null
    if it has no record of it (e.g. a file imported as it is).
    """
    info = server.workspace.preparation(path)
    return None if info is None else PreparationInfo.model_validate(info)


@router.delete('/data/{path:path}', status_code=status.HTTP_204_NO_CONTENT)
def delete_data(server: ServerDep, path: str) -> None:
    """
    Delete a file of data of a project (of its folder data), unless the
    project names it (a piece, a setup or a run) or a job uses it.
    """
    if server.jobs.busy(path):
        raise Invalid(f"'{path}' is in use by a job")
    server.workspace.delete_data(path)


@router.get('/preferences')
def preferences(server: ServerDep) -> PreferencesInfo:
    """
    Return the preferences of the user (of the pages, e.g. the theme of
    the Studio), and their file, in the folder of the user (~/.gbkfit),
    the same for every folder served.
    """
    return PreferencesInfo(
        file=str(server.preferences.file), values=server.preferences.read())


@router.patch('/preferences')
async def update_preferences(
        server: ServerDep, changes: Annotated[dict[str, Any], Body()]
) -> PreferencesInfo:
    """
    Set preferences of the user (a value of null removes one), keeping
    the others; the clients are told (the event 'preferences').
    """
    # In the event loop, so that the changes and their events are in
    # the order they came; the file is small
    values = server.preferences.update(changes)
    server.events.publish('preferences', dict(values=values))
    return PreferencesInfo(file=str(server.preferences.file), values=values)


@router.get('/events', response_class=EventSourceResponse)
async def events(server: ServerDep) -> AsyncIterator[ServerSentEvent]:
    """
    Follow the events of the server: 'job' (a job whose state changed),
    'run' (a run whose manifest changed, of a job or of a project asked
    for: its folder and its status, null of one deleted as it ran),
    'progress' (the last report of the progress of a fit that is
    running, and its folder) and 'preferences' (the preferences of the
    user, all of them, as they changed).
    """
    # A comment first, which clients pass over: the response starts
    # with it, so that they know they are connected before any event
    yield ServerSentEvent(comment='connected')
    async for event in server.events.subscribe():
        yield ServerSentEvent(event=event.kind, data=event.data)


@router.post('/sessions', status_code=status.HTTP_201_CREATED)
async def open_session(
        server: ServerDep, request: SessionRequest) -> SessionInfo:
    """
    Open a live session of a configuration: set it up once, to evaluate
    it at the values of its free parameters (see evaluate). One that no
    client is connected to for a while is closed.
    """
    session = await server.sessions.open(request.config)
    return SessionInfo.model_validate(session.info())


@router.get('/sessions/{id_}')
async def session(server: ServerDep, id_: str) -> SessionInfo:
    """Return a live session."""
    return SessionInfo.model_validate(server.sessions.get(id_).info())


@router.delete('/sessions/{id_}', status_code=status.HTTP_204_NO_CONTENT)
async def close_session(server: ServerDep, id_: str) -> None:
    """Close a live session."""
    await server.sessions.close(id_)


@router.websocket('/sessions/{id_}/evaluate')
async def evaluate(websocket: WebSocket, server: ServerDep, id_: str) -> None:
    """
    Evaluate a live session: the client gets the frame of the data first
    (see Session.data), then sends values of free parameters ({values:
    {element: value}}, e.g. as it moves a slider), and gets the frame of
    each result (see Session.evaluate). Values sent while others are
    evaluated replace them (see Latest).
    """
    try:
        live = server.sessions.get(id_)
    except NotFound as e:
        raise WebSocketException(
            status.WS_1008_POLICY_VIOLATION, str(e)) from e
    await websocket.accept()
    await websocket.send_bytes(live.data())
    latest = Latest()

    async def receive() -> None:
        async for message in websocket.iter_json():
            if not isinstance(message, dict) \
                    or not isinstance(message.get('values'), dict):
                await websocket.close(
                    status.WS_1003_UNSUPPORTED_DATA,
                    "a message is {values: {element: value}}")
                return
            latest.put(message['values'])

    receiving = asyncio.create_task(receive())
    try:
        with live.using():
            while True:
                getting = asyncio.create_task(latest.get())
                await asyncio.wait(
                    (receiving, getting), return_when=asyncio.FIRST_COMPLETED)
                if not getting.done():
                    getting.cancel()
                    break
                await websocket.send_bytes(
                    await live.evaluate(getting.result()))
    except Failed as e:
        await websocket.close(status.WS_1011_INTERNAL_ERROR, str(e)[-120:])
    finally:
        receiving.cancel()
