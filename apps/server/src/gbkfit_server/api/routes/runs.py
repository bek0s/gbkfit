"""The routes of the runs of projects, and of the recipes of setups."""

import tempfile
import urllib.parse
from collections.abc import Iterator
from typing import IO, Annotated

from fastapi import APIRouter, Query, Response, status
from fastapi.responses import StreamingResponse

from gbkfit_server.api.arrays import ArraysResponse, arrays_of
from gbkfit_server.api.contract import BINARY
from gbkfit_server.api.dependencies import GoneDep, ServerDep
from gbkfit_server.api.paths import RUN
from gbkfit_server.arrays import encode_arrays
from gbkfit_server.rendering.fit_curves import FitCurves, RunCurvesRequest
from gbkfit_server.rendering.run_light import RunLightRequest
from gbkfit_server.runs.details import RunDetail
from gbkfit_server.runs.exports import Export
from gbkfit_server.runs.logs import Log
from gbkfit_server.runs.models import Run, Runs, RunStop, StartRun
from gbkfit_server.runs.posteriors import Posterior
from gbkfit_server.runs.progress import ProgressHistory
from gbkfit_server.runs.recipe_changes import (
    RecipeChanges,
    RecipeChangesRequest,
)
from gbkfit_server.scene.light import Light
from gbkfit_server.workspace.pieces import PieceText


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/runs')
async def get_runs(server: ServerDep, project: str) -> Runs:
    """
    Return the runs of the fits of a project, whoever started them. From
    then on the events tell what changes of them.
    """
    return await server.runs.of(project)


@router.post('/runs', status_code=status.HTTP_201_CREATED)
async def start_run(server: ServerDep, request: StartRun) -> Run:
    """
    Fit a setup, as it and its pieces are saved now, as soon as there is
    room for it; the events tell how it goes.
    """
    return await server.control.start(request)


@router.get(f'/runs/{RUN}')
async def run(server: ServerDep, run: str) -> RunDetail:
    """
    Return a run with its recipe and its result: each value of its best
    solution, with the one error that it is quoted by.
    """
    return await server.details.of(run)


@router.delete(
    f'/runs/{RUN}', status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response)
async def delete_run(server: ServerDep, run: str) -> None:
    """
    Delete a run with all its files, once it has ended; the comparisons
    that name it lose it.
    """
    await server.control.delete(run)


@router.post(
    f'/runs/{RUN}/stop', status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response)
async def stop_run(server: ServerDep, run: str, how: RunStop) -> None:
    """
    Stop a run, whoever started it: it ends with its best so far, and is
    stopped, or paused if it is to go on. One that waits, or has not
    begun, is as if it had not been asked for. It can be sent twice.
    """
    await server.control.stop(run, how.pause)


@router.post(f'/runs/{RUN}/resume')
async def resume_run(server: ServerDep, run: str) -> Run:
    """
    Go on with a run that ended before its fit did, as soon as there is
    room. It can be sent twice.
    """
    return await server.control.resume(run)


@router.get(f'/runs/{RUN}/progress')
def run_progress(server: ServerDep, run: str) -> ProgressHistory:
    """
    Return the reports of a fit since it started; the events tell those
    that come after.
    """
    return server.details.progress(run)


@router.get(f'/runs/{RUN}/log')
def run_log(
        server: ServerDep, run: str, after: Annotated[int, Query(ge=0)] = 0
) -> Log:
    """
    Return the log of a run, or what is new of it after its end as it
    was read before.
    """
    return server.details.log(run, after)


@router.get(f'/runs/{RUN}/recipe')
def run_recipe(server: ServerDep, run: str) -> PieceText:
    """
    Return the text of the recipe of a run, as it ran or, if it waits,
    is to run.
    """
    return server.details.recipe(run)


@router.get(
    f'/runs/{RUN}/posterior', response_class=ArraysResponse,
    responses=arrays_of(Posterior))
def run_posterior(server: ServerDep, run: str) -> ArraysResponse:
    """
    Return the samples of the posterior of a run, of its free elements:
    the array 'samples', (elements, samples).
    """
    header, samples = server.details.posterior(run)
    return ArraysResponse(encode_arrays(header, dict(samples=samples)))


@router.get(f'/runs/{RUN}/light')
async def run_light(
        server: ServerDep, run: str, gone: GoneDep,
        observation: Annotated[int, Query(ge=0)] = 0
) -> Light:
    """
    Return the light of a run at its best fit, as one of its
    observations sees it: that of each line of each component, with and
    without the dust.
    """
    return await server.renders.render(RunLightRequest(run, observation), gone)


@router.get(f'/runs/{RUN}/curves')
async def run_curves(
        server: ServerDep, run: str, gone: GoneDep,
        galaxy: Annotated[int, Query(ge=0)] = 0,
        samples: Annotated[int, Query(ge=1, le=1000)] = 100
) -> FitCurves:
    """
    Return the curves of a galaxy of a run at its best fit, with their
    bands over no more than so many samples of its parameters, if it has
    any, and the scales of its mass with their errors.
    """
    return await server.renders.render(
        RunCurvesRequest(run, galaxy, samples), gone)


@router.post('/recipe-changes')
def recipe_changes(
        server: ServerDep, request: RecipeChangesRequest) -> RecipeChanges:
    """
    Return what changed from a recipe to another: each that of a setup,
    with the pieces that it names in place, or that of a run. Whatever
    does not change what is fitted is left out (e.g. its driver).
    """
    return server.recipes.changes(request)


@router.get('/exports/{setup:path}')
def export(server: ServerDep, setup: str, project: str) -> Export:
    """
    Return what the recipe of a setup, as it is saved, is exported with
    (see /export-files).
    """
    return server.exports.recipe(project, setup).info()


@router.get(
    '/export-files/{setup:path}', response_class=StreamingResponse,
    responses={200: {'content': {'application/zip': {'schema': BINARY}}}})
def export_files(
        server: ServerDep, setup: str, project: str, with_data: bool = True
) -> StreamingResponse:
    """
    Return the recipe of a setup, as it is saved, as a zip that runs on
    another computer: its configuration and, if so asked, the files that
    it names. It is made on the disk: the files can be large.
    """
    recipe = server.exports.recipe(project, setup)
    # Closed once it is sent
    stream = tempfile.TemporaryFile()  # noqa: SIM115
    recipe.write_zip(stream, with_data)
    size = stream.tell()
    stream.seek(0)
    name = urllib.parse.quote(f'{recipe.name}.zip')
    return StreamingResponse(
        _blocks(stream), media_type='application/zip', headers={
            'Content-Length': str(size),
            'Content-Disposition': f"attachment; filename*=UTF-8''{name}"})


def _blocks(stream: IO[bytes]) -> Iterator[bytes]:
    """Yield the bytes of a stream in blocks of 1 MiB, and close it."""
    with stream:
        while block := stream.read(1 << 20):
            yield block
