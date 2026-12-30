"""The routes of the runs of projects."""

from typing import Annotated

from fastapi import APIRouter, Query, Response, status

from gbkfit_server.api.arrays import ArraysResponse, arrays_of
from gbkfit_server.api.dependencies import GoneDep, ServerDep
from gbkfit_server.api.paths import RUN
from gbkfit_server.arrays import encode_arrays
from gbkfit_server.evaluation.run_light import run_light_task
from gbkfit_server.evaluation.setup_curves import SetupCurves, run_curves_task
from gbkfit_server.runs.details import (
    RunDetail,
    run_detail,
    run_log,
    run_posterior,
    run_progress,
    run_recipe,
)
from gbkfit_server.runs.logs import Log
from gbkfit_server.runs.models import Run, Runs, RunStop, StartRun
from gbkfit_server.runs.posteriors import Posterior
from gbkfit_server.runs.progress import ProgressHistory
from gbkfit_server.scene.light import Light
from gbkfit_server.workspace.pieces import PieceText


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/runs')
async def list_runs(server: ServerDep, project: str) -> Runs:
    """
    Return all runs of a project, also those that this server did not
    start. From now on, the events tell the changes of these runs.
    """
    return await server.runs.follow(project)


@router.post('/runs', status_code=status.HTTP_201_CREATED)
async def start_run(server: ServerDep, request: StartRun) -> Run:
    """
    Fit a saved setup, with its pieces as they are saved now. The run
    waits until a fit can start, and the events tell its progress. If
    the setup cannot be fitted, the error has all its problems, each
    with the path of the option.
    """
    return await server.control.start(request)


@router.get(f'/runs/{RUN}')
async def read_run(server: ServerDep, run_id: str) -> RunDetail:
    """
    Return a run with its recipe and its result. The result has each
    value of the best solution, with one error: the one to quote.
    """
    return await run_detail(server.workspace, server.runs, run_id)


@router.delete(
    f'/runs/{RUN}', status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response)
async def delete_run(server: ServerDep, run_id: str) -> None:
    """
    Delete a run that has ended, with all its files. Comparisons that
    have the run lose it.
    """
    await server.control.delete(run_id)


@router.post(
    f'/runs/{RUN}/stop', status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response)
async def stop_run(server: ServerDep, run_id: str, how: RunStop) -> None:
    """
    Stop a run, whoever started it. The state of the run is then
    `stopped`, or `paused` if it is to be resumed later, and the run
    keeps its best solution so far. A run that cannot be resumed cannot
    be paused (see `can_resume`).

    If the run still waits, it is as if nobody had started or resumed
    it: a new run is removed, and a resumed run is stopped or paused as
    before. The request can be sent twice. If the first one removed the
    run, the second gets `not-found`.
    """
    await server.control.stop(run_id, how.is_pause)


@router.post(f'/runs/{RUN}/resume')
async def resume_run(server: ServerDep, run_id: str) -> Run:
    """
    Resume a run that ended before its fit was complete. The run waits
    until a fit can start. The request can be sent twice.
    """
    return await server.control.resume(run_id)


@router.get(f'/runs/{RUN}/progress')
def read_run_progress(server: ServerDep, run_id: str) -> ProgressHistory:
    """
    Return all reports of a fit since it started. The events tell the
    later reports.
    """
    return run_progress(server.workspace, run_id)


@router.get(f'/runs/{RUN}/log')
def read_run_log(
        server: ServerDep, run_id: str, after: Annotated[int, Query(ge=0)] = 0
) -> Log:
    """
    Return the log of a run. With `after`, return only what is new since
    an earlier answer.
    """
    return run_log(server.workspace, run_id, after)


@router.get(f'/runs/{RUN}/recipe')
def read_run_recipe(server: ServerDep, run_id: str) -> PieceText:
    """
    Return the text of the recipe of a run. A run that waits will use
    this recipe.
    """
    return run_recipe(server.workspace, server.runs, run_id)


@router.get(
    f'/runs/{RUN}/posterior', response_class=ArraysResponse,
    responses=arrays_of(Posterior))
def read_run_posterior(server: ServerDep, run_id: str) -> ArraysResponse:
    """
    Return samples of the posterior of a run. The array `samples` has
    the shape (elements, samples), with a row for each free element of
    the parameters.
    """
    header, samples = run_posterior(server.workspace, run_id)
    return ArraysResponse(encode_arrays(header, dict(samples=samples)))


@router.get(f'/runs/{RUN}/light')
async def read_run_light(
        server: ServerDep, run_id: str, gone: GoneDep,
        observation_index: Annotated[int, Query(ge=0)] = 0
) -> Light:
    """
    Return the light of a run at its best fit, as one of its
    observations sees it: the light of each line of each component, with
    and without dust.
    """
    return await server.renders.render(
        run_light_task(run_id, observation_index), gone)


@router.get(f'/runs/{RUN}/curves')
async def read_run_curves(
        server: ServerDep, run_id: str, gone: GoneDep,
        galaxy_index: Annotated[int, Query(ge=0)] = 0,
        samples: Annotated[int, Query(ge=1, le=1000)] = 100
) -> SetupCurves:
    """
    Return the curves of a galaxy of a run at its best fit, and the
    scales of its mass. If the run has samples of its parameters, the
    curves have bands and the scales have errors. `samples` is the
    largest number of samples that are used for the bands.
    """
    return await server.renders.render(
        run_curves_task(run_id, galaxy_index, samples), gone)
