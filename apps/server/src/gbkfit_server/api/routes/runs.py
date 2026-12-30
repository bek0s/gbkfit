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
    Return the runs of a project, whoever started them. From then on the
    events tell what changes of them.
    """
    return await server.runs.follow(project)


@router.post('/runs', status_code=status.HTTP_201_CREATED)
async def start_run(server: ServerDep, request: StartRun) -> Run:
    """
    Fit a setup, as it and its pieces are saved now, as soon as there is
    room for it; the events tell how it goes. One that cannot be fitted
    is refused, with all its errors, each at its option of the setup.
    """
    return await server.control.start(request)


@router.get(f'/runs/{RUN}')
async def read_run(server: ServerDep, run_id: str) -> RunDetail:
    """
    Return a run with its recipe and its result: each value of its best
    solution, with the one error that it is quoted by.
    """
    return await run_detail(server.workspace, server.runs, run_id)


@router.delete(
    f'/runs/{RUN}', status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response)
async def delete_run(server: ServerDep, run_id: str) -> None:
    """
    Delete a run with all its files, once it has ended; the comparisons
    that name it lose it.
    """
    await server.control.delete(run_id)


@router.post(
    f'/runs/{RUN}/stop', status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response)
async def stop_run(server: ServerDep, run_id: str, how: RunStop) -> None:
    """
    Stop a run, whoever started it: it ends with its best so far, and is
    stopped, or paused if it is to go on (refused, if it could not; see
    `can_resume`). One that waits, or has not begun, is as if it had not
    been asked for: a new one is gone. It can be sent twice; of a run
    that is gone, the second is `not-found`.
    """
    await server.control.stop(run_id, how.is_pause)


@router.post(f'/runs/{RUN}/resume')
async def resume_run(server: ServerDep, run_id: str) -> Run:
    """
    Go on with a run that ended before its fit did, as soon as there is
    room. It can be sent twice.
    """
    return await server.control.resume(run_id)


@router.get(f'/runs/{RUN}/progress')
def read_run_progress(server: ServerDep, run_id: str) -> ProgressHistory:
    """
    Return the reports of a fit since it started; the events tell those
    that come after.
    """
    return run_progress(server.workspace, run_id)


@router.get(f'/runs/{RUN}/log')
def read_run_log(
        server: ServerDep, run_id: str, after: Annotated[int, Query(ge=0)] = 0
) -> Log:
    """
    Return the log of a run, or what is new of it after its end as it
    was read before.
    """
    return run_log(server.workspace, run_id, after)


@router.get(f'/runs/{RUN}/recipe')
def read_run_recipe(server: ServerDep, run_id: str) -> PieceText:
    """
    Return the text of the recipe of a run, as it ran or, if it waits,
    is to run.
    """
    return run_recipe(server.workspace, server.runs, run_id)


@router.get(
    f'/runs/{RUN}/posterior', response_class=ArraysResponse,
    responses=arrays_of(Posterior))
def read_run_posterior(server: ServerDep, run_id: str) -> ArraysResponse:
    """
    Return the samples of the posterior of a run, of its free elements:
    the array 'samples', (elements, samples).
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
    observations sees it: that of each line of each component, with and
    without the dust.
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
    Return the curves of a galaxy of a run at its best fit, with their
    bands over no more than so many samples of its parameters, if it has
    any, and the scales of its mass with their errors.
    """
    return await server.renders.render(
        run_curves_task(run_id, galaxy_index, samples), gone)
