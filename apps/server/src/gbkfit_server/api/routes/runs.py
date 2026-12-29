"""
The routes of the runs of projects: what they were, those running, and
the recipes of their setups.
"""

import tempfile
import urllib.parse
from collections.abc import Iterator
from typing import IO

from fastapi import APIRouter, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from gbkfit_server.api.dependencies import ServerDep, check_idle
from gbkfit_server.runs.changes import ChangeInfo
from gbkfit_server.runs.recipes import RecipeInfo
from gbkfit_server.runs.watch import RunningInfo
from gbkfit_server.workspace import project_runs
from gbkfit_server.workspace.comparisons import FittedRunInfo
from gbkfit_server.workspace.project_runs import RunInfo


__all__ = [
    'router'
]


router = APIRouter()


class ChangesRequest(BaseModel):
    """
    The recipe of a fit (the path of a setup, or the folder of a run,
    relative to the workspace), and the run that it is compared with,
    by its folder, or while it waits for one, by the id of its job
    (see Setups.changes).
    """
    path: str
    since: str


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
    changes = server.recipes.changes(request.path, request.since) \
        if waiting is None else server.recipes.changes(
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


@router.get('/runs/{path:path}')
def run(server: ServerDep, path: str) -> RunInfo:
    """Return a run: its manifest."""
    return RunInfo.model_validate(
        project_runs.describe_run(server.workspace, path))


@router.delete('/runs/{path:path}', status_code=status.HTTP_204_NO_CONTENT)
def delete_run(server: ServerDep, path: str) -> None:
    """
    Delete a run of a project, with all its files; the comparisons that
    name it lose it. Not while it runs.
    """
    check_idle(server, path)
    project_runs.delete_run(server.workspace, path)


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
