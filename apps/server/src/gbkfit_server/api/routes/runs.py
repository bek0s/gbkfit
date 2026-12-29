"""The routes of the runs of projects, and of the recipes of setups."""

import tempfile
import urllib.parse
from collections.abc import Iterator
from typing import IO

from fastapi import APIRouter, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from gbkfit_server.api.dependencies import ServerDep
from gbkfit_server.api.paths import RUN
from gbkfit_server.runs.changes import ChangeInfo
from gbkfit_server.runs.models import Run, Runs, RunStop, StartRun
from gbkfit_server.runs.recipes import RecipeInfo
from gbkfit_server.workspace import project_runs
from gbkfit_server.workspace.project_runs import RunInfo


__all__ = [
    'router'
]


router = APIRouter()


class ChangesRequest(BaseModel):
    """
    The recipe of a fit (the path of a setup, or the folder of a run,
    relative to the workspace), and the run that it is compared with,
    by its folder (see Recipes.changes).
    """
    path: str
    since: str


@router.post('/setups/changes')
def setup_changes(
        server: ServerDep, request: ChangesRequest
) -> list[ChangeInfo] | None:
    """
    Return what changed in the recipe of a setup (its file as saved,
    with the pieces it names in place), or of a run (as it ran), since
    a run (one that waits: as it is to run); null if either cannot be
    read.
    """
    launch = server.runs.launch_of(request.since)
    changes = server.recipes.changes(request.path, request.since) \
        if launch is None else server.recipes.changes(
            request.path, launch.setup_file, launch.texts)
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
def run(server: ServerDep, run: str) -> RunInfo:
    """Return a run: its manifest."""
    return RunInfo.model_validate(
        project_runs.describe_run(server.workspace, run))


@router.delete(f'/runs/{RUN}', status_code=status.HTTP_204_NO_CONTENT)
async def delete_run(server: ServerDep, run: str) -> None:
    """
    Delete a run with all its files, once it has ended; the comparisons
    that name it lose it.
    """
    await server.control.delete(run)


@router.post(f'/runs/{RUN}/stop', status_code=status.HTTP_204_NO_CONTENT)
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
