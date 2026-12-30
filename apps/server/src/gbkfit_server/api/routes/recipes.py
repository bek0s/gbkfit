"""The routes of the recipes of setups and of runs."""

import tempfile
import urllib.parse
from collections.abc import Iterator
from typing import IO

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from gbkfit_server.api.contract import BINARY
from gbkfit_server.api.dependencies import ServerDep
from gbkfit_server.recipes import changes
from gbkfit_server.recipes.changes import RecipeChanges, RecipeChangesRequest
from gbkfit_server.recipes.exports import Export, export_recipe


__all__ = [
    'router'
]


router = APIRouter()


@router.post('/recipe-changes')
def compare_recipes(
        server: ServerDep, request: RecipeChangesRequest) -> RecipeChanges:
    """
    Return what changed between two recipes. The recipe of a setup has
    the options of the pieces that the setup names. A run has a recipe
    too. Changes that do not affect the fit are left out, e.g. a change
    of the driver.
    """
    return changes.compare_recipes(server.workspace, server.runs, request)


@router.get('/exports/{setup:path}')
def describe_export(server: ServerDep, setup: str, project: str) -> Export:
    """
    Return what the export of a saved setup contains (see
    `/export-files/{setup}`).
    """
    return export_recipe(server.workspace, project, setup).info()


@router.get(
    '/export-files/{setup:path}', response_class=StreamingResponse,
    responses={200: {'content': {'application/zip': {'schema': BINARY}}}})
def export_setup(
        server: ServerDep, setup: str, project: str, with_data: bool = True
) -> StreamingResponse:
    """
    Return a saved setup as a zip file that runs on another computer. It
    has the configuration and, unless `with_data` is false, the files
    that the configuration names.
    """
    recipe = export_recipe(server.workspace, project, setup)
    # The files can be large, so the zip is made on the disk. _blocks
    # closes the file once it is sent.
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
    """Yield the bytes of a stream in blocks of 1 MiB, then close it."""
    with stream:
        while block := stream.read(1 << 20):
            yield block
