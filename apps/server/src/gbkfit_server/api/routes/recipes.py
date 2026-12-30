"""The routes of recipes, of setups and of runs."""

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
    Return what changed from a recipe to another: each that of a setup,
    with the pieces that it names in place, or that of a run. Whatever
    does not change what is fitted is left out (e.g. its driver).
    """
    return changes.compare_recipes(server.workspace, server.runs, request)


@router.get('/exports/{setup:path}')
def describe_export(server: ServerDep, setup: str, project: str) -> Export:
    """
    Return what the recipe of a setup, as it is saved, is exported with
    (see /export-files).
    """
    return export_recipe(server.workspace, project, setup).info()


@router.get(
    '/export-files/{setup:path}', response_class=StreamingResponse,
    responses={200: {'content': {'application/zip': {'schema': BINARY}}}})
def export_setup(
        server: ServerDep, setup: str, project: str, with_data: bool = True
) -> StreamingResponse:
    """
    Return the recipe of a setup, as it is saved, as a zip that runs on
    another computer: its configuration and, if so asked, the files that
    it names. It is made on the disk: the files can be large.
    """
    recipe = export_recipe(server.workspace, project, setup)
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
