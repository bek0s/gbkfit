"""The routes of the files of data of projects."""

from typing import Annotated

from fastapi import APIRouter, Query, Request, status
from pydantic import BaseModel

from gbkfit_server.api.dependencies import ReadingDep, ServerDep, busy_in
from gbkfit_server.describe.data_files import (
    ArrayInfo,
    HeaderInfo,
    describe_data,
    read_header,
)
from gbkfit_server.errors import InUse
from gbkfit_server.workspace import data
from gbkfit_server.workspace.data import PreparationInfo


__all__ = [
    'router'
]


router = APIRouter()


class ImportRequest(BaseModel):
    """
    A file of data of the workspace to copy into a project: the project,
    and the path of the file.
    """
    project: str
    path: str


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
        for array in describe_data(
            server.workspace, path, reading.spectral, reading.unit,
            stated or (), reading.plane)]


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
    return HeaderInfo(cards=read_header(server.workspace, path, hdu))


@router.post('/imports', status_code=status.HTTP_201_CREATED)
def import_data(server: ServerDep, request: ImportRequest) -> str:
    """
    Copy a file of data of the workspace into a project; return the path
    of the copy (that of the same file if it has one).
    """
    return data.import_data(server.workspace, request.project, request.path)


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
    return await data.receive_data(
        server.workspace, project, name, request.stream())


@router.get('/preparations/{path:path}')
def preparation(server: ServerDep, path: str) -> PreparationInfo | None:
    """
    Return how a file of data was prepared (see PreparationInfo); null
    if it has no record of it (e.g. a file imported as it is).
    """
    info = data.preparation_of(server.workspace, path)
    return None if info is None else PreparationInfo.model_validate(info)


@router.delete('/data/{path:path}', status_code=status.HTTP_204_NO_CONTENT)
def delete_data(server: ServerDep, path: str) -> None:
    """
    Delete a file of data of a project (of its folder data), unless the
    project names it (a piece, a setup or a run) or a job uses it.
    """
    if busy_in(server, path):
        raise InUse(f"'{path}' is in use by a job")
    data.delete_data(server.workspace, path)
