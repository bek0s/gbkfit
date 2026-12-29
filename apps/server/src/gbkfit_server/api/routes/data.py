"""The routes of the files of data of the workspace and its projects."""

from typing import Annotated

from fastapi import APIRouter, Query, Request, status

from gbkfit_server.api.dependencies import ReadingDep, ServerDep, busy_in
from gbkfit_server.describe.data_files import (
    ArrayInfo,
    DataFile,
    DataFileRequest,
    describe_data,
    describe_data_file,
)
from gbkfit_server.errors import InUse
from gbkfit_server.workspace import data
from gbkfit_server.workspace.data import (
    DataFileName,
    Folder,
    Header,
    ImportRequest,
    PreparationInfo,
)


__all__ = [
    'router'
]


router = APIRouter()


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


@router.post('/descriptions/data-file')
def describe_file(server: ServerDep, request: DataFileRequest) -> DataFile:
    """
    Describe a file of data from its headers, its arrays as a dataset of
    them is to read them, and how it was prepared.
    """
    return describe_data_file(server.workspace, request)


@router.get('/folders/{folder:path}')
def folder(server: ServerDep, folder: str) -> Folder:
    """
    Return a folder ('.': the workspace), to choose a file in it.
    """
    return data.read_folder(server.workspace, folder)


@router.get('/data-headers/{file:path}')
def header(
        server: ServerDep, file: str, array: int | str | None = None
) -> Header:
    """
    Return the header of an array of a file of data: of an HDU, by its
    index or its name (EXTNAME), or else of the first with an array.
    """
    return data.read_header(server.workspace, file, array)


@router.post('/data-files', status_code=status.HTTP_201_CREATED)
def import_data(server: ServerDep, request: ImportRequest) -> DataFileName:
    """
    Copy a file of data of the workspace into a project. The same file
    is not copied again: it is the one that the project has.
    """
    return DataFileName(file=data.import_data(
        server.workspace, request.project, request.path))


@router.delete(
    '/data-files/{file:path}', status_code=status.HTTP_204_NO_CONTENT)
def delete_data(server: ServerDep, file: str) -> None:
    """
    Delete a file of data of a project (of its folder data); not while
    the project names it (a piece, a setup or a run), or a job uses it.
    """
    if busy_in(server, file):
        raise InUse(f"'{file}' is in use by a job")
    data.delete_data(server.workspace, file)


@router.post(
    '/uploads/{name}', status_code=status.HTTP_201_CREATED,
    openapi_extra={'requestBody': {
        'required': True,
        'content': {'application/octet-stream': {}}}})
async def upload_data(
        server: ServerDep, request: Request, name: str, project: str
) -> DataFileName:
    """
    Keep a file of data, sent as the body, in a project, by its name
    (see the import of a file).
    """
    return DataFileName(file=await data.receive_data(
        server.workspace, project, name, request.stream()))


@router.get('/preparations/{path:path}')
def preparation(server: ServerDep, path: str) -> PreparationInfo | None:
    """
    Return how a file of data was prepared (see PreparationInfo); null
    if it has no record of it (e.g. a file imported as it is).
    """
    info = data.preparation_of(server.workspace, path)
    return None if info is None else PreparationInfo.model_validate(info)
