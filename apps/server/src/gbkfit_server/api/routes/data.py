"""The routes of the files of data of the workspace and its projects."""

from fastapi import APIRouter, Request, Response, status

from gbkfit_server.api.contract import BINARY
from gbkfit_server.api.dependencies import ServerDep
from gbkfit_server.workspace import data
from gbkfit_server.workspace.data import (
    DataFileName,
    Folder,
    Header,
    ImportRequest,
)


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/folders/{path:path}')
def list_folder(server: ServerDep, path: str) -> Folder:
    """
    Return the content of a folder, from which a user can choose a file.
    The path of the workspace itself is `.`.
    """
    return data.read_folder(server.workspace, path)


@router.get('/data-headers/{file:path}')
def read_data_header(
        server: ServerDep, file: str, array: int | str | None = None
) -> Header:
    """
    Return the header of an array in a file of data. `array` is the
    index or the name (`EXTNAME`) of an HDU. The default is the first
    HDU that has an array.
    """
    return data.read_header(server.workspace, file, array)


@router.post('/data-files', status_code=status.HTTP_201_CREATED)
def import_data_file(
        server: ServerDep, request: ImportRequest) -> DataFileName:
    """
    Copy a file of data into a project, and return the path of the copy.
    If the project already has the same file, that file is returned,
    without a new copy. If a different file has the name, the copy gets
    a number, e.g. `cube-2.fits`.
    """
    return DataFileName(file=data.import_data(
        server.workspace, request.project, request.file))


@router.delete(
    '/data-files/{file:path}', status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response)
def delete_data_file(server: ServerDep, file: str) -> None:
    """
    Delete a file from the folder `data` of a project. The file is not
    deleted if a piece or a run of the project names it, or if a
    preparation uses it.
    """
    with server.jobs.idle(file):
        data.delete_data(server.workspace, file)


@router.post(
    '/uploads/{name}', status_code=status.HTTP_201_CREATED,
    openapi_extra={'requestBody': {
        'required': True,
        'content': {'application/octet-stream': {'schema': BINARY}}}})
async def upload_data_file(
        server: ServerDep, request: Request, name: str, project: str
) -> DataFileName:
    """
    Store the body of the request as a file of data of a project, and
    return the path of the file. If the name is already taken, the
    server does the same as for `POST /data-files`.
    """
    return DataFileName(file=await data.receive_data(
        server.workspace, project, name, request.stream()))
