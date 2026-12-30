"""The routes of the preparations of data (see Preparations)."""


from fastapi import APIRouter, Response, status

from gbkfit_server.api.dependencies import ServerDep
from gbkfit_server.tasks.preparations import Preparation, PreparationRequest


__all__ = [
    'router'
]


router = APIRouter()


@router.post('/preparations', status_code=status.HTTP_201_CREATED)
async def start_preparation(
        server: ServerDep, request: PreparationRequest) -> Preparation:
    """
    Prepare files of data for a project. Preparations run one after
    another. The events tell their progress. The new files are stored in
    the project as imported files are (see `POST /data-files`), with a
    record of how they were prepared.
    """
    return await server.preparations.start(request)


@router.get('/preparations/{preparation_id}')
async def read_preparation(
        server: ServerDep, preparation_id: str) -> Preparation:
    """Return a preparation, as in its last event."""
    return server.preparations.get(preparation_id)


@router.post('/preparations/{preparation_id}/keep')
async def keep_preparation(
        server: ServerDep, preparation_id: str) -> Preparation:
    """
    Store the files of a preview in the project. Return the preparation
    with the paths of the stored files.
    """
    return await server.preparations.keep(preparation_id)


@router.post(
    '/preparations/{preparation_id}/stop',
    status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
async def stop_preparation(server: ServerDep, preparation_id: str) -> None:
    """
    Cancel a preparation. A preparation that has ended does not change.
    """
    await server.preparations.stop(preparation_id)
