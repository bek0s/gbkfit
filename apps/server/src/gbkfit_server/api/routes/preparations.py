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
    Prepare files of data for a project, as soon as those asked for
    before are: the events tell how it goes. They are kept as imported
    files are (an identical file is used again, and a name that is taken
    gets a number), with the record of how they were prepared.
    """
    return await server.preparations.start(request)


@router.get('/preparations/{preparation_id}')
async def read_preparation(
        server: ServerDep, preparation_id: str) -> Preparation:
    """Return a preparation, as the events tell it when it changes."""
    return server.preparations.get(preparation_id)


@router.post('/preparations/{preparation_id}/keep')
async def keep_preparation(
        server: ServerDep, preparation_id: str) -> Preparation:
    """Keep the files of a preview; return it with the files kept."""
    return await server.preparations.keep(preparation_id)


@router.post(
    '/preparations/{preparation_id}/stop',
    status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
async def stop_preparation(server: ServerDep, preparation_id: str) -> None:
    """Cancel a preparation, unless it has ended."""
    await server.preparations.stop(preparation_id)
