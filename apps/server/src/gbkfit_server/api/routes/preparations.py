"""The routes of the preparations of data (see Preparations)."""

from typing import Annotated

from fastapi import APIRouter, Path, Response, status

from gbkfit_server.api.dependencies import ServerDep
from gbkfit_server.runs.preparations import Preparation, PreparationRequest


__all__ = [
    'router'
]


router = APIRouter()

type _Id = Annotated[str, Path(alias='id')]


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


@router.get('/preparations/{id}')
async def read_preparation(server: ServerDep, id_: _Id) -> Preparation:
    """Return a preparation, as the events tell it when it changes."""
    return server.preparations.get(id_)


@router.post('/preparations/{id}/keep')
async def keep_preparation(server: ServerDep, id_: _Id) -> Preparation:
    """Keep the files of a preview; return it with the files kept."""
    return await server.preparations.keep(id_)


@router.post(
    '/preparations/{id}/stop', status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response)
async def stop_preparation(server: ServerDep, id_: _Id) -> None:
    """Cancel a preparation, unless it has ended."""
    await server.preparations.stop(id_)
