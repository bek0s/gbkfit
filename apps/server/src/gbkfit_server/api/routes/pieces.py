"""The routes of the pieces and the setups of projects."""

from typing import Annotated, Any

from fastapi import APIRouter, Body, status
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

import gbkfit.config
from gbkfit_server.api.dependencies import ServerDep, idle
from gbkfit_server.workspace import pieces
from gbkfit_server.workspace.piece_files import PieceReference


__all__ = [
    'router'
]


router = APIRouter()


class CopyRequest(BaseModel):
    """A piece (or a setup) of a project to copy: its path."""
    path: str


class PieceRename(BaseModel):
    """The new name of a piece (a path in its folder, without .yaml)."""
    name: str


class PieceContent(BaseModel):
    """The content of a piece (its options; e.g. those of a dataset)."""
    content: dict[str, Any]


class PieceRequest(BaseModel):
    """
    A piece (or a setup) to create: its project, its folder
    (e.g. galaxies, psfs or setups), its name (its path in the folder,
    without .yaml), and its content (its options); by default, that of
    the template of its folder.
    """
    project: str
    folder: str
    name: str
    content: dict[str, Any] | None = None


@router.post('/pieces', status_code=status.HTTP_201_CREATED)
def create_piece(server: ServerDep, request: PieceRequest) -> str:
    """
    Create a piece (or a setup) of a project, with its content or from
    its template; return its path.
    """
    return pieces.create_piece(
        server.workspace, request.project, request.folder, request.name,
        request.content)


@router.get('/pieces/{path:path}')
def piece(server: ServerDep, path: str) -> dict[str, Any]:
    """Return a piece (or a setup) of a project: its options."""
    return pieces.read_piece(server.workspace, path)


@router.patch('/pieces/{path:path}')
def rename_piece(server: ServerDep, path: str, request: PieceRename) -> str:
    """
    Rename a piece (or a setup) of a project, and the pieces and setups
    that name it with it, and a setup with its runs; return its new
    path. Not while jobs of a setup are queued or running.
    """
    with idle(server, path):
        return pieces.rename_piece(server.workspace, path, request.name)


@router.post('/copies', status_code=status.HTTP_201_CREATED)
def copy_piece(server: ServerDep, request: CopyRequest) -> PieceReference:
    """
    Copy a piece (or a setup) of a project under a new name (e.g.
    disk_copy), with the values of the parameters of a galaxy or a lens,
    and without the runs of a setup; return the copy.
    """
    folder, name = pieces.copy_piece(server.workspace, request.path)
    return PieceReference(folder=folder, name=name)


@router.put('/pieces/{path:path}', status_code=status.HTTP_204_NO_CONTENT)
def update_piece(
        server: ServerDep,
        path: str,
        content: Annotated[dict[str, Any], Body()]
) -> None:
    """
    Write the content of a piece (or a setup) of a project: its options
    that change (its comments stay).
    """
    pieces.update_piece(server.workspace, path, content)


@router.delete('/pieces/{path:path}', status_code=status.HTTP_204_NO_CONTENT)
def delete_piece(server: ServerDep, path: str, runs: bool = False) -> None:
    """
    Delete a piece (or a setup) of a project; the pieces and setups that
    name it still do (see references), and its files of data stay, as do
    the runs of a setup, unless they are to go with it (runs). Not while
    jobs of a setup are queued or running.
    """
    with idle(server, path):
        pieces.delete_piece(server.workspace, path, runs)


@router.get('/references/{path:path}')
def references(server: ServerDep, path: str) -> list[PieceReference]:
    """
    Return the pieces and setups of a project that name one of its
    pieces.
    """
    return [
        PieceReference.model_validate(reference)
        for reference in pieces.references(server.workspace, path)]


@router.post('/piece-text', response_class=PlainTextResponse)
def piece_text(request: PieceContent) -> str:
    """
    Return the text of a piece of its options (e.g. of a dataset, to
    copy it), as a project writes it: YAML in block style.
    """
    return gbkfit.config.config_text(request.content)
