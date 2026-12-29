"""The routes of the pieces and the setups of projects."""

import contextlib
from typing import Any

from fastapi import APIRouter, Response, status
from starlette.convertors import Convertor, register_url_convertor

from gbkfit_server.api.dependencies import IfMatch, ServerDep, idle
from gbkfit_server.server import Server
from gbkfit_server.workspace import pieces as piece_store
from gbkfit_server.workspace.folders import PIECE_FOLDERS, PieceFolder
from gbkfit_server.workspace.pieces import (
    NewPiece,
    Piece,
    PieceContent,
    PieceName,
    PieceText,
    UnreadablePiece,
)


__all__ = [
    'router'
]


class _Folder(Convertor[str]):
    """The part of a path that is a folder of pieces."""
    regex = '|'.join(PIECE_FOLDERS)

    def convert(self, value: str) -> str:
        return value

    def to_string(self, value: str) -> str:
        return value


register_url_convertor('folder', _Folder())

router = APIRouter()


@router.get('/pieces')
def pieces(
        server: ServerDep, project: str, folder: PieceFolder
) -> tuple[Piece | UnreadablePiece, ...]:
    """
    Return the pieces (or the setups) of a folder of a project, by their
    names.
    """
    return piece_store.read_pieces(server.workspace, project, folder)


@router.post('/pieces', status_code=status.HTTP_201_CREATED)
def create_piece(server: ServerDep, new: NewPiece, response: Response) -> Piece:
    """
    Create a piece (or a setup) of a project: of its content, of the
    template of its folder, or a copy of another.
    """
    return _tagged(piece_store.create_piece(server.workspace, new), response)


@router.get('/pieces/{folder:folder}/{name:path}')
def piece(
        server: ServerDep, project: str, folder: PieceFolder, name: str,
        response: Response
) -> Piece:
    """Return a piece (or a setup) of a project."""
    return _tagged(
        piece_store.read_piece(server.workspace, project, folder, name),
        response)


@router.put('/pieces/{folder:folder}/{name:path}')
def write_piece(
        server: ServerDep, project: str, folder: PieceFolder, name: str,
        piece: PieceContent, if_match: IfMatch, response: Response
) -> Piece:
    """
    Write what a piece (or a setup) has: its options that change (its
    comments stay), and the values of a galaxy or a lens, all or none.
    """
    return _tagged(
        piece_store.write_piece(
            server.workspace, project, folder, name, piece, if_match),
        response)


@router.patch('/pieces/{folder:folder}/{name:path}')
def rename_piece(
        server: ServerDep, project: str, folder: PieceFolder, name: str,
        to: PieceName, if_match: IfMatch, response: Response
) -> Piece:
    """
    Rename a piece (or a setup), and what names it with it; a galaxy or
    a lens with its values, and a setup with its runs. Not while a run
    of a setup waits or is running.
    """
    with _idle(server, project, folder, name):
        piece = piece_store.rename_piece(
            server.workspace, project, folder, name, to.name, if_match)
    return _tagged(piece, response)


@router.delete(
    '/pieces/{folder:folder}/{name:path}',
    status_code=status.HTTP_204_NO_CONTENT)
def delete_piece(
        server: ServerDep, project: str, folder: PieceFolder, name: str,
        if_match: IfMatch, with_runs: bool = False
) -> None:
    """
    Delete a piece (or a setup): what names it still does, and its files
    of data stay, as do the runs of a setup, unless they are to go with
    it. Not while a run of a setup waits or is running.
    """
    with _idle(server, project, folder, name):
        piece_store.delete_piece(
            server.workspace, project, folder, name, if_match, with_runs)


@router.get('/pieces/{path:path}')
def file_options(server: ServerDep, path: str) -> dict[str, Any]:
    """Return the options of a file (e.g. of the recipe of a run)."""
    return piece_store.read_options(server.workspace, path)


@router.post('/piece-text')
def piece_text(piece: PieceContent) -> PieceText:
    """
    Return the text of a piece of its options (e.g. of a dataset, to
    copy it), as a project writes it: YAML in block style.
    """
    return piece_store.piece_text(piece.content)


def _tagged(piece: Piece, response: Response) -> Piece:
    """Return a piece, whose revision its answer has as its tag too."""
    response.headers['ETag'] = f'"{piece.revision}"'
    return piece


def _idle(
        server: Server, project: str, folder: str, name: str
) -> contextlib.AbstractContextManager[None]:
    """
    Return the block in which no run of a piece, a setup, waits or is
    running (see idle).
    """
    return idle(
        server,
        piece_store.piece_path(server.workspace, project, folder, name))
