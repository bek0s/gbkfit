"""The routes of the pieces of projects. A setup is a piece too."""

import contextlib

from fastapi import APIRouter, Response, status
from starlette.convertors import Convertor, register_url_convertor

from gbkfit_server.api.dependencies import (
    TAGGED,
    IfMatch,
    ServerDep,
    tagged,
)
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
    """The part of a path that names a folder of pieces."""
    regex = '|'.join(PIECE_FOLDERS)

    def convert(self, value: str) -> str:
        return value

    def to_string(self, value: str) -> str:
        return value


register_url_convertor('folder', _Folder())

router = APIRouter()


@router.get('/pieces')
def list_pieces(
        server: ServerDep, project: str, folder: PieceFolder
) -> tuple[Piece | UnreadablePiece, ...]:
    """Return the pieces in a folder of a project, sorted by name."""
    return piece_store.read_pieces(server.workspace, project, folder)


@router.post(
    '/pieces', status_code=status.HTTP_201_CREATED,
    responses={status.HTTP_201_CREATED: TAGGED})
def create_piece(server: ServerDep, new: NewPiece, response: Response) -> Piece:
    """
    Create a piece in a project: from the given options, from the
    template of its folder, or as a copy of another piece.
    """
    return tagged(piece_store.create_piece(server.workspace, new), response)


@router.get(
    '/pieces/{folder:folder}/{name:path}',
    responses={status.HTTP_200_OK: TAGGED})
def read_piece(
        server: ServerDep, project: str, folder: PieceFolder, name: str,
        response: Response
) -> Piece:
    """Return a piece of a project."""
    return tagged(
        piece_store.read_piece(server.workspace, project, folder, name),
        response)


@router.put(
    '/pieces/{folder:folder}/{name:path}',
    responses={status.HTTP_200_OK: TAGGED})
def write_piece(
        server: ServerDep, project: str, folder: PieceFolder, name: str,
        piece: PieceContent, if_match: IfMatch, response: Response
) -> Piece:
    """
    Change a piece of a project. Only the options that differ are
    written, so that the comments in the file stay. The options and the
    values of a galaxy or a lens are written together: if one fails,
    neither changes.
    """
    return tagged(
        piece_store.write_piece(
            server.workspace, project, folder, name, piece, if_match),
        response)


@router.patch(
    '/pieces/{folder:folder}/{name:path}',
    responses={status.HTTP_200_OK: TAGGED})
def rename_piece(
        server: ServerDep, project: str, folder: PieceFolder, name: str,
        to: PieceName, if_match: IfMatch, response: Response
) -> Piece:
    """
    Rename a piece, and change the name in every piece that names it.
    The values of a galaxy or a lens and the runs of a setup are renamed
    too. A setup cannot be renamed while one of its runs waits or runs.
    """
    with _idle(server, project, folder, name):
        piece = piece_store.rename_piece(
            server.workspace, project, folder, name, to.name, if_match)
    return tagged(piece, response)


@router.delete(
    '/pieces/{folder:folder}/{name:path}',
    status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
def delete_piece(
        server: ServerDep, project: str, folder: PieceFolder, name: str,
        if_match: IfMatch, with_runs: bool = False
) -> None:
    """
    Delete a piece. The pieces that name it are not changed. Its files
    of data stay. The runs of a setup stay too, unless `with_runs` is
    true. A setup cannot be deleted while one of its runs waits or runs.
    """
    with _idle(server, project, folder, name):
        piece_store.delete_piece(
            server.workspace, project, folder, name, if_match, with_runs)


@router.post('/piece-text')
def format_piece(piece: PieceContent) -> PieceText:
    """
    Return the options of a piece as the text that a project has in its
    file, e.g. to copy a dataset to the clipboard.
    """
    return piece_store.piece_text(piece.content)


def _idle(
        server: Server, project: str, folder: str, name: str
) -> contextlib.AbstractContextManager[None]:
    """
    Return a context in which no job uses a piece, e.g. no run of a
    setup (see Jobs.idle).
    """
    return server.jobs.idle(
        piece_store.piece_path(server.workspace, project, folder, name))
