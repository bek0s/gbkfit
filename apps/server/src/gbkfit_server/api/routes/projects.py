"""
The routes of the workspace: its projects, its folders and its files of
text.
"""

from typing import Annotated

from fastapi import APIRouter, Body, status
from fastapi.responses import PlainTextResponse

from gbkfit_server.api.dependencies import ServerDep, idle
from gbkfit_server.workspace import projects as project_folders
from gbkfit_server.workspace.overview import Project
from gbkfit_server.workspace.projects import (
    Migration,
    MigrationRequest,
    ProjectName,
    ProjectPath,
)
from gbkfit_server.workspace.workspace import FolderInfo


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/projects')
def projects(server: ServerDep) -> tuple[ProjectName, ...]:
    """Return the projects of the workspace, by their paths."""
    return project_folders.list_projects(server.workspace)


@router.post('/projects', status_code=status.HTTP_201_CREATED)
def create_project(server: ServerDep, new: ProjectPath) -> Project:
    """Create a project, with the folders of its pieces."""
    project_folders.create_project(server.workspace, new.path)
    return server.overviews.read(new.path)


@router.get('/projects/{project:path}')
def project(server: ServerDep, project: str) -> Project:
    """
    Return the index of a project: its pieces, and how they name each
    other.
    """
    return server.overviews.read(project)


@router.patch('/projects/{project:path}')
def rename_project(
        server: ServerDep, project: str, to: ProjectPath) -> Project:
    """
    Move a project to another folder of the workspace; not while a run
    or a preparation of it waits or is running.
    """
    with idle(server, project):
        renamed = project_folders.rename_project(
            server.workspace, project, to.path)
    return server.overviews.read(renamed)


@router.delete(
    '/projects/{project:path}', status_code=status.HTTP_204_NO_CONTENT)
def delete_project(server: ServerDep, project: str) -> None:
    """
    Delete a project and all its files (its data and runs too); not
    while a run or a preparation of it waits or is running.
    """
    with idle(server, project):
        project_folders.delete_project(server.workspace, project)


@router.post('/migrations', status_code=status.HTTP_201_CREATED)
def migrate_project(server: ServerDep, request: MigrationRequest) -> Migration:
    """
    Bring a project made with an older GBKFIT to the current format, in
    place, beside a copy of it as it was. Not while a run or a
    preparation of it waits or is running.
    """
    with idle(server, request.project):
        return project_folders.migrate_project(
            server.workspace, request.project)


@router.get('/folders/{path:path}')
def folder(server: ServerDep, path: str) -> FolderInfo:
    """
    Return a folder: its folders and its files ('.': the workspace).
    """
    return FolderInfo.model_validate(
        server.workspace.folder(path), from_attributes=True)


@router.get('/files/{path:path}', response_class=PlainTextResponse)
def read_file(server: ServerDep, path: str) -> str:
    """Return the text of a file (e.g. a piece or a setup)."""
    return server.workspace.read_text(path)


@router.put('/files/{path:path}', status_code=status.HTTP_204_NO_CONTENT)
def write_file(
        server: ServerDep,
        path: str,
        text: Annotated[str, Body(media_type='text/plain')] = ''
) -> None:
    """
    Write the text of a file, and its folders; no text (an empty body)
    writes an empty file (e.g. notes cleared).
    """
    server.workspace.write_text(path, text)
