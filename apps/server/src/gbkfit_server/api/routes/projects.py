"""
The routes of the workspace: its projects, its folders and its files of
text.
"""

import os
from typing import Annotated

from fastapi import APIRouter, Body, status
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from gbkfit_server.api.dependencies import ServerDep, check_idle
from gbkfit_server.workspace import projects as project_folders
from gbkfit_server.workspace.overview import ProjectInfo, project_overview
from gbkfit_server.workspace.workspace import FolderInfo, WorkspaceInfo


__all__ = [
    'router'
]


router = APIRouter()


class ProjectRename(BaseModel):
    """The new folder of a project, in the workspace."""
    path: str


class ProjectRequest(BaseModel):
    """A project to create or to migrate: its folder (its path)."""
    path: str


@router.get('/workspace')
def workspace(server: ServerDep) -> WorkspaceInfo:
    """Return the folder that the server serves."""
    folder = server.workspace.root
    return WorkspaceInfo(
        folder=folder, name=os.path.basename(folder) or folder,
        is_project=server.workspace.is_project)


@router.get('/projects')
def projects(server: ServerDep) -> list[str]:
    """List the paths of the projects of the workspace."""
    return server.workspace.projects()


@router.post('/projects', status_code=status.HTTP_201_CREATED)
def create_project(server: ServerDep, request: ProjectRequest) -> ProjectInfo:
    """Create a project, with the folders of its pieces."""
    return ProjectInfo.model_validate(
        project_folders.create_project(server.workspace, request.path),
        from_attributes=True)


@router.get('/projects/{path:path}')
def project(server: ServerDep, path: str) -> ProjectInfo:
    """
    Return a project: its pieces, setups and runs, which are followed
    from then on (see events).
    """
    overview = project_overview(server.workspace, path)
    server.runs.watch(path)
    return ProjectInfo.model_validate(overview, from_attributes=True)


@router.patch('/projects/{path:path}')
def rename_project(
        server: ServerDep, path: str, request: ProjectRename) -> ProjectInfo:
    """
    Move a project to another folder of the workspace; not while jobs of
    it are queued, or a run of it is running.
    """
    check_idle(server, path)
    return ProjectInfo.model_validate(
        project_folders.rename_project(
            server.workspace, path, request.path),
        from_attributes=True)


@router.delete('/projects/{path:path}', status_code=status.HTTP_204_NO_CONTENT)
def delete_project(server: ServerDep, path: str) -> None:
    """
    Delete a project and all its files (its data and runs too); not
    while jobs of it are queued, or a run of it is running.
    """
    check_idle(server, path)
    project_folders.delete_project(server.workspace, path)


@router.post('/migrations', status_code=status.HTTP_201_CREATED)
def migrate_project(server: ServerDep, request: ProjectRequest) -> str:
    """
    Update a project made with an older GBKFIT to the current format, in
    place; return the path of a copy of it as it was, made beside it.
    Not while jobs of it are queued, or a run of it is running.
    """
    check_idle(server, request.path)
    return project_folders.migrate_project(server.workspace, request.path)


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
