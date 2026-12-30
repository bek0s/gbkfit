"""The routes of the projects of the workspace."""

from fastapi import APIRouter, Response, status

from gbkfit_server.api.dependencies import (
    TAGGED,
    IfMatch,
    ServerDep,
    tagged,
)
from gbkfit_server.workspace import projects as project_folders
from gbkfit_server.workspace.overview import Project
from gbkfit_server.workspace.projects import (
    Migration,
    MigrationRequest,
    Notes,
    NotesText,
    ProjectPath,
    ProjectSummary,
)


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/projects')
def list_projects(server: ServerDep) -> tuple[ProjectSummary, ...]:
    """
    Return the projects of the workspace, sorted by path. A link in the
    workspace to a project elsewhere counts as a project.
    """
    return project_folders.list_projects(server.workspace)


@router.post(
    '/projects', status_code=status.HTTP_201_CREATED,
    responses={status.HTTP_201_CREATED: TAGGED})
def create_project(
        server: ServerDep, new: ProjectPath, response: Response) -> Project:
    """Create a project, with an empty folder for each kind of piece."""
    project_folders.create_project(server.workspace, new.path)
    return tagged(server.overviews.read(new.path), response)


@router.get(
    '/projects/{project:path}', responses={status.HTTP_200_OK: TAGGED})
def read_project(
        server: ServerDep, project: str, response: Response) -> Project:
    """
    Return the index of a project: its pieces, and which pieces name
    which.
    """
    return tagged(server.overviews.read(project), response)


@router.patch(
    '/projects/{project:path}', responses={status.HTTP_200_OK: TAGGED})
def rename_project(
        server: ServerDep, project: str, to: ProjectPath, response: Response
) -> Project:
    """
    Move a project to another folder of the workspace. A project cannot
    be moved while one of its runs or preparations waits or runs.
    """
    with server.jobs.idle(project):
        renamed = project_folders.rename_project(
            server.workspace, project, to.path)
    return tagged(server.overviews.read(renamed), response)


@router.delete(
    '/projects/{project:path}', status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response)
def delete_project(server: ServerDep, project: str) -> None:
    """
    Delete a project with all its files, also the data and the runs. If
    the project is a link to a folder elsewhere, only the link is
    deleted. A project cannot be deleted while one of its runs or
    preparations waits or runs.
    """
    with server.jobs.idle(project):
        project_folders.delete_project(server.workspace, project)


@router.post('/migrations', status_code=status.HTTP_201_CREATED)
def migrate_project(server: ServerDep, request: MigrationRequest) -> Migration:
    """
    Convert a project of an older version of GBKFIT to the current
    format. The server first makes a copy of the project beside it. A
    project cannot be migrated while one of its runs or preparations
    waits or runs.
    """
    with server.jobs.idle(request.project):
        return project_folders.migrate_project(
            server.workspace, request.project)


@router.get(
    '/notes/{project:path}', responses={status.HTTP_200_OK: TAGGED})
def read_notes(
        server: ServerDep, project: str, response: Response) -> Notes:
    """Return the notes of a project."""
    return tagged(
        project_folders.read_notes(server.workspace, project), response)


@router.put(
    '/notes/{project:path}', responses={status.HTTP_200_OK: TAGGED})
def write_notes(
        server: ServerDep, project: str, notes: NotesText, if_match: IfMatch,
        response: Response
) -> Notes:
    """Replace the notes of a project."""
    return tagged(
        project_folders.write_notes(
            server.workspace, project, notes.text, if_match), response)
