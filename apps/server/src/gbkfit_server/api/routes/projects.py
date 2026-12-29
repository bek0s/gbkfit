"""The routes of the workspace: its projects."""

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
    Return the projects of the workspace, by their paths. A link to one
    elsewhere is one too.
    """
    return project_folders.list_projects(server.workspace)


@router.post(
    '/projects', status_code=status.HTTP_201_CREATED,
    responses={status.HTTP_201_CREATED: TAGGED})
def create_project(
        server: ServerDep, new: ProjectPath, response: Response) -> Project:
    """Create a project, with the folders of its pieces."""
    project_folders.create_project(server.workspace, new.path)
    return tagged(server.overviews.read(new.path), response)


@router.get(
    '/projects/{project:path}', responses={status.HTTP_200_OK: TAGGED})
def read_project(
        server: ServerDep, project: str, response: Response) -> Project:
    """
    Return the index of a project: its pieces, and how they name each
    other.
    """
    return tagged(server.overviews.read(project), response)


@router.patch(
    '/projects/{project:path}', responses={status.HTTP_200_OK: TAGGED})
def rename_project(
        server: ServerDep, project: str, to: ProjectPath, response: Response
) -> Project:
    """
    Move a project to another folder of the workspace; not while a run
    or a preparation of it waits or is running.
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
    Delete a project and all its files (its data and runs too), or the
    link to one elsewhere, which stays there; not while a run or a
    preparation of it waits or is running.
    """
    with server.jobs.idle(project):
        project_folders.delete_project(server.workspace, project)


@router.post('/migrations', status_code=status.HTTP_201_CREATED)
def migrate_project(server: ServerDep, request: MigrationRequest) -> Migration:
    """
    Bring a project made with an older GBKFIT to the current format, in
    place, beside a copy of it as it was. Not while a run or a
    preparation of it waits or is running.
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
    """Write the notes of a project."""
    return tagged(
        project_folders.write_notes(
            server.workspace, project, notes.text, if_match), response)
