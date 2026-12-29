"""The routes of the jobs."""

from typing import Any

from fastapi import APIRouter, status
from pydantic import BaseModel

from gbkfit_server.api.dependencies import ServerDep
from gbkfit_server.runs.jobs import JobInfo, Task


__all__ = [
    'router'
]


router = APIRouter()


class JobRequest(BaseModel):
    """
    A job to run: its task, and the options of the task
    (see gbkfit.tasks), with their paths relative to the workspace. eval
    and fit need a configuration ('config'), and write their run in the
    runs of its setup, unless they give its folder ('output_dir');
    resume needs the folder of the run of the fit ('output_dir'); prep
    needs the folder of the prepared files ('output_dir'), where they
    are kept as imported files are (an identical file is reused; a name
    taken is numbered), and how they were prepared is recorded
    (see PreparationInfo). A job of prep can be a preview: its files
    stay apart, to be looked at, until kept (POST /jobs/{id}/keep);
    previews not kept are removed in time.
    """
    task: Task
    options: dict[str, Any] = {}
    preview: bool = False


@router.get('/jobs')
async def jobs(server: ServerDep) -> list[JobInfo]:
    """List the jobs, oldest first."""
    return [JobInfo.model_validate(job.info()) for job in server.jobs.all()]


@router.post('/jobs', status_code=status.HTTP_201_CREATED)
async def submit_job(server: ServerDep, request: JobRequest) -> JobInfo:
    """Queue a job, which starts when there is room."""
    job = server.jobs.submit(request.task, request.options, request.preview)
    return JobInfo.model_validate(job.info())


@router.get('/jobs/{id_}')
async def job(server: ServerDep, id_: str) -> JobInfo:
    """Return a job."""
    return JobInfo.model_validate(server.jobs.get(id_).info())


@router.post('/jobs/{id_}/stop')
async def stop_job(server: ServerDep, id_: str) -> JobInfo:
    """
    Stop a job: cancel it if queued, or interrupt it if running, as
    Ctrl-C does (e.g. a fit ends with its best so far).
    """
    return JobInfo.model_validate(server.jobs.stop(id_).info())


@router.post('/jobs/{id_}/keep')
async def keep_job(server: ServerDep, id_: str) -> JobInfo:
    """
    Keep the files of a preview of prep into the folder of its
    output_dir (see JobRequest); the job then gives the files kept.
    """
    return JobInfo.model_validate((await server.jobs.keep(id_)).info())
