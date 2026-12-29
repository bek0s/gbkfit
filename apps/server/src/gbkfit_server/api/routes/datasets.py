"""The routes of the datasets of projects: checked and drawn."""

from typing import Any, Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel, Field

from gbkfit_server.api.dependencies import FRAME_RESPONSES, ServerDep
from gbkfit_server.describe import datasets
from gbkfit_server.describe.problems import Problem
from gbkfit_server.processes import frames
from gbkfit_server.views.datasets import DatasetPictureInfo


__all__ = [
    'router'
]


router = APIRouter()


class DatasetPictureRequest(BaseModel):
    """
    A dataset of a project to draw small (see Datasets.picture): the
    project, the dataset (a piece of the project by name, or its
    options) and the most pixels across.
    """
    project: str
    dataset: str | dict[str, Any]
    size: int = Field(64, ge=2, le=256)


class DatasetMapRequest(BaseModel):
    """
    A map of a dataset of a project to look at (see Datasets.map): the
    project, the dataset (a piece of the project by name, or its
    options) and the name of its item (e.g. 'moment1').
    """
    project: str
    dataset: str | dict[str, Any]
    item: str


class DatasetMomentsRequest(BaseModel):
    """
    A dataset of a cube of a project to measure the quick moment maps of
    (see Datasets.moments): the project, the dataset (a piece of the
    project by name, or its options), the signal-to-noise ratio of the
    seeds of the mask of its signal (0: all its voxels), the method, and
    the range of its channels (the first and the last, inclusive; null:
    all).
    """
    project: str
    dataset: str | dict[str, Any]
    snr: float = 5
    method: Literal['moments', 'gauss_hermite'] = 'moments'
    channels: tuple[int, int] | None = None


class DatasetRequest(BaseModel):
    """
    A dataset to check: the project of its piece, and its options (its
    files relative to the project).
    """
    project: str
    dataset: dict[str, Any]


@router.post('/datasets/check')
def check_dataset(server: ServerDep, request: DatasetRequest) -> list[Problem]:
    """
    Check how the files of a dataset of the options of a piece of a
    project fit together, from their headers alone, without reading
    their data (e.g. errors of another shape than their data): its
    problems, each at the path of its option (see gbkfit's check_files).
    """
    return [
        Problem.model_validate(problem)
        for problem in datasets.check_dataset(
            server.workspace, request.project, request.dataset)]


@router.post('/datasets/check-values')
def check_dataset_values(
        server: ServerDep, request: DatasetRequest) -> list[Problem]:
    """
    Check the values of a dataset of the options of a piece of a
    project, which are read, for one whose files have no errors
    (see check_dataset; e.g. a cube with a continuum): its problems,
    each at the path of its option (see gbkfit's check_values).
    """
    return [
        Problem.model_validate(problem)
        for problem in datasets.check_dataset_values(
            server.workspace, request.project, request.dataset)]


@router.post('/datasets/picture')
def dataset_picture(
        server: ServerDep, request: DatasetPictureRequest
) -> DatasetPictureInfo:
    """
    Draw a dataset of a project small (see Datasets.picture): of a cube,
    its light summed over its channels; of maps, its velocities, if it
    has them, else its first map.
    """
    return DatasetPictureInfo.model_validate(
        server.datasets.picture(
            request.project, request.dataset, request.size),
        from_attributes=True)


@router.post(
    '/datasets/map', response_class=Response, responses=FRAME_RESPONSES)
def dataset_map(server: ServerDep, request: DatasetMapRequest) -> Response:
    """
    Return a map of a dataset of a project as a fit has it (see
    Datasets.map): a frame of one array, by the name of its item (ny,
    nx; NaN where a value is left out), whose header has its unit.
    """
    values, unit = server.datasets.map(
        request.project, request.dataset, request.item)
    return Response(
        frames.array_frame(
            dict(unit=unit), [(dict(name=request.item), values)]),
        media_type='application/octet-stream')


@router.post(
    '/datasets/moments', response_class=Response, responses=FRAME_RESPONSES)
def dataset_moments(
        server: ServerDep, request: DatasetMomentsRequest) -> Response:
    """
    Return the quick moment maps of a dataset of a cube of a project, as
    a fit has it (see Datasets.moments), as a frame of arrays (ny, nx)
    named so (as /views/moments), whose header says whether they are of
    all the voxels the dataset keeps, whatever the signal-to-noise
    ratio, as these are its signal alone (is_signal_alone; e.g. by the
    mask of its light).
    """
    moments = server.datasets.moments(
        request.project, request.dataset, request.snr, request.method,
        request.channels)
    return Response(
        frames.array_frame(
            dict(is_signal_alone=moments.is_signal_alone),
            [(dict(name=name), data) for name, data in moments.maps.items()]),
        media_type='application/octet-stream')
