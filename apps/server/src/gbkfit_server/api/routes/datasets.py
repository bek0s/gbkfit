"""The routes of the datasets of projects: checked and drawn."""

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from gbkfit_server.api.dependencies import ServerDep
from gbkfit_server.describe import datasets
from gbkfit_server.model import Problem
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
    return datasets.check_dataset(
        server.workspace, request.project, request.dataset)


@router.post('/datasets/check-values')
def check_dataset_values(
        server: ServerDep, request: DatasetRequest) -> list[Problem]:
    """
    Check the values of a dataset of the options of a piece of a
    project, which are read, for one whose files have no errors
    (see check_dataset; e.g. a cube with a continuum): its problems,
    each at the path of its option (see gbkfit's check_values).
    """
    return datasets.check_dataset_values(
        server.workspace, request.project, request.dataset)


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
