"""
The routes of what the library says of options: of galaxies, lenses,
observations, the parts they share, fitters and setups.
"""

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel

from gbkfit_server.api.dependencies import ServerDep
from gbkfit_server.describe import shared_parts
from gbkfit_server.describe.galaxies import GalaxyInfo
from gbkfit_server.describe.lenses import LensInfo
from gbkfit_server.describe.observations import (
    DatasetGivesInfo,
    ObservationInfo,
)
from gbkfit_server.describe.problems import Problem
from gbkfit_server.describe.setups import SetupInfo
from gbkfit_server.describe.shared_parts import PartInfo
from gbkfit_server.scene.sampling import SamplingInfo


__all__ = [
    'router'
]


router = APIRouter()


class GalaxyRequest(BaseModel):
    """
    A galaxy to describe: the project of its piece, and its options (its
    files relative to the project).
    """
    project: str
    galaxy: dict[str, Any]


class GalaxyValuesRequest(GalaxyRequest):
    """
    A galaxy to check at the values of its parameters (numbers, or lists
    of them for vectors; the defaults for those not given).
    """
    properties: dict[str, Any] = {}


class LensRequest(BaseModel):
    """
    A lens to describe: the project of its piece, and its options (its
    files relative to the project).
    """
    project: str
    lens: dict[str, Any]


class ObservationRequest(BaseModel):
    """
    An observation to describe, alone (without data): its project, and
    the observation (a piece of the project by name, or its options: the
    pieces it names, of the project; its files relative to it).
    """
    project: str
    observation: str | dict[str, Any]


class DatasetGivesRequest(BaseModel):
    """
    A dataset to copy into an observation of a type
    (see Observations.of_dataset): the project, the dataset (a piece of
    the project by name, or its options), and the type of the
    observation (null for that of such data).
    """
    project: str
    dataset: str | dict[str, Any]
    type: str | None = None


class PartRequest(BaseModel):
    """
    A part that observations share to describe: the project of its
    piece, its family (a PSF, an LSF or a noise) and its options (its
    files relative to the project).
    """
    project: str
    family: Literal['psf', 'lsf', 'noise']
    part: dict[str, Any]


class FitterRequest(BaseModel):
    """
    A fitter to describe: the project of its piece and its options (its
    files relative to the project).
    """
    project: str
    fitter: dict[str, Any]


class SetupRequest(BaseModel):
    """
    A setup to describe: its path (of a project, relative to the
    workspace) and its options (e.g. as it is edited, not saved yet).
    """
    path: str
    setup: dict[str, Any]


@router.post('/parameters')
def galaxy_parameters(server: ServerDep, request: GalaxyRequest) -> GalaxyInfo:
    """
    Describe a galaxy of the options of a piece of a project, as the
    library does without devices: the parameters it has, its problems,
    and its scale.
    """
    return GalaxyInfo.model_validate(
        server.galaxies.describe(request.project, request.galaxy),
        from_attributes=True)


@router.post('/galaxies/check-values')
def check_galaxy_values(
        server: ServerDep, request: GalaxyValuesRequest) -> list[Problem]:
    """
    Check the options of a galaxy of a piece of a project at the values
    of its parameters (e.g. a largest height that cuts the density of a
    disk): its problems, each at the path of its option (see gbkfit's
    Galaxy.value_problems).
    """
    return [
        Problem.model_validate(problem)
        for problem in server.galaxies.check_values(
            request.project, request.galaxy, request.properties)]


@router.post('/lenses/describe')
def lens_parameters(server: ServerDep, request: LensRequest) -> LensInfo:
    """
    Describe a lens of the options of a piece of a project: its
    parameters (by the names of the lens) and its problems.
    """
    return LensInfo.model_validate(
        server.lenses.describe(request.project, request.lens),
        from_attributes=True)


@router.post('/observations/describe')
def describe_observation(
        server: ServerDep, request: ObservationRequest) -> ObservationInfo:
    """
    Describe an observation of a project alone, without data, as the
    library does: its problems, each at the path of its option (see
    gbkfit's describe_observation), and what it takes from the data of a
    fit (see ObservationInfo). The problems of the data it is paired
    with are of the setups that pair them (see /setups/describe).
    """
    return ObservationInfo.model_validate(
        server.observations.describe(request.project, request.observation),
        from_attributes=True)


@router.post('/observations/sampling')
def observation_sampling(
        server: ServerDep, request: ObservationRequest) -> SamplingInfo:
    """
    Return the sampling of an observation of the options of a piece of a
    project alone (with the pieces it names): its field on the sky (its
    centre as the model measures positions, which galaxies are placed
    by, and its size), its slit or its regions, and its channels, as far
    as the library can make it (see Observations.sampling).
    """
    return SamplingInfo.model_validate(
        server.observations.sampling(request.project, request.observation),
        from_attributes=True)


@router.post('/observations/of-dataset')
def observation_of_dataset(
        server: ServerDep, request: DatasetGivesRequest) -> DatasetGivesInfo:
    """
    Return what a dataset gives an observation of a type (by default
    that of such data), to copy into it (e.g. a mock observation like
    those data, without them): the options of its sampling and the
    Gaussian of its beam (see Observations.of_dataset).
    """
    return DatasetGivesInfo.model_validate(
        server.observations.of_dataset(
            request.project, request.dataset, request.type),
        from_attributes=True)


@router.post('/observations/parts/describe')
def describe_part(server: ServerDep, request: PartRequest) -> PartInfo:
    """
    Describe a part that observations share (a PSF, an LSF or a noise)
    of the options of a piece of a project: its problems, each at the
    path of its option, and the units of the widths of an LSF.
    """
    return PartInfo.model_validate(
        shared_parts.describe_part(
            server.workspace, request.project, request.family, request.part),
        from_attributes=True)


@router.post('/fitters/describe')
def fitter_problems(
        server: ServerDep, request: FitterRequest) -> list[Problem]:
    """
    Describe a fitter of the options of a piece of a project: its
    problems, each at the path of its option.
    """
    return [
        Problem.model_validate(problem)
        for problem in server.fitters.describe(
            request.project, request.fitter)]


@router.post('/setups/describe')
def setup_description(server: ServerDep, request: SetupRequest) -> SetupInfo:
    """
    Describe a setup of a project of the given options (e.g. as it is
    edited), as the library does without devices: its parameters, each
    with the properties its layers give it and the file of the layer
    that does, its problems, and the errors of the data of each of its
    observations, as its fits count them.
    """
    return SetupInfo.model_validate(
        server.setups.describe(request.path, request.setup),
        from_attributes=True)
