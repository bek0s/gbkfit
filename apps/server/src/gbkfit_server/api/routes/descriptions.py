"""
The routes of what the library says of options: of galaxies, lenses,
observations, the parts they share, fitters and setups.
"""

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from gbkfit_server.api.dependencies import ServerDep
from gbkfit_server.describe.dataset_sampling import (
    DatasetSampling,
    DatasetSamplingRequest,
)
from gbkfit_server.describe.galaxies import GalaxyInfo
from gbkfit_server.describe.instruments import LSFDescription, PSFDescription
from gbkfit_server.describe.lenses import LensInfo
from gbkfit_server.describe.observations import ObservationDescription
from gbkfit_server.describe.setups import SetupInfo
from gbkfit_server.model import Problem, Problems
from gbkfit_server.workspace.drafts import Draft, ObservationDraft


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
    return server.galaxies.check_values(
        request.project, request.galaxy, request.properties)


@router.post('/lenses/describe')
def lens_parameters(server: ServerDep, request: LensRequest) -> LensInfo:
    """
    Describe a lens of the options of a piece of a project: its
    parameters (by the names of the lens) and its problems.
    """
    return LensInfo.model_validate(
        server.lenses.describe(request.project, request.lens),
        from_attributes=True)


@router.post('/descriptions/observation')
def describe_observation(
        server: ServerDep, body: ObservationDraft) -> ObservationDescription:
    """
    Describe an observation alone, with the pieces that it names: what
    it samples, on its own or as a dataset does, its PSF and its LSF,
    and its problems (those with its data are of the setups that pair
    them).
    """
    return server.descriptions.observation(body)


@router.post('/descriptions/dataset')
def describe_dataset(server: ServerDep, body: Draft) -> Problems:
    """
    Return the problems of the files of a dataset, from their headers
    alone (e.g. errors of another shape than their data).
    """
    return server.descriptions.dataset(body)


@router.post('/descriptions/dataset-values')
def describe_dataset_values(server: ServerDep, body: Draft) -> Problems:
    """
    Return the problems of the values of a dataset, which are read, of
    one whose files have none (e.g. a cube with a continuum).
    """
    return server.descriptions.dataset_values(body)


@router.post('/descriptions/dataset-sampling')
def describe_dataset_sampling(
        server: ServerDep, body: DatasetSamplingRequest) -> DatasetSampling:
    """
    Return the options of an observation that samples as a dataset does,
    with the PSF of the beam of its data.
    """
    return server.descriptions.dataset_sampling(body)


@router.post('/descriptions/psf')
def describe_psf(server: ServerDep, body: Draft) -> PSFDescription:
    """Describe a PSF: its width, and its problems."""
    return server.descriptions.psf(body)


@router.post('/descriptions/lsf')
def describe_lsf(server: ServerDep, body: Draft) -> LSFDescription:
    """
    Describe an LSF: the units of its widths, which say what it needs to
    be drawn (e.g. those of wavelength the rest of a line), its width on
    an axis of velocities, and its problems.
    """
    return server.descriptions.lsf(body)


@router.post('/descriptions/noise')
def describe_noise(server: ServerDep, body: Draft) -> Problems:
    """Return the problems of a noise."""
    return server.descriptions.noise(body)


@router.post('/descriptions/fitter')
def describe_fitter(server: ServerDep, body: Draft) -> Problems:
    """Return the problems of a fitter."""
    return server.descriptions.fitter(body)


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
