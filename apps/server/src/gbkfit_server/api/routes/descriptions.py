"""
The routes of what the library says of the pieces and the setups of
projects, saved or as they are edited, and of files of data.
"""

from typing import Annotated

from fastapi import APIRouter, Query

from gbkfit_server.api.dependencies import ServerDep
from gbkfit_server.describe import (
    data_files,
    dataset_sampling,
    datasets,
    galaxies,
    instruments,
    lenses,
    observations,
    problems,
    setups,
)
from gbkfit_server.describe.data_files import DataFile, DataFileRequest
from gbkfit_server.describe.dataset_checks import DatasetChecks
from gbkfit_server.describe.dataset_sampling import (
    DatasetSampling,
    DatasetSamplingRequest,
)
from gbkfit_server.describe.datasets import DatasetDescription
from gbkfit_server.describe.galaxies import GalaxyDescription
from gbkfit_server.describe.instruments import LSFDescription, PSFDescription
from gbkfit_server.describe.lenses import LensDescription
from gbkfit_server.describe.observations import ObservationDescription
from gbkfit_server.describe.setup_checks import SetupChecks
from gbkfit_server.describe.setups import SetupDescription
from gbkfit_server.model import Problems
from gbkfit_server.workspace.drafts import (
    Draft,
    GalaxyDraft,
    ObservationDraft,
    SetupDraft,
)


__all__ = [
    'router'
]


router = APIRouter()

type First = Annotated[
    tuple[str, ...],
    Query(description="Those to check first, in this order.")]


@router.post('/descriptions/galaxy')
def describe_galaxy(server: ServerDep, body: Draft) -> GalaxyDescription:
    """
    Describe a galaxy: its parameters, and its problems. Of one with an
    error, the parameters of its parts that have none.
    """
    return galaxies.describe_galaxy(server.workspace, body)


@router.post('/descriptions/galaxy-values')
def describe_galaxy_values(server: ServerDep, body: GalaxyDraft) -> Problems:
    """
    Return the problems of the options of a galaxy at the values of its
    parameters (e.g. a largest height that cuts the density of a disk);
    none of a galaxy or of values that are not valid, whose errors its
    description and its renders say.
    """
    return galaxies.galaxy_value_problems(server.workspace, body)


@router.post('/descriptions/lens')
def describe_lens(server: ServerDep, body: Draft) -> LensDescription:
    """Describe a lens: its parameters, and its problems."""
    return lenses.describe_lens(server.workspace, body)


@router.post('/descriptions/observation')
def describe_observation(
        server: ServerDep, body: ObservationDraft) -> ObservationDescription:
    """
    Describe an observation alone, with the pieces that it names: what
    it samples, on its own or as a dataset does, its PSF and its LSF,
    and its problems (those with its data are of the setups that pair
    them).
    """
    return observations.describe_observation(server.workspace, body)


@router.post('/descriptions/psf')
def describe_psf(server: ServerDep, body: Draft) -> PSFDescription:
    """Describe a PSF: its width, and its problems."""
    return instruments.describe_psf(server.workspace, body)


@router.post('/descriptions/lsf')
def describe_lsf(server: ServerDep, body: Draft) -> LSFDescription:
    """
    Describe an LSF: the units of its widths, which say what it needs to
    be drawn (e.g. those of wavelength the rest of a line), its width on
    an axis of velocities, and its problems.
    """
    return instruments.describe_lsf(server.workspace, body)


@router.post('/descriptions/noise')
def describe_noise(server: ServerDep, body: Draft) -> Problems:
    """Return the problems of a noise."""
    return problems.piece_problems(server.workspace, body, 'noise')


@router.post('/descriptions/fitter')
def describe_fitter(server: ServerDep, body: Draft) -> Problems:
    """Return the problems of a fitter."""
    return problems.piece_problems(server.workspace, body, 'fitters')


@router.post('/descriptions/setup')
def describe_setup(server: ServerDep, body: SetupDraft) -> SetupDescription:
    """
    Describe a setup, as it is saved or as it is edited: its parameters,
    each with what gives it its properties, what its observations sample
    as a fit makes them, the errors of its data, and its problems.
    """
    return setups.describe_setup(server.workspace, body)


@router.post('/descriptions/dataset')
def describe_dataset(server: ServerDep, body: Draft) -> DatasetDescription:
    """
    Describe a dataset from the headers of its files: what each has, as
    the dataset reads it, and what is wrong with them together (e.g.
    errors of another shape than their data).
    """
    return datasets.describe_dataset(server.workspace, body)


@router.post('/descriptions/dataset-values')
def describe_dataset_values(server: ServerDep, body: Draft) -> Problems:
    """
    Return the problems of the values of a dataset, which are read, of
    one whose files have none (e.g. a cube with a continuum).
    """
    return datasets.dataset_value_problems(server.workspace, body)


@router.post('/descriptions/dataset-sampling')
def describe_dataset_sampling(
        server: ServerDep, body: DatasetSamplingRequest) -> DatasetSampling:
    """
    Return the options of an observation that samples as a dataset does,
    with the PSF of the beam of its data.
    """
    return dataset_sampling.describe_dataset_sampling(
        server.workspace, body)


@router.post('/descriptions/data-file')
def describe_data_file(server: ServerDep, body: DataFileRequest) -> DataFile:
    """
    Describe a file of data from its headers, its arrays as a dataset of
    them is to read them, and how it was prepared.
    """
    return data_files.describe_data_file(server.workspace, body)


@router.get('/setup-checks')
def check_setups(
        server: ServerDep, project: str, first: First = ()) -> SetupChecks:
    """
    Return what is wrong with each setup of a project, as it is saved,
    or why it cannot be fitted. Those of many setups take a while to
    check: it answers soon with those that are, and is to be asked again
    while some are left.
    """
    checks, nleft = server.setup_checks.of(project, first)
    return SetupChecks(checks=checks, nleft=nleft)


@router.get('/dataset-checks')
def check_datasets(
        server: ServerDep, project: str, first: First = ()) -> DatasetChecks:
    """
    Return what each dataset of a project is, as it is saved: the arrays
    of its files, by their headers, and what is wrong with it. It
    answers as /setup-checks does, soon, and is to be asked again while
    some are left.
    """
    checks, nleft = server.dataset_checks.of(project, first)
    return DatasetChecks(checks=checks, nleft=nleft)
