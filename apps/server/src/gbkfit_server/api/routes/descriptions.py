"""
The routes that describe pieces, setups and files of data with the
library. A piece can be a saved one, or have the options that a user is
editing.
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
    Query(description="The names to check first, in this order.")]


@router.post('/descriptions/galaxy')
def describe_galaxy(server: ServerDep, body: Draft) -> GalaxyDescription:
    """
    Return the parameters and the problems of a galaxy. If the galaxy
    has an error, the parameters are those of the parts without an
    error.
    """
    return galaxies.describe_galaxy(server.workspace, body)


@router.post('/descriptions/galaxy-values')
def describe_galaxy_values(server: ServerDep, body: GalaxyDraft) -> Problems:
    """
    Return the problems that the options of a galaxy have only at the
    given values of its parameters. An example is a largest height that
    cuts off the density of a disk. If the galaxy or the values are not
    valid, the list is empty: `/descriptions/galaxy` and the renders
    report the errors.
    """
    return galaxies.galaxy_value_problems(server.workspace, body)


@router.post('/descriptions/lens')
def describe_lens(server: ServerDep, body: Draft) -> LensDescription:
    """Return the parameters and the problems of a lens."""
    return lenses.describe_lens(server.workspace, body)


@router.post('/descriptions/observation')
def describe_observation(
        server: ServerDep, body: ObservationDraft) -> ObservationDescription:
    """
    Return what an observation samples, its PSF, its LSF and its
    problems, with the pieces that it names. An observation that takes
    its sampling from data is described with a dataset. Problems between
    an observation and its data are in the description of the setup.
    """
    return observations.describe_observation(server.workspace, body)


@router.post('/descriptions/psf')
def describe_psf(server: ServerDep, body: Draft) -> PSFDescription:
    """Return the width and the problems of a PSF."""
    return instruments.describe_psf(server.workspace, body)


@router.post('/descriptions/lsf')
def describe_lsf(server: ServerDep, body: Draft) -> LSFDescription:
    """
    Return the units, the width and the problems of an LSF. The units
    tell what is needed to draw the LSF: widths in a unit of wavelength
    need the rest of a line. The width is on an axis of velocities.
    """
    return instruments.describe_lsf(server.workspace, body)


@router.post('/descriptions/noise')
def describe_noise(server: ServerDep, body: Draft) -> Problems:
    """Return the problems of a noise model."""
    return problems.piece_problems(server.workspace, body, 'noise')


@router.post('/descriptions/fitter')
def describe_fitter(server: ServerDep, body: Draft) -> Problems:
    """Return the problems of a fitter."""
    return problems.piece_problems(server.workspace, body, 'fitters')


@router.post('/descriptions/setup')
def describe_setup(server: ServerDep, body: SetupDraft) -> SetupDescription:
    """
    Return the description of a setup, saved or as it is edited. It has
    the parameters, each with the file that sets its properties, what
    the observations sample in a fit, the errors of the data, and the
    problems.
    """
    return setups.describe_setup(server.workspace, body)


@router.post('/descriptions/dataset')
def describe_dataset(server: ServerDep, body: Draft) -> DatasetDescription:
    """
    Return the arrays that a dataset reads from its files, and the
    problems of the dataset, e.g. errors with a different shape than the
    data. The server reads only the headers of the files.
    """
    return datasets.describe_dataset(server.workspace, body)


@router.post('/descriptions/dataset-values')
def describe_dataset_values(server: ServerDep, body: Draft) -> Problems:
    """
    Return the problems in the values of a dataset, e.g. a cube that has
    a continuum. The server reads the values, so the files must be
    readable and fit together.
    """
    return datasets.dataset_value_problems(server.workspace, body)


@router.post('/descriptions/dataset-sampling')
def describe_dataset_sampling(
        server: ServerDep, body: DatasetSamplingRequest) -> DatasetSampling:
    """
    Return the options of an observation with the same sampling as a
    dataset. Its PSF is the beam in the header of the data.
    """
    return dataset_sampling.describe_dataset_sampling(
        server.workspace, body)


@router.post('/descriptions/data-file')
def describe_data_file(server: ServerDep, body: DataFileRequest) -> DataFile:
    """
    Return the arrays in a file of data, from its headers, as a dataset
    with the given options would read them. If GBKFIT prepared the file,
    the description also tells how.
    """
    return data_files.describe_data_file(server.workspace, body)


@router.get('/setup-checks')
def check_setups(
        server: ServerDep, project: str, first: First = ()) -> SetupChecks:
    """
    Return the problems of each saved setup of a project, and why a
    setup cannot be fitted. To check many setups takes time. The server
    answers soon, with the setups that it has checked. Send the request
    again until `nleft` is 0.
    """
    checks, nleft = server.setup_checks.of(project, first)
    return SetupChecks(checks=checks, nleft=nleft)


@router.get('/dataset-checks')
def check_datasets(
        server: ServerDep, project: str, first: First = ()) -> DatasetChecks:
    """
    Return the description of each saved dataset of a project, with its
    problems. The server reads only the headers of the files. It answers
    soon, with the datasets that it has checked. Send the request again
    until `nleft` is 0.
    """
    checks, nleft = server.dataset_checks.of(project, first)
    return DatasetChecks(checks=checks, nleft=nleft)
