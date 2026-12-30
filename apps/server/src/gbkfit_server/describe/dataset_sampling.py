"""
The options that a dataset gives an observation: the sampling, and the
PSF that has the beam of the data.
"""

from typing import cast

import gbkfit.project
from gbkfit.dataset import Dataset
from gbkfit.observation import Observation, observation_parser
from gbkfit_server.errors import input_errors
from gbkfit_server.model import Model, Options
from gbkfit_server.workspace.drafts import PieceOrOptions
from gbkfit_server.workspace.named_pieces import load_dataset
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'DatasetSampling',
    'DatasetSamplingRequest',
    'dataset_sampling',
    'describe_dataset_sampling'
]


class DatasetSamplingRequest(Model):
    """A dataset that gives an observation its sampling."""
    project: str
    dataset: PieceOrOptions
    type: str | None = None
    """
    The type of the observation; null for the type that fits the
    dataset.
    """


class DatasetSampling(Model):
    """
    The options of an observation that has the sampling of a dataset.
    """
    type: str
    """The type of the observation."""
    sampling: Options
    """
    The options of the sampling. An option is null if an observation can
    only take it from the data of a fit, e.g. the regions.
    """
    psf: Options | None
    """
    The options of a PSF that has the beam of the data; null if there is
    a `psf_problem`.
    """
    psf_problem: str | None
    """Why the data give no PSF; null if they give one."""


def describe_dataset_sampling(
        workspace: Workspace, request: DatasetSamplingRequest
) -> DatasetSampling:
    """
    Return the options that a dataset of a request gives an observation
    (see dataset_sampling).
    """
    return dataset_sampling(
        workspace.open_project(request.project), request.dataset,
        request.type)


def dataset_sampling(
        project: gbkfit.project.Project, dataset: PieceOrOptions,
        type_: str | None = None
) -> DatasetSampling:
    """
    Return the options that a dataset gives an observation.

    Parameters
    ----------
    project : Project
        The project of the dataset.
    dataset : str or dict
        The name of the dataset, or its options.
    type_ : str, optional
        The type of the observation. The default is the type that fits
        the dataset.

    Raises
    ------
    Invalid
        If there is no such type of observation, if the dataset cannot
        be read, or if the type cannot have the data of the dataset.
    """
    data = load_dataset(project, dataset)
    with input_errors():
        kind = _kind_of(data) if type_ is None else cast(
            type[Observation], observation_parser.registered_class(type_))
        sampling = dict.fromkeys(
            key for key in kind.options_from_data(data) if key != 'unit'
        ) | kind.data_options(data)
    psf, why = _psf_of(data)
    return DatasetSampling(
        type=kind.type(), sampling=sampling, psf=psf, psf_problem=why)


def _psf_of(data: Dataset) -> tuple[Options | None, str | None]:
    """
    Return the options of a PSF that has the beam of a dataset, and why
    there is none. One of the two is None. The beam is that of the first
    data item that has a beam.
    """
    beam = next((
        beam for item in data.values() if (beam := item.beam()) is not None),
        None)
    if beam is None:
        return None, "the data have no beam"
    if beam.spectral is not None:
        return None, (
            "the data have a beam for each channel, which a table of the PSF "
            "gives (prep psf_casa_beams)")
    return dict(
        type='gauss', bmaj=float(beam.bmaj), bmin=float(beam.bmin),
        bpa=float(beam.bpa)), None


def _kind_of(data: Dataset) -> type[Observation]:
    """Return the class of the observations that fit a dataset."""
    return next(
        kind for kind in observation_parser.registered_classes().values()
        if issubclass(kind, Observation)
        and isinstance(data, kind.dataset_class))
