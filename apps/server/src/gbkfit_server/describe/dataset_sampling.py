"""
What a dataset gives an observation, to copy into it: its sampling, and
its beam as the PSF.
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
    """A dataset whose sampling an observation takes."""
    project: str
    dataset: PieceOrOptions
    type: str | None = None
    """That of the observation; null: that of such data."""


class DatasetSampling(Model):
    """The options of an observation that samples as a dataset does."""
    type: str
    """That of the observation."""
    sampling: Options
    """
    Those of its sampling; null for one that is only taken from the data
    of a fit (e.g. their regions).
    """
    psf: Options | None
    """That of the beam of the data; null: see psf_problem."""
    psf_problem: str | None
    """Why the data give no PSF; null: they do."""


def describe_dataset_sampling(
        workspace: Workspace, request: DatasetSamplingRequest
) -> DatasetSampling:
    """Return what a dataset gives an observation (see below)."""
    return dataset_sampling(
        workspace.open_project(request.project), request.dataset,
        request.type)


def dataset_sampling(
        project: gbkfit.project.Project, dataset: PieceOrOptions,
        type_: str | None = None
) -> DatasetSampling:
    """
    Return what a dataset of a project gives an observation of a type.

    Raises
    ------
    Invalid
        If the type is not one of an observation, or the dataset cannot
        be read, or is of another kind of data.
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
    Return the options of the PSF of the beam of data, the first that
    they have; None if they give none, and why.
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
    """Return the class of the observations of the kind of a dataset."""
    return next(
        kind for kind in observation_parser.registered_classes().values()
        if issubclass(kind, Observation)
        and isinstance(data, kind.dataset_class))
