"""
What the library says of the pieces and the setups of the projects of a
workspace, saved or as they are edited (see Descriptions).
"""

import numpy as np

import gbkfit.project
from gbkfit.config import TypedParser
from gbkfit.fitting import fitter_parser
from gbkfit.model import LineCatalogue
from gbkfit.observation import noise_parser
from gbkfit_server.errors import input_errors
from gbkfit_server.model import Options, Problems
from gbkfit_server.scene.responses import LSFChannels
from gbkfit_server.workspace.drafts import (
    Draft,
    GalaxyDraft,
    ObservationDraft,
    SetupDraft,
)
from gbkfit_server.workspace.named_pieces import given_values, piece_options
from gbkfit_server.workspace.piece_files import piece_file, setup_file
from gbkfit_server.workspace.setup_lines import SetupLines
from gbkfit_server.workspace.workspace import Workspace

from .dataset_sampling import (
    DatasetSampling,
    DatasetSamplingRequest,
    dataset_sampling,
)
from .datasets import (
    DatasetDescription,
    dataset_value_problems,
    describe_dataset,
)
from .galaxies import GalaxyDescription, describe_galaxy, galaxy_value_problems
from .instruments import (
    LSFDescription,
    PSFDescription,
    describe_lsf,
    describe_psf,
)
from .lenses import LensDescription, describe_lens
from .observations import (
    ObservationDescription,
    Regions,
    describe_observation,
    draw_regions,
)
from .problems import loaded
from .setups import SetupDescription, describe_setup


__all__ = [
    'Descriptions'
]


class Descriptions:
    """
    What the library says of the pieces and the setups of the projects
    of a workspace. Each raises NotFound if there is no such project, or
    no such piece in it.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace
        self._lines = SetupLines()

    def galaxy(self, draft: Draft) -> GalaxyDescription:
        """Describe a galaxy."""
        project = self._workspace.open_project(draft.project)
        return describe_galaxy(
            piece_options(project, 'galaxies', draft.content), project.path,
            self._lines.of(project))

    def galaxy_values(self, draft: GalaxyDraft) -> Problems:
        """Return the problems of the values of a galaxy."""
        project = self._workspace.open_project(draft.project)
        options = piece_options(project, 'galaxies', draft.content)
        given = given_values(project, draft.content, draft.values)
        return galaxy_value_problems(
            options, project.path, self._lines.of(project),
            given.properties)

    def lens(self, draft: Draft) -> LensDescription:
        """Describe a lens."""
        options, _ = self._piece(draft, 'lenses')
        return describe_lens(options)

    def observation(self, draft: ObservationDraft) -> ObservationDescription:
        """
        Describe an observation.

        Raises
        ------
        Invalid
            If the dataset that is to sample it cannot be read.
        """
        return describe_observation(*self._sampled(draft))

    def regions(
            self, draft: ObservationDraft
    ) -> tuple[Regions, dict[str, np.ndarray]]:
        """
        Draw the regions of an observation.

        Raises
        ------
        Invalid
            If it cannot be made or has none, or the dataset that is to
            sample it cannot be read.
        """
        return draw_regions(*self._sampled(draft))

    def psf(self, draft: Draft) -> PSFDescription:
        """Describe a PSF."""
        return describe_psf(*self._piece(draft, 'psfs'))

    def lsf(self, draft: Draft) -> LSFDescription:
        """Describe an LSF."""
        return describe_lsf(*self._piece(draft, 'lsfs'), LSFChannels())

    def noise(self, draft: Draft) -> Problems:
        """Return the problems of a noise."""
        return _problems(noise_parser, *self._piece(draft, 'noise'))

    def fitter(self, draft: Draft) -> Problems:
        """Return the problems of a fitter."""
        return _problems(fitter_parser, *self._piece(draft, 'fitters'))

    def setup(self, draft: SetupDraft) -> SetupDescription:
        """Describe a setup, saved or not."""
        project = self._workspace.open_project(draft.project)
        if draft.content is None:
            return describe_setup(setup_file(project, draft.setup))
        with input_errors():
            file = str(piece_file(project, 'setups', draft.setup))
        return describe_setup(file, draft.content)

    def dataset(self, draft: Draft) -> DatasetDescription:
        """Describe a dataset."""
        return describe_dataset(self._workspace, draft)

    def dataset_values(self, draft: Draft) -> Problems:
        """Return the problems of the values of a dataset."""
        return dataset_value_problems(self._workspace, draft)

    def dataset_sampling(self, request: DatasetSamplingRequest) \
            -> DatasetSampling:
        """
        Return what a dataset gives an observation.

        Raises
        ------
        Invalid
            If the dataset cannot be read, or is not of such an
            observation.
        """
        return dataset_sampling(
            self._workspace.open_project(request.project), request.dataset,
            request.type)

    def _sampled(self, draft: ObservationDraft) -> tuple[
            gbkfit.project.Project, Options, LineCatalogue, Options | None]:
        """
        Return the project of an observation, its options, the lines
        that it may name, and the sampling that a dataset gives it.
        """
        project = self._workspace.open_project(draft.project)
        given = None if draft.dataset is None \
            else dataset_sampling(project, draft.dataset).sampling
        return project, piece_options(
            project, 'observations', draft.content), \
            self._lines.of(project), given

    def _piece(self, draft: Draft, folder: str) -> tuple[Options, str]:
        """
        Return the options of a piece of a folder of its project, and
        the path of the project.
        """
        project = self._workspace.open_project(draft.project)
        return piece_options(project, folder, draft.content), project.path


def _problems(
        parser: TypedParser, options: Options, folder: str) -> Problems:
    """
    Return the problems of a part that a parser makes, its files
    relative to a folder.
    """
    problems, _ = loaded(parser, options, folder)
    return Problems(problems=problems)
