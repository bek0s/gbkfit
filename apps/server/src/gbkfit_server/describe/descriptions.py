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
    PieceOrOptions,
    SetupDraft,
)
from gbkfit_server.workspace.named_pieces import piece_options
from gbkfit_server.workspace.piece_files import piece_file, setup_file
from gbkfit_server.workspace.setup_lines import SetupLines
from gbkfit_server.workspace.workspace import Workspace

from .dataset_sampling import (
    DatasetSampling,
    DatasetSamplingRequest,
    dataset_sampling,
)
from .datasets import dataset_problems, dataset_value_problems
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
    of a workspace. Each raises NotFound if there is no such project.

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
            draft.content, project.path, self._lines.of(project))

    def galaxy_values(self, draft: GalaxyDraft) -> Problems:
        """
        Return the problems of the values of a galaxy.

        Raises
        ------
        Invalid
            If the project has no galaxy of the name given.
        """
        project = self._workspace.open_project(draft.project)
        with input_errors():
            options = piece_options(project, 'galaxies', draft.content)
        return galaxy_value_problems(
            options, project.path, self._lines.of(project), draft.values)

    def lens(self, draft: Draft) -> LensDescription:
        """Describe a lens."""
        self._workspace.open_project(draft.project)
        return describe_lens(draft.content)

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
        return describe_psf(draft.content, self._folder(draft))

    def lsf(self, draft: Draft) -> LSFDescription:
        """Describe an LSF."""
        return describe_lsf(
            draft.content, self._folder(draft), LSFChannels())

    def noise(self, draft: Draft) -> Problems:
        """Return the problems of a noise."""
        return self._problems(noise_parser, draft)

    def fitter(self, draft: Draft) -> Problems:
        """Return the problems of a fitter."""
        return self._problems(fitter_parser, draft)

    def setup(self, draft: SetupDraft) -> SetupDescription:
        """Describe a setup, saved or not."""
        project = self._workspace.open_project(draft.project)
        if draft.content is None:
            return describe_setup(setup_file(project, draft.name))
        with input_errors():
            file = str(piece_file(project, 'setups', draft.name))
        return describe_setup(file, draft.content)

    def dataset(self, draft: Draft) -> Problems:
        """Return the problems of the files of a dataset."""
        return dataset_problems(self._workspace, draft)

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
            gbkfit.project.Project, PieceOrOptions, LineCatalogue,
            Options | None]:
        """
        Return the project of an observation, the observation, the lines
        that it may name, and the sampling that a dataset gives it.
        """
        project = self._workspace.open_project(draft.project)
        given = None if draft.dataset is None \
            else dataset_sampling(project, draft.dataset).sampling
        return project, draft.content, self._lines.of(project), given

    def _folder(self, draft: Draft) -> str:
        """Return the folder of the project of a piece."""
        return self._workspace.open_project(draft.project).path

    def _problems(self, parser: TypedParser, draft: Draft) -> Problems:
        """Return the problems of a piece that a parser makes."""
        problems, _ = loaded(parser, draft.content, self._folder(draft))
        return Problems(problems=problems)
