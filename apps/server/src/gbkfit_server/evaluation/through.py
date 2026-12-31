"""
The evaluation of a galaxy through an observation of its project (see
evaluate_through). The model is on the grid of the observation, and goes
through its instrument. The observation can be paired with data. A
worker keeps the loaded pieces for other values of the parameters (see
LoadedThrough).
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

import gbkfit.setup
from gbkfit.config import paths_relative_to
from gbkfit.dataset import dataset_parser
from gbkfit.model import Galaxy, galaxy_parser
from gbkfit.objective import Likelihoods, Objective
from gbkfit.observation import (
    GroupPlan,
    ObservationGroup,
    draw_mocks,
    observation_parser,
)
from gbkfit.outputs import Output
from gbkfit.params import ParamValues
from gbkfit.project import Project
from gbkfit_server.drawing.field import field_width, galaxy_centre, values_of
from gbkfit_server.errors import MISTAKES, input_errors, message_of
from gbkfit_server.model import Point
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.task import key_of
from gbkfit_server.scene.cube_lines import lines_in_cube
from gbkfit_server.scene.param_values import group_values
from gbkfit_server.scene.placement import placement_of
from gbkfit_server.scene.radius import largest_radius
from gbkfit_server.scene.rotation import major_rotation
from gbkfit_server.scene.sampling import field_of
from gbkfit_server.workspace.named_pieces import resolve_pieces
from gbkfit_server.workspace.subjects import GalaxyThrough

from .evaluated import (
    Evaluated,
    EvaluatedModel,
    EvaluationStatistics,
    Items,
    items_of,
    statistics_of,
)
from .library_warnings import Made


__all__ = [
    'LoadedThrough',
    'evaluate_through',
    'load_through',
    'through_key'
]


# The number of draws for the errors of a mock. A few are enough,
# because draw_mocks needs them but the errors are not shown.
_MOCK_SAMPLES = 5


class LoadedThrough(EvaluatedModel):
    """
    A loaded galaxy, with an observation and its dataset, if any. It can
    be evaluated at any values of the parameters. As in a setup, the
    sampling of the dataset replaces that of the observation.

    Parameters
    ----------
    project : Project
        The project of the pieces.
    subject : GalaxyThrough
        The pieces, by their names or by their options.

    Attributes
    ----------
    group : ObservationGroup
        The galaxy with the observation. The offsets of the observation
        are left out, because they are relative to the other
        observations of a fit.
    galaxy : Galaxy
        The galaxy.
    observation : Observation
        The observation.

    Raises
    ------
    ConfigError
        If a piece is not valid, or if the observation cannot see the
        galaxy.
    """

    def __init__(self, project: Project, subject: GalaxyThrough):
        # A setup pairs a dataset with the observation at the same
        # position in its list
        config: dict[str, Any] = dict(
            galaxies=[subject.content], observations=[subject.observation])
        if subject.dataset is not None:
            config['datasets'] = [subject.dataset]
        resolved = resolve_pieces(project, config)
        super().__init__(resolved.files)
        pieces = resolved.config
        # The library refuses offsets if all observations of a galaxy
        # have them, as is the case here with one observation
        alone = {
            option: value for option, value
            in pieces['observations'][0].items() if option != 'offsets'}
        with paths_relative_to(project.path):
            self._dataset = None if subject.dataset is None \
                else dataset_parser.load(pieces['datasets'][0])
            seen, = observation_parser.load([alone], dataset=[self._dataset])
            # Only the warnings about the galaxy with the observation
            # are kept. The warnings about each piece alone are shown as
            # the problems of the piece.
            self._group = Made.by(lambda: ObservationGroup(
                [galaxy_parser.load(pieces['galaxies'][0])], [seen]))
        self.group = self._group.value
        self.galaxy, = self.group.galaxies()
        self.observation, = self.group.observations()
        # The plan, the objective and the data are made at the first
        # evaluation. The plan is made again after a warning, because it
        # gives some warnings only once.
        self._plan: Made[GroupPlan] | None = None
        self._objective: Made[Objective] | None = None
        self._has_warned = False
        self._data: Made[Items] | None = None

    def evaluate(
            self, context: RenderContext, values: ParamValues,
            with_mock: bool, notes: list[str]
    ) -> Items:
        """
        Return the arrays of the model and of the data and, if asked
        for, of a mock. A mock is the model with the noise of the
        observation, which is the same draw each time.

        Parameters
        ----------
        context : RenderContext
            The context of the render. Its driver must be the same at
            each call.
        values : dict
            The values of the parameters of the group.
        with_mock : bool
            Whether to add a mock. It is left out if the observation has
            no noise.
        notes : list of str
            The list that the warnings of the library are added to,
            including the warnings when the pieces were loaded.
        """
        if self._plan is None or self._has_warned:
            # The old plan is freed first, because there may be no
            # memory for both
            self._plan = self._objective = None
            self._plan = Made.by(lambda: self.group.plan(context.driver))
        plan = self._plan.value

        def evaluated() -> list[Items]:
            mock = self._mock(context, plan, values) if with_mock else {}
            context.tell('evaluating')
            return [
                self._items(gbkfit.setup.evaluation_outputs(
                    plan, [self._dataset], None, values, model=True,
                    residuals=False)), mock]
        made = Made.by(evaluated)
        self._has_warned = bool(made.notes)
        if self._data is None:
            self._data = Made.by(lambda: self._items(
                gbkfit.setup.data_outputs(plan, [self._dataset])))
        notes += [
            *self._group.notes, *self._plan.notes, *made.notes,
            *self._data.notes]
        items: Items = {}
        model, mock = made.value
        for part in (model, self._data.value, mock):
            for name, kinds in part.items():
                items.setdefault(name, {}).update(kinds)
        return items

    def statistics(
            self, values: ParamValues, notes: list[str]
    ) -> EvaluationStatistics | None:
        """
        Return the statistics of the model, as a fit without free
        parameters gives them. The model must be evaluated before.

        Return None if there are no data, or if no fit could compare the
        model with the data. In the second case, the reason is added to
        the notes.

        Parameters
        ----------
        values : dict
            The values of the parameters of the group.
        notes : list of str
            The list that the warnings of the library are added to.
        """
        if self._dataset is None:
            return None
        assert self._plan is not None
        plan = self._plan.value

        def prepared() -> Objective:
            objective = Objective(
                plan, Likelihoods(self.group, [self._dataset]))
            objective.prepare()
            return objective
        try:
            if self._objective is None:
                self._objective = Made.by(prepared)
            objective = self._objective.value
            evaluation = Made.by(lambda: objective.evaluate(values))
        except MISTAKES as e:
            notes.append(f"no statistics: {message_of(e)}")
            return None
        # The evaluation of the model gave some of the warnings already
        notes += [
            note for note in (*self._objective.notes, *evaluation.notes)
            if note not in notes]
        return statistics_of(self.group, objective, evaluation.value, 0)

    def _mock(
            self, context: RenderContext, plan: GroupPlan, values: ParamValues
    ) -> Items:
        """Return the arrays of a mock; none if there is no noise."""
        if self.observation.noise() is None:
            return {}
        context.tell('drawing its noise')
        ((mock,),) = draw_mocks(plan, values, nsamples=_MOCK_SAMPLES, seed=0)
        return self._items({
            item: Output(
                item, 'mock', self.observation.output(drawn.data()),
                dict(item=item))
            for item, drawn in mock.items()})

    def _items(self, outputs: Mapping[str, Output]) -> Items:
        """Return the arrays of outputs of the observation."""
        return items_of(self.observation, outputs, dataset=self._dataset)


def through_key(subject: GalaxyThrough) -> str:
    """
    Return the key of a galaxy with an observation (see RenderTask). It
    does not depend on the values of the parameters, nor on the shift.
    """
    return key_of('through', **subject.model_dump(
        mode='json',
        include={'project', 'content', 'observation', 'dataset'}))


def load_through(
        context: RenderContext, subject: GalaxyThrough) -> LoadedThrough:
    """
    Return a galaxy with an observation. The pieces are loaded if the
    worker does not keep them.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If a piece is not valid, or if the observation cannot see the
        galaxy.
    """
    project = context.workspace.open_project(subject.project)
    with input_errors():
        return context.loaded(
            through_key(subject), lambda: LoadedThrough(project, subject))


def evaluate_through(
        context: RenderContext, loaded: LoadedThrough, subject: GalaxyThrough
) -> Evaluated:
    """
    Evaluate a galaxy through an observation. The result has the model,
    the data, if there are any, and a mock, if it is asked for.

    Raises
    ------
    Invalid
        If a value of a parameter is not valid.
    """
    seen, galaxy = loaded.observation, loaded.galaxy
    notes: list[str] = []
    values, value_files = values_of(context, subject, galaxy)
    with input_errors():
        shift = _shift_into(seen, galaxy, values) \
            if subject.shift == 'into-field' else subject.shift
        values = _shifted(galaxy, values, shift)
        of_group = group_values(loaded.group, values)
        items = loaded.evaluate(context, of_group, subject.with_mock, notes)
        statistics = loaded.statistics(of_group, notes)
    # The library calls the observation by its position, because the
    # observation has no name in the group
    if isinstance(subject.observation, str):
        notes = [note.replace(
            f"'{loaded.group.observation_label(0)}'",
            f"'{subject.observation}'") for note in notes]
    return Evaluated.of(
        seen, items, loaded.files + value_files, notes,
        lines=lines_in_cube(seen, galaxy, values), shift=shift,
        placement=placement_of(galaxy, values, seen),
        rotation=major_rotation(galaxy, values, seen), statistics=statistics)


def _shift_into(
        observation: Any, galaxy: Galaxy, values: ParamValues
) -> Point:
    """
    Return the shift (x, y; arcsec) that brings a galaxy to the middle
    of the field of an observation. The shift is 0 if a part of the
    galaxy is in the field already.
    """
    field = field_of(observation)
    if field is None:
        return 0, 0
    centre = galaxy_centre(galaxy, values)
    width = field_width(largest_radius(galaxy))
    x, y = (theirs - own for theirs, own in zip(
        field.centre, centre, strict=True))
    is_seen = abs(x) < (field.width + width) / 2 \
        and abs(y) < (field.height + width) / 2
    return (0, 0) if is_seen else (x, y)


def _shifted(
        galaxy: Galaxy, values: Mapping[str, Any], shift: Point
) -> dict[str, Any]:
    """
    Return the values of the parameters of a galaxy after a shift on the
    sky (x, y; arcsec). The shift is added to the centre of each
    component, and of each ring if the centre is a vector. A centre that
    several components share is moved once.
    """
    moved = dict(values)
    if shift == (0, 0):
        return moved
    names = set()
    for index in range(len(galaxy.components())):
        frame = galaxy.component_frame_params(index)
        for name, delta in ((frame.x, shift[0]), (frame.y, shift[1])):
            if name is None or name in names:
                continue
            names.add(name)
            value = np.asarray(moved[name], dtype=float) + delta
            moved[name] = float(value) if value.ndim == 0 else value
    return moved
