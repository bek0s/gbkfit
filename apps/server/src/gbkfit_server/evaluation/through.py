"""
A galaxy evaluated through an observation of its project (see
evaluate_through): its model on the grid of the observation, through its
instrument, and the data that it is paired with, if any; and what of
that a worker keeps for other values of its parameters (see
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
from gbkfit_server.scene.placement import placement_of
from gbkfit_server.scene.radius import largest_radius
from gbkfit_server.scene.sampling import field_of
from gbkfit_server.workspace.named_pieces import resolve_pieces
from gbkfit_server.workspace.subjects import GalaxyThrough

from .evaluated import (
    Evaluated,
    EvaluatedModel,
    EvaluationStatistics,
    Items,
    evaluated_through,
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


# The draws of the errors of a mock: few, as they are only asked for,
# not shown
_MOCK_SAMPLES = 5


class LoadedThrough(EvaluatedModel):
    """
    A galaxy, an observation and its data, if it is paired with any
    (they win, as in a setup: their sampling replaces that of the
    observation), loaded for any values of the parameters.

    Parameters
    ----------
    project : Project
        Their project.
    subject : GalaxyThrough
        What they are, by name or by their options.

    Attributes
    ----------
    group : ObservationGroup
        The galaxy with the observation, without the offsets that place
        it among the others of a fit.
    galaxy : Galaxy
    observation : Observation

    Raises
    ------
    ConfigError
        If a piece is not valid, or the observation cannot see the
        galaxy.
    """

    def __init__(self, project: Project, subject: GalaxyThrough):
        # The dataset at the place of the observation, as a setup pairs
        # them
        config: dict[str, Any] = dict(
            galaxies=[subject.content], observations=[subject.observation])
        if subject.dataset is not None:
            config['datasets'] = [subject.dataset]
        resolved = resolve_pieces(project, config)
        super().__init__(resolved.files)
        pieces = resolved.config
        # Alone, its own frame places the galaxy: the library refuses
        # offsets then
        alone = {
            option: value for option, value
            in pieces['observations'][0].items() if option != 'offsets'}
        with paths_relative_to(project.path):
            self._dataset = None if subject.dataset is None \
                else dataset_parser.load(pieces['datasets'][0])
            seen, = observation_parser.load([alone], dataset=[self._dataset])
            # Its warnings are of the galaxy seen so: those of the
            # pieces alone are their own problems
            self._group = Made.by(lambda: ObservationGroup(
                [galaxy_parser.load(pieces['galaxies'][0])], [seen]))
        self.group = self._group.value
        self.galaxy, = self.group.galaxies()
        self.observation, = self.group.observations()
        # Made at the first evaluation, and the plan again after one
        # that warned: it says some warnings once
        self._plan: Made[GroupPlan] | None = None
        self._objective: Made[Objective] | None = None
        self._has_warned = False
        self._data: Made[Items] | None = None

    def evaluate(
            self, context: RenderContext, values: ParamValues,
            with_mock: bool, notes: list[str]
    ) -> Items:
        """
        Return the arrays of its model and of its data, and of what
        would be measured of the model once, with the noise of the
        observation, if asked for and if it has one (the same draw each
        time).

        Parameters
        ----------
        context : RenderContext
            What it is evaluated with, on the same driver each time.
        values : dict
            The values of its parameters.
        with_mock : bool
            Whether to draw that noise.
        notes : list of str
            Where the warnings of the library go, those of loading too.
        """
        if self._plan is None or self._has_warned:
            # Without the old one: there may be no room for both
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
        Return the statistics of its model, once it is evaluated, as a
        fit counts them that has nothing free; None without data, or
        with data that no fit could compare with it, as the notes then
        say.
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
        # What its model warned of is said already
        notes += [
            note for note in (*self._objective.notes, *evaluation.notes)
            if note not in notes]
        return statistics_of(self.group, objective, evaluation.value, 0)

    def _mock(
            self, context: RenderContext, plan: GroupPlan, values: ParamValues
    ) -> Items:
        """Return what would be measured once, if there is noise."""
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
        """Return the arrays of some outputs."""
        return items_of(self.observation, outputs)


def through_key(subject: GalaxyThrough) -> str:
    """
    Return the key of what a galaxy is seen through (see
    RenderTask), whatever its values and its shift are.
    """
    return key_of('through', **subject.model_dump(
        mode='json',
        include={'project', 'content', 'observation', 'dataset'}))


def load_through(
        context: RenderContext, subject: GalaxyThrough) -> LoadedThrough:
    """
    Return a galaxy with what it is seen through, loaded unless the
    worker keeps them.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If a piece is not valid, or the observation cannot see the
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
    Evaluate a galaxy through an observation: its model, the data, if it
    is paired with any, and as it would be measured, if asked for.

    Raises
    ------
    Invalid
        If a value is not valid.
    """
    seen, galaxy = loaded.observation, loaded.galaxy
    notes: list[str] = []
    values, value_files = values_of(context, subject, loaded.group)
    with input_errors():
        shift = _shift_into(seen, galaxy, values) \
            if subject.shift == 'into-field' else subject.shift
        values = _shifted(galaxy, values, shift)
        items = loaded.evaluate(context, values, subject.with_mock, notes)
        statistics = loaded.statistics(values, notes)
    # They call an observation without a name by its position
    if isinstance(subject.observation, str):
        notes = [note.replace(
            f"'{loaded.group.observation_label(0)}'",
            f"'{subject.observation}'") for note in notes]
    return evaluated_through(
        seen, items, loaded.files + value_files, notes,
        lines=lines_in_cube(seen, galaxy, values), shift=shift,
        placement=placement_of(galaxy, values, seen), statistics=statistics)


def _shift_into(
        observation: Any, galaxy: Galaxy, values: ParamValues
) -> Point:
    """
    Return what takes a galaxy to the middle of the field of an
    observation (x, y; arcsec), if it is all out of it.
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
    Return the values of the parameters of a galaxy moved on the sky by
    a shift (x, y; arcsec): the centre of each of its components (of
    every ring, of a vector) moved by it, once for a centre that several
    share.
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
