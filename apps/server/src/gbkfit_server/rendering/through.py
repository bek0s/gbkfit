"""
A galaxy evaluated through an observation of its project (see
evaluate_through): its model on the grid of the observation, through its
instrument, and the data that it is paired with, if any.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

import gbkfit.setup
from gbkfit.config import paths_relative_to
from gbkfit.dataset import Data, dataset_parser
from gbkfit.model import Galaxy, galaxy_parser
from gbkfit.observation import ObservationGroup, draw_mocks, observation_parser
from gbkfit.outputs import Output
from gbkfit.params import ParamValues
from gbkfit_server.describe.parameters import param_values
from gbkfit_server.errors import input_errors
from gbkfit_server.model import Point
from gbkfit_server.scene.cube_lines import lines_in_cube
from gbkfit_server.scene.placement import placement_of
from gbkfit_server.scene.radius import largest_radius
from gbkfit_server.scene.sampling import field_of
from gbkfit_server.workspace.reader import resolve_pieces
from gbkfit_server.workspace.subjects import GalaxyThrough

from .context import RenderContext
from .evaluated import Evaluated, evaluated_through, items_of
from .field import field_width, galaxy_centre
from .notes import NotedWarnings


__all__ = [
    'evaluate_through',
    'shifted'
]


# The draws of the errors of a mock: few, as they are only asked for,
# not shown
_MOCK_SAMPLES = 5


def evaluate_through(
        context: RenderContext, subject: GalaxyThrough) -> Evaluated:
    """
    Evaluate a galaxy through an observation: its model, the data, if it
    is paired with any (they win, as in a setup: their sampling replaces
    that of the observation), and as it would be measured once, with the
    noise of the observation, if asked for and if it has one (the same
    draw each time); without the offsets of the observation, which place
    it among the others of a fit.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If a piece is not valid, or the observation cannot see the
        galaxy.
    """
    context.tell('setting up')
    project = context.workspace.open_project(subject.project)
    # The dataset at the place of the observation, as a setup pairs them
    config: dict[str, Any] = dict(
        galaxies=[subject.content], observations=[subject.observation])
    if subject.dataset is not None:
        config['datasets'] = [subject.dataset]
    notes: list[str] = []
    with input_errors():
        resolved = resolve_pieces(project, config)
        pieces = resolved.config
        with paths_relative_to(project.path):
            data = None if subject.dataset is None \
                else dataset_parser.load(pieces['datasets'][0])
            # Alone, its own frame places the galaxy: the library
            # refuses offsets then
            alone = {
                option: value for option, value
                in pieces['observations'][0].items() if option != 'offsets'}
            seen, = observation_parser.load([alone], dataset=[data])
        # Its warnings are of the galaxy seen so: those of the pieces
        # alone are their own problems
        with NotedWarnings(notes):
            with paths_relative_to(project.path):
                galaxy = galaxy_parser.load(pieces['galaxies'][0])
            group = ObservationGroup([galaxy], [seen])
            values = param_values(group, subject.values)
            shift = _shift_into(seen, galaxy, values) \
                if subject.shift == 'into-field' else subject.shift
            values = shifted(galaxy, values, shift)
            plan = group.plan(context.driver)
            mock: Mapping[str, Data] = {}
            if subject.with_mock and seen.noise() is not None:
                context.tell('drawing its noise')
                ((mock,),) = draw_mocks(
                    plan, values, nsamples=_MOCK_SAMPLES, seed=0)
            context.tell('evaluating')
            outputs = (
                gbkfit.setup.evaluation_outputs(
                    plan, [data], None, values, model=True, residuals=False)
                | gbkfit.setup.data_outputs(plan, [data])
                | {f'mock/{item}': Output(
                    f'mock/{item}', 'mock', seen.output(drawn.data()),
                    dict(item=item))
                    for item, drawn in mock.items()})
    # They call an observation without a name by its position
    if isinstance(subject.observation, str):
        notes = [note.replace(
            f"'{group.observation_label(0)}'", f"'{subject.observation}'")
            for note in notes]
    return evaluated_through(
        seen, items_of(seen, outputs), resolved.files, notes,
        lines=lines_in_cube(seen, galaxy, values), shift=shift,
        placement=placement_of(galaxy, values, seen))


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
    is_seen = abs(x) < (field.size[0] + width) / 2 \
        and abs(y) < (field.size[1] + width) / 2
    return (0, 0) if is_seen else (x, y)


def shifted(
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
