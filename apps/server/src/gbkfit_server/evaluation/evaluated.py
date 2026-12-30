"""
A model evaluated through an observation (see Evaluated): its arrays,
with those of the data, and what is known of it.
"""

import dataclasses
from collections.abc import Mapping
from typing import Any, Literal, Self, cast

import numpy as np

from gbkfit.grid import GridData, SpectraData
from gbkfit.objective import Objective, ObjectiveEvaluation
from gbkfit.observation import (
    ObservationGroup,
    ObservationSky,
    ObservationSlitSpectra,
    ObservationVisibilities,
)
from gbkfit.outputs import Output
from gbkfit.units import format_unit
from gbkfit_server.files.states import FileStates
from gbkfit_server.model import Model, Point, Problem, Unit, finite
from gbkfit_server.rendering.kept import LoadedModel
from gbkfit_server.scene.axes import (
    ChannelVelocities,
    PSFWidth,
    SkyFrame,
    velocity_axis,
)
from gbkfit_server.scene.lines import CubeLine
from gbkfit_server.scene.placement import Placement
from gbkfit_server.scene.responses import psf_width
from gbkfit_server.scene.rotation import Rotation
from gbkfit_server.scene.sampling import (
    channel_velocities,
    field_of,
    spectral_coordinates,
)
from gbkfit_server.views.answers import Views
from gbkfit_server.views.cubes import ARRAY_KINDS, ArrayKind, Cube, Cubes
from gbkfit_server.views.cut import CutViews


__all__ = [
    'AxisName',
    'Evaluated',
    'EvaluatedCubes',
    'EvaluatedItem',
    'EvaluatedModel',
    'EvaluatedViews',
    'Evaluation',
    'EvaluationFacts',
    'EvaluationStatistics',
    'Items',
    'ObservationStatistics',
    'central_channel',
    'items_of',
    'statistics_of'
]


type AxisName = Literal[
    'spectral', 'y', 'x', 'position', 'region', 'visibility']

# The arrays of an evaluation, by their items and kinds
type Items = dict[str, dict[ArrayKind, Cube]]


class EvaluatedItem(Model):
    """The arrays of an item of data, all of one shape."""
    name: str
    """E.g. 'spectra', 'moment1'."""
    unit: Unit
    """That of all but `wresidual`, which has none."""
    axes: tuple[AxisName, ...]
    shape: tuple[int, ...]
    kinds: tuple[ArrayKind, ...]


class ObservationStatistics(Model):
    """How well a model fits the data of one observation."""
    label: str
    chi2_per_point: float | None
    """It counts no free parameter; null: no data."""


class EvaluationStatistics(Model):
    """How well a model fits its data, all and of each observation."""
    reduced_chi2: float | None
    """As a fit counts it; null: undefined."""
    observations: tuple[ObservationStatistics, ...]


class EvaluationFacts(Model):
    """What is known of a model evaluated through an observation."""
    observation_type: str
    """E.g. 'pixel_spectra'."""
    items: tuple[EvaluatedItem, ...]
    sky: SkyFrame | None
    """null: no pixels on the sky."""
    slit_positions: tuple[float, ...] | None
    """Along the slit, from its reference; arcsec, null: no slit."""
    spectral_axis: ChannelVelocities | None
    """null: no channels."""
    central_channel: int | None
    """Of the light of the data; null: they have no cube with light."""
    psf: PSFWidth | None
    """null: none, or one of no width."""
    lines: tuple[str, ...]
    """Those in the cube, which its moments can be about."""
    shift: Point
    """What the galaxy was moved by; arcsec."""
    placement: Placement | None
    """Of the first galaxy; null: the observation sees none."""
    rotation: Rotation | None
    """null: that galaxy has none, or is lensed."""
    statistics: EvaluationStatistics | None
    """
    null: no data, or data that no fit could compare with it (the
    problems say why).
    """
    parts: tuple[str, ...]
    """Those of the model whose light can be seen alone."""
    problems: tuple[Problem, ...]
    """The warnings of the library as it set the model up."""


class Evaluation(Views, EvaluationFacts):
    """
    A model evaluated through an observation, with the views asked for.
    """


@dataclasses.dataclass
class Evaluated:
    """
    A model evaluated through an observation.

    Attributes
    ----------
    facts : EvaluationFacts
        What is known of it.
    items : dict
        Its arrays and those of the data, by their items and kinds.
    lines : tuple of CubeLine
        The lines in its cube.
    files : FileStates
        The files that it was made of.
    """
    facts: EvaluationFacts
    items: Items
    lines: tuple[CubeLine, ...]
    files: FileStates

    @classmethod
    def of(
            cls,
            observation: Any,
            items: Items,
            files: FileStates,
            notes: list[str],
            *,
            lines: tuple[CubeLine, ...] = (),
            shift: Point = (0, 0),
            placement: Placement | None = None,
            rotation: Rotation | None = None,
            statistics: EvaluationStatistics | None = None,
            parts: tuple[str, ...] = ()
    ) -> Self:
        """
        Return a model evaluated through an observation, with what is
        known of the observation.

        Parameters
        ----------
        observation : Observation
            The observation.
        items : dict
            The arrays (see items_of).
        files : FileStates
            The files that they were made of.
        notes : list of str
            The warnings of the library.
        lines, shift, placement, rotation, statistics, parts : optional
            See Evaluated and EvaluationFacts.
        """
        cube = next((
            kinds for kinds in items.values()
            if 'data' in kinds and kinds['data'].array.ndim == 3), None)
        facts = EvaluationFacts(
            observation_type=observation.type(),
            items=tuple(
                _described(observation, name, kinds)
                for name, kinds in items.items()),
            sky=_sky_of(observation),
            slit_positions=_slit_positions_of(observation),
            spectral_axis=_velocities_of(observation),
            central_channel=None if cube is None else cube['data'].measures.get(
                'central_channel', lambda: central_channel(
                    cube['data'].array,
                    cube['error'].array if 'error' in cube else None)),
            psf=_psf_of(observation), lines=tuple(line.name for line in lines),
            shift=shift, placement=placement, rotation=rotation,
            statistics=statistics, parts=parts,
            problems=tuple(
                Problem(severity='warning', path=(), message=note)
                for note in notes))
        return cls(facts, items, lines, files)


class EvaluatedCubes(Cubes):
    """
    The cubes of an evaluation, with what is known of it.

    Parameters
    ----------
    of : str
        What it is of (see Cubes).
    evaluated : Evaluated
        The evaluation.

    Attributes
    ----------
    facts : EvaluationFacts
    """

    def __init__(self, of: str, evaluated: Evaluated):
        self.facts = evaluated.facts
        sky = self.facts.sky
        super().__init__(
            of, evaluated.items, evaluated.files,
            None if sky is None else sky.pixel_scale[0], evaluated.lines)

    def with_views(self, cut: CutViews) -> EvaluatedViews:
        """Return views of it, with what is known of it."""
        views, arrays = cut
        return EvaluatedViews(
            Evaluation(
                revision=self.revision, views=views, **dict(self.facts)),
            arrays, self.files)


class EvaluatedModel(LoadedModel):
    """
    A model that a worker keeps loaded, with its last evaluation.

    Attributes
    ----------
    last : EvaluatedCubes or None
        That evaluation, if it is kept.
    """

    def __init__(self, files: FileStates):
        super().__init__(files)
        self.last: EvaluatedCubes | None = None


@dataclasses.dataclass(frozen=True)
class EvaluatedViews:
    """
    Views of an evaluation, without its cubes.

    Attributes
    ----------
    evaluation : Evaluation
        What is known of the evaluation, with the views.
    arrays : dict
        The arrays of the views, by their names.
    files : FileStates
        The files that it was made of.
    """
    evaluation: Evaluation
    arrays: dict[str, np.ndarray]
    files: FileStates


def items_of(
        observation: Any, outputs: Mapping[str, Output],
        label: str | None = None
) -> Items:
    """
    Return the arrays of an evaluation to look at: those of the models,
    the data, the errors and the residuals.

    Parameters
    ----------
    observation : Observation
        The observation.
    outputs : Mapping
        The outputs of the evaluation (see gbkfit.setup).
    label : str, optional
        The label of the observation, if they have those of others too.
    """
    channels = _velocities_of(observation)
    axis = None if channels is None \
        else velocity_axis(np.array(channels.values))
    items: Items = {}
    for output in outputs.values():
        name = output.ids.get('item')
        if name is None or output.kind not in ARRAY_KINDS \
                or label not in (None, output.ids.get('observation')):
            continue
        record = output.value \
            if isinstance(output.value, (GridData, SpectraData)) else None
        values = output.value if record is None else record.data
        if not isinstance(values, np.ndarray) or np.iscomplexobj(values) \
                or not 1 <= values.ndim <= 3:
            continue
        kind = cast(ArrayKind, output.kind)
        unit = None if kind == 'wresidual' \
            else observation.model_unit(name)[0]
        if record is not None and record.unit is None:
            record = record._replace(unit=unit)
        values = np.asarray(values, dtype=np.float32)
        items.setdefault(name, {})[kind] = Cube(
            values,
            '' if kind == 'wresidual'
            else None if unit is None else format_unit(unit),
            axis if values.ndim == 3 else None,
            'sigma' if kind == 'error' else None,
            # Of the same values, which are then not kept twice
            None if record is None else record._replace(data=values),
            _beam_cards(observation, name))
    return items


def _beam_cards(observation: Any, item: str) -> dict[str, float]:
    """
    Return the cards of the beam of an item of an observation, if one
    can say it: that which its unit is per, or else its PSF.
    """
    if field_of(observation) is None:
        return {}
    _, beam = observation.model_unit(item)
    if beam is None:
        psf = observation.instrument().psf()
        beam = None if psf is None else psf.exact_beam()
    # One for each channel has no cards
    if beam is None or any(np.ndim(value) for value in beam):
        return {}
    return dict(
        BMAJ=float(beam.bmaj) / 3600, BMIN=float(beam.bmin) / 3600,
        BPA=float(beam.bpa))


def statistics_of(
        group: ObservationGroup, objective: Objective,
        evaluation: ObjectiveEvaluation, nfree: int
) -> EvaluationStatistics:
    """
    Return the statistics of the last evaluation of an objective, of a
    group and a number of free elements.
    """
    each = objective.observation_reduced_chi2()
    return EvaluationStatistics(
        reduced_chi2=finite(
            objective.statistics(evaluation, nfree).reduced_chi2),
        observations=tuple(
            ObservationStatistics(
                label=group.observation_label(i),
                chi2_per_point=finite(each.get(i)))
            for i in range(group.nobservations())))


def _described(
        observation: Any, name: str, kinds: dict[ArrayKind, Cube]
) -> EvaluatedItem:
    """Return what the arrays of an item are."""
    cube = next(iter(kinds.values()))
    return EvaluatedItem(
        name=name,
        unit=next(
            (cube.unit for kind, cube in kinds.items()
             if kind != 'wresidual'), None),
        axes=_axes_of(observation, cube), shape=cube.array.shape,
        kinds=tuple(kinds))


def _axes_of(observation: Any, cube: Cube) -> tuple[AxisName, ...]:
    """Return the axes of an array of an observation (numpy order)."""
    match cube.record:
        case GridData(spectral_axis=None):
            return ('y', 'x') if cube.array.ndim == 2 else ('position',)
        case GridData():
            return ('spectral', 'y', 'x') if cube.array.ndim == 3 \
                else ('spectral', 'position')
    # In no pixels: of a region or of a visibility each
    one: AxisName = 'visibility' \
        if isinstance(observation, ObservationVisibilities) else 'region'
    return (one,) if cube.array.ndim == 1 else ('spectral', one)


def _sky_of(observation: Any) -> SkyFrame | None:
    """Return the pixels on the sky of an observation, if it has any."""
    if field_of(observation) is None:
        return None
    (dx, dy, *_), (x, y, *_) = observation.step(), observation.rpix()
    return SkyFrame(
        reference_pixel=(float(x), float(y)),
        pixel_scale=(float(dx), float(dy)),
        rotation=float(observation.rota()))


def _slit_positions_of(observation: Any) -> tuple[float, ...] | None:
    """Return the positions along the slit of an observation, if any."""
    if not isinstance(observation, ObservationSlitSpectra):
        return None
    return tuple(observation.grid().spatial().centres(0).tolist())


def _velocities_of(observation: Any) -> ChannelVelocities | None:
    """Return the velocities of the channels of an observation."""
    if not isinstance(observation, ObservationSky):
        return None
    axis = observation.spectral()
    velocities = None if axis is None else channel_velocities(axis)
    if axis is None or velocities is None:
        return None
    return ChannelVelocities(
        **dict(spectral_coordinates(axis)), values=tuple(velocities.tolist()))


def _psf_of(observation: Any) -> PSFWidth | None:
    """Return the width of the PSF of an observation, if it has one."""
    psf = observation.instrument().psf() \
        if isinstance(observation, ObservationSky) else None
    return None if psf is None or psf.varies() else psf_width(psf)


def central_channel(
        data: np.ndarray, errors: np.ndarray | None) -> int | None:
    """
    Return the channel with half of the light of a cube of data on each
    side, that of the voxels brighter than 3 times their errors, if
    given, or than 0; None without light.
    """
    light = np.sum(
        data, axis=(1, 2), dtype=float,
        where=data > (0 if errors is None else 3 * errors))
    if not light.sum() > 0:
        return None
    return int(np.searchsorted(np.cumsum(light), light.sum() / 2))
