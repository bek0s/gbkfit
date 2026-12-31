"""
A model evaluated through an observation (see Evaluated): the arrays of
the model and of the data, and the facts about them.
"""

import dataclasses
from collections.abc import Mapping
from typing import Any, Literal, Self, cast

import numpy as np

from gbkfit.dataset import Dataset
from gbkfit.grid import GridData, SpectraData
from gbkfit.io import Beam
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
    nregions_of,
    spectral_coordinates,
)
from gbkfit_server.views.answers import Views
from gbkfit_server.views.cubes import ARRAY_KINDS, ArrayKind, Cube, Cubes
from gbkfit_server.views.cut import CutViews
from gbkfit_server.views.measures import correlation_of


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

# The arrays of an evaluation, by item and by kind
type Items = dict[str, dict[ArrayKind, Cube]]


class EvaluatedItem(Model):
    """
    An item of an observation, e.g. a cube or a map. It has an array of
    each kind. All arrays have the same shape.
    """
    name: str
    """The name of the item, e.g. 'spectra' or 'moment1'."""
    unit: Unit
    """The unit of all arrays except `wresidual`, which has none."""
    axes: tuple[AxisName, ...]
    """The axes of the arrays, in the order of `shape`."""
    shape: tuple[int, ...]
    kinds: tuple[ArrayKind, ...]
    """The kinds of arrays that the item has."""


class ObservationStatistics(Model):
    """How well a model fits the data of one observation."""
    label: str
    chi2_per_point: float | None
    """
    The chi-squared divided by the number of data points. The free
    parameters are not taken into account. null if there are no data.
    """


class EvaluationStatistics(Model):
    """How well a model fits its data, in all and by observation."""
    reduced_chi2: float | None
    """
    The reduced chi-squared of all data, as a fit gives it. null if it
    is not defined.
    """
    observations: tuple[ObservationStatistics, ...]


class EvaluationFacts(Model):
    """The facts about a model evaluated through an observation."""
    observation_type: str
    """The type of the observation, e.g. 'pixel_spectra'."""
    items: tuple[EvaluatedItem, ...]
    sky: SkyFrame | None
    """null if the observation has no pixels on the sky."""
    slit_positions: tuple[float, ...] | None
    """
    The positions of the pixels along the slit, from the reference of
    the slit, in arcsec. null if the observation has no slit.
    """
    spectral_axis: ChannelVelocities | None
    """null if the observation has no channels with a velocity."""
    central_channel: int | None
    """
    The channel that has half of the light of the data on each side.
    null if the data have no cube, or no light.
    """
    psf: PSFWidth | None
    """
    null if the observation has no PSF, or if the PSF is a point or
    varies along the spectral axis.
    """
    lines: tuple[str, ...]
    """The lines in the cube. A moment can be about any one of them."""
    shift: Point
    """How far the galaxy was moved on the sky, in arcsec."""
    placement: Placement | None
    """
    The placement of the first galaxy that the observation sees or, for
    the light of a part, of the galaxy of the part. null if the
    observation sees no galaxy.
    """
    rotation: Rotation | None
    """
    The rotation of the same galaxy. null if the galaxy does not rotate
    or is lensed, or if the observation has no velocities. Also null for
    a part that is not the component that places the galaxy.
    """
    statistics: EvaluationStatistics | None
    """
    null if there are no data, and for the light of a part. Also null if
    no fit could compare the model with the data. The problems then say
    why.
    """
    parts: tuple[str, ...]
    """The parts of the model whose light can be evaluated alone."""
    problems: tuple[Problem, ...]
    """The warnings of the library about this model."""


class Evaluation(Views, EvaluationFacts):
    """
    A model evaluated through an observation, with the views that were
    asked for.
    """


@dataclasses.dataclass
class Evaluated:
    """
    A model evaluated through an observation.

    Attributes
    ----------
    facts : EvaluationFacts
        The facts about the model.
    items : dict
        The arrays of the model and of the data, by item and by kind.
    lines : tuple of CubeLine
        The lines in the cube of the model.
    files : FileStates
        The files that the model and the data were read from.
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
        Return a model evaluated through an observation. The facts about
        the observation are found here.

        Parameters
        ----------
        observation : Observation
            The observation.
        items : dict
            The arrays (see items_of).
        files : FileStates
            The files that the model and the data were read from.
        notes : list of str
            The warnings of the library about the model.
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
    The cubes of an evaluation.

    Parameters
    ----------
    of : str
        The key of the subject (see subjects.cubes_key).
    evaluated : Evaluated
        The evaluation.

    Attributes
    ----------
    facts : EvaluationFacts
        The facts about the model.
    """

    def __init__(self, of: str, evaluated: Evaluated):
        self.facts = evaluated.facts
        sky = self.facts.sky
        super().__init__(
            of, evaluated.items, evaluated.files,
            None if sky is None else sky.pixel_scale[0], evaluated.lines)

    def with_views(self, cut: CutViews) -> EvaluatedViews:
        """Return views of the cubes, with the facts about the model."""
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
        The last evaluation. None if there is none yet.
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
        The facts about the model, and the views.
    arrays : dict
        The arrays of the views, by their names.
    files : FileStates
        The files that the model and the data were read from.
    """
    evaluation: Evaluation
    arrays: dict[str, np.ndarray]
    files: FileStates


def items_of(
        observation: Any, outputs: Mapping[str, Output],
        label: str | None = None, dataset: Dataset | None = None
) -> Items:
    """
    Return the arrays of an evaluation that can be looked at: the model,
    the data, the errors and the residuals of each item.

    Parameters
    ----------
    observation : Observation
        The observation.
    outputs : Mapping
        The outputs of the evaluation (see gbkfit.setup).
    label : str, optional
        The label of the observation. It is needed if the outputs are of
        several observations.
    dataset : Dataset, optional
        The data of the observation. It is needed if the outputs have
        their errors.
    """
    channels = _velocities_of(observation)
    axis = None if channels is None \
        else velocity_axis(np.array(channels.values))
    has_regions = nregions_of(observation) is not None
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
        values = np.asarray(values, dtype=np.float32)
        if record is not None:
            # With the same array, so that the values are kept once
            record = record._replace(
                data=values,
                unit=unit if record.unit is None else record.unit,
                beam=_beam_of(observation, name))
        items.setdefault(name, {})[kind] = Cube(
            values,
            '' if kind == 'wresidual'
            else None if unit is None else format_unit(unit),
            axis if values.ndim == (2 if has_regions else 3) else None,
            'sigma' if kind == 'error' else None,
            correlation_of(dataset, name)
            if kind == 'error' and dataset is not None else None,
            record, has_regions)
    return items


def _beam_of(observation: Any, item: str) -> Beam | None:
    """
    Return the beam of an item: that of its unit (e.g. Jy/beam), or else
    the PSF, if it is a beam. None if the observation has none.
    """
    if field_of(observation) is None:
        return None
    _, beam = observation.model_unit(item)
    if beam is not None:
        return beam
    psf = observation.instrument().psf()
    return None if psf is None else psf.exact_beam()


def statistics_of(
        group: ObservationGroup, objective: Objective,
        evaluation: ObjectiveEvaluation, nfree: int
) -> EvaluationStatistics:
    """
    Return the statistics of the last evaluation of an objective.

    Parameters
    ----------
    group : ObservationGroup
        The observations of the objective.
    objective : Objective
        The objective.
    evaluation : ObjectiveEvaluation
        The last evaluation of the objective.
    nfree : int
        The number of free elements of the parameters.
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
    """Return the description of an item, from its arrays."""
    cube = next(iter(kinds.values()))
    return EvaluatedItem(
        name=name,
        unit=next(
            (cube.unit for kind, cube in kinds.items()
             if kind != 'wresidual'), None),
        axes=_axes_of(observation, cube), shape=cube.array.shape,
        kinds=tuple(kinds))


def _axes_of(observation: Any, cube: Cube) -> tuple[AxisName, ...]:
    """Return the axes of an array, in the order of its shape."""
    match cube.record:
        case GridData(spectral_axis=None):
            return ('y', 'x') if cube.array.ndim == 2 else ('position',)
        case GridData():
            return ('spectral', 'y', 'x') if cube.array.ndim == 3 \
                else ('spectral', 'position')
    # An array without pixels has a value for each region or for each
    # visibility
    one: AxisName = 'visibility' \
        if isinstance(observation, ObservationVisibilities) else 'region'
    return (one,) if cube.array.ndim == 1 else ('spectral', one)


def _sky_of(observation: Any) -> SkyFrame | None:
    """Return the pixels of an observation on the sky, if any."""
    if field_of(observation) is None:
        return None
    (dx, dy, *_), (x, y, *_) = observation.step(), observation.rpix()
    return SkyFrame(
        reference_pixel=(float(x), float(y)),
        pixel_scale=(float(dx), float(dy)),
        rotation=float(observation.rota()))


def _slit_positions_of(observation: Any) -> tuple[float, ...] | None:
    """Return the positions along the slit, if there is a slit."""
    if not isinstance(observation, ObservationSlitSpectra):
        return None
    return tuple(observation.grid().spatial().centres(0).tolist())


def _velocities_of(observation: Any) -> ChannelVelocities | None:
    """Return the velocities of the channels, if there are any."""
    if not isinstance(observation, ObservationSky):
        return None
    axis = observation.spectral()
    velocities = None if axis is None else channel_velocities(axis)
    if axis is None or velocities is None:
        return None
    return ChannelVelocities(
        **dict(spectral_coordinates(axis)), values=tuple(velocities.tolist()))


def _psf_of(observation: Any) -> PSFWidth | None:
    """Return the width of the PSF, if it has one width."""
    psf = observation.instrument().psf() \
        if isinstance(observation, ObservationSky) else None
    return None if psf is None or psf.varies() else psf_width(psf)


def central_channel(
        data: np.ndarray, errors: np.ndarray | None) -> int | None:
    """
    Return the channel of a cube of data that has half of the light on
    each side. The light is the sum of the voxels that are brighter than
    3 times their error or, without errors, brighter than 0. Return None
    if there is no light.
    """
    light = np.sum(
        data, axis=(1, 2), dtype=float,
        where=data > (0 if errors is None else 3 * errors))
    if not light.sum() > 0:
        return None
    return int(np.searchsorted(np.cumsum(light), light.sum() / 2))
