"""
The parts of a model: the galaxies and the components whose light an
observation sees. The light of a part goes through the same instrument,
dust and lenses as the light of the whole model.

The light of a part is dimmed by the dust of its own galaxy and of the
galaxies in front of it. The sum of the parts is thus the whole model.
The option `seen` of a group (see ObservationGroup) cannot give this
light, because it leaves out the dust of the galaxies that it does not
name.
"""

import dataclasses
from collections.abc import Collection, Mapping
from typing import Any, NamedTuple

from gbkfit.model import Reference, SceneState
from gbkfit.observation import (
    GroupPlan,
    HostModelData,
    Observation,
    ObservationGroup,
    ObservationSky,
    SeenGalaxies,
    models_to_host,
)
from gbkfit.params import ParamValues


__all__ = [
    'Part',
    'Sight',
    'SightPlan',
    'emitting_components',
    'part_model',
    'parts_of',
    'sight_of',
    'without_background'
]


class Part(NamedTuple):
    """
    A part of a model: a galaxy, or a component of a galaxy.

    Attributes
    ----------
    name : str
        The name of the part, as in the option `seen` of a group. It is
        e.g. 'north' for a galaxy and 'north.wind' for a component, or
        only 'wind' if there is one galaxy.
    galaxy_index : int
        The index of the galaxy in the group.
    component_index : int or None
        The index of the component in the galaxy. None if the part is
        the whole galaxy.
    """
    name: str
    galaxy_index: int
    component_index: int | None


def parts_of(group: ObservationGroup, index: int) -> list[Part]:
    """
    Return the parts of a model, as an observation of a group sees it.

    The galaxies are parts if the observation sees more than one. The
    components of a galaxy are parts if the observation sees the light
    of more than one. The list is empty if the observation sees only one
    component.
    """
    emitters = emitting_components(group, index)
    several = len(emitters) > 1
    parts = []
    for g, components in emitters.items():
        galaxy = group.galaxies()[g]
        if several:
            parts.append(Part(group.galaxy_label(g), g, None))
        if len(components) > 1:
            prefix = f'{group.galaxy_label(g)}.' if several else ''
            parts += [
                Part(prefix + galaxy.components()[i].label(i), g, i)
                for i in components]
    return parts


def part_model(
        plan: GroupPlan, index: int, part: Part, values: ParamValues
) -> HostModelData:
    """
    Return the model of an observation with the light of only one part.

    Parameters
    ----------
    plan : GroupPlan
        The plan of the group.
    index : int
        The index of the observation in the group.
    part : Part
        The part.
    values : dict
        The values of the parameters of the group.
    """
    components = emitting_components(plan.group(), index)[part.galaxy_index] \
        if part.component_index is None else (part.component_index,)
    sight = sight_of(plan, index, values)
    return SightPlan(
        plan, index, sight.of({part.galaxy_index: components}), values).model()


def without_background(
        observation: Observation, values: ParamValues) -> ParamValues:
    """
    Return the values of the parameters of a group without the light of
    an observation that is of no galaxy, e.g. its sky background.
    """
    return {**values, **dict.fromkeys(observation.background_params(), 0.0)}


def emitting_components(
        group: ObservationGroup, index: int
) -> dict[int, tuple[int, ...]]:
    """
    Return the components whose light an observation of a group sees.
    The keys are the indices of the galaxies in the group, and the
    values are the indices of the components in the galaxy. There are
    none if the observation is not on the sky.
    """
    observation = group.observations()[index]
    if not isinstance(observation, ObservationSky):
        return {}
    view = observation.view()
    emitters = {}
    for g, chosen in zip(
            group.seen_galaxies(index), group.seen_by(index).components,
            strict=True):
        components = group.galaxies()[g].components()
        seen = tuple(
            i for i, component in enumerate(components)
            if (light := component.light()) is not None
            and view.sees(light, component.moves())
        ) if chosen is None else chosen
        if seen:
            emitters[g] = seen
    return emitters


@dataclasses.dataclass(frozen=True)
class Sight:
    """
    The galaxies that an observation sees, at given values of the
    parameters.

    Attributes
    ----------
    seen : SeenGalaxies
        The galaxies, with the components whose light is seen.
    state : SceneState
        The state of the galaxies at the values of the parameters.
    galaxies : tuple of int
        The index in the group of each galaxy.
    components : tuple of tuple of int
        The indices of the components of each galaxy, as they are in the
        group. They differ from the indices in `seen` if a component was
        left out.
    """
    seen: SeenGalaxies
    state: SceneState
    galaxies: tuple[int, ...]
    components: tuple[tuple[int, ...], ...]

    def of(self, emitters: Mapping[int, Collection[int]]) -> Sight:
        """
        Return the same sight with the light of only some components.

        The planes of galaxies behind this light are left out (see
        SeenGalaxies). They do not change the light, and it would take
        time to bend them by the lenses.

        Parameters
        ----------
        emitters : dict
            For each galaxy, the components whose light is seen. The
            indices are those in the group.
        """
        chosen = tuple(
            tuple(own.index(i) for i in emitters.get(g, ()))
            for g, own in zip(self.galaxies, self.components, strict=True))
        planes = list(self.seen.planes)
        while not any(chosen[k] for k in planes[-1].galaxies):
            planes.pop()
        kept = sorted(k for plane in planes for k in plane.galaxies)

        def of_kept(items: tuple) -> tuple:
            return tuple(items[k] for k in kept)
        return Sight(
            self.seen._replace(
                galaxies=of_kept(self.seen.galaxies),
                components=of_kept(chosen),
                mappings=of_kept(self.seen.mappings),
                labels=of_kept(self.seen.labels),
                planes=tuple(
                    plane._replace(galaxies=tuple(
                        kept.index(k) for k in plane.galaxies))
                    for plane in planes)),
            self.state._replace(galaxies=of_kept(self.state.galaxies)),
            of_kept(self.galaxies), of_kept(self.components))


def sight_of(
        plan: GroupPlan, index: int, values: ParamValues
) -> Sight:
    """
    Return the sight of an observation of a group.

    Parameters
    ----------
    plan : GroupPlan
        The plan of the group.
    index : int
        The index of the observation in the group.
    values : dict
        The values of the parameters of the group.
    """
    group = plan.group()
    seen = group.seen_by(index)
    return Sight(
        seen, plan.scene_state(index, plan.galaxy_states(values)),
        group.seen_galaxies(index),
        tuple(tuple(range(len(g.components()))) for g in seen.galaxies))


class SightPlan:
    """
    The plan of an observation of a group for a sight.

    Parameters
    ----------
    plan : GroupPlan
        The plan of the group. Its drivers are used here too.
    index : int
        The index of the observation in the group.
    sight : Sight
        The light that the observation sees (see Sight.of).
    values : dict
        The values of the parameters of the group.
    """

    def __init__(
            self, plan: GroupPlan, index: int, sight: Sight,
            values: ParamValues
    ):
        self._group = plan.group()
        self._index = index
        self._driver = plan.observation_drivers()[index]
        self._state = sight.state
        observation = self._group.observations()[index]
        self._values = without_background(observation, values)
        self._plan = observation.plan(
            self._driver, sight.seen, _reference(plan))

    def model(self, **changes: Any) -> HostModelData:
        """
        Return the model of the observation, in the memory of the host.

        Parameters
        ----------
        changes : float
            Values of parameters, in place of those of the plan. They
            can only be parameters of the light, because the state of
            the galaxies is not evaluated again.
        """
        values = self._group.moved(self._index, {**self._values, **changes})
        model = self._plan.evaluate(values, self._state, None)
        return models_to_host([model], [self._driver])[0]


def _reference(plan: GroupPlan) -> Reference | None:
    """
    Return the reference for the plans of the observations of a group
    (see GroupPlan.reference). Return None if the group has none.
    """
    values, group = plan.reference(), plan.group()
    if values is None:
        return None
    lensing = group.lensing_galaxies()
    states = plan.galaxy_states(values) if lensing else ()
    return Reference(values, {
        name: sky for g in lensing
        if (name := group.galaxies()[g].name()) is not None
        and (sky := states[g].sky) is not None})
