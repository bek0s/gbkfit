"""
The parts of the model of an observation: the galaxies and the
components whose light it sees, each as the observation sees its light
alone, through the same instrument, dust and lenses.

The light of a part is dimmed by all the dust that the observation sees
(of its galaxy and of the galaxies in front of it), so that the parts
sum to the whole: the option seen of a group (see ObservationGroup),
which leaves out the dust of the galaxies it does not name, gives the
light of a galaxy as if it were alone.
"""

import dataclasses
from collections.abc import Collection, Mapping
from typing import Any, NamedTuple

from gbkfit.model import Reference, SceneState
from gbkfit.observation import (
    GroupPlan,
    HostModelData,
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
    'sight_of'
]


class Part(NamedTuple):
    """
    A part of the model of an observation: a galaxy that it sees, or a
    component of one whose light it sees, by their indices in its group
    (component_index None: the galaxy), with its name, as the option
    seen of a group names it ('north', 'north.wind', or of one galaxy,
    'wind').
    """
    name: str
    galaxy_index: int
    component_index: int | None


def parts_of(group: ObservationGroup, index: int) -> list[Part]:
    """
    Return the parts of the model of the observation of the given index
    that can be told apart: the galaxies it sees, if several, and the
    components of each whose light it sees, if several; none of a model
    of one part.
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
    Return the model of the observation of the given index of a planned
    group with the light of a part of it alone, at the values of the
    parameters of the group.
    """
    components = emitting_components(plan.group(), index)[part.galaxy_index] \
        if part.component_index is None else (part.component_index,)
    sight = sight_of(plan, index, values)
    return SightPlan(
        plan, index, sight.of({part.galaxy_index: components}), values).model()


def emitting_components(
        group: ObservationGroup, index: int
) -> dict[int, tuple[int, ...]]:
    """
    Return the components whose light the observation of the given index
    of a group sees, by the galaxy they are of (indices in the group);
    none of an observation that is not on the sky.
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
    What an observation sees (see SeenGalaxies), with its galaxies in
    the state of an evaluation (see SceneState), and of each of them,
    its index in the group and the indices there of its components.
    """
    seen: SeenGalaxies
    state: SceneState
    galaxies: tuple[int, ...]
    components: tuple[tuple[int, ...], ...]

    def of(self, emitters: Mapping[int, Collection[int]]) -> Sight:
        """
        Return it with the light of some components alone, by the galaxy
        they are of (indices in the group): without the planes behind
        that light, which do not change it, and which lenses would bend
        for nothing (see SeenGalaxies).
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
    Return what the observation of the given index of a planned group
    sees (see Sight), at the values of the parameters of the group.
    """
    group = plan.group()
    seen = group.seen_by(index)
    return Sight(
        seen, plan.scene_state(index, plan.galaxy_states(values)),
        group.seen_galaxies(index),
        tuple(tuple(range(len(g.components()))) for g in seen.galaxies))


class SightPlan:
    """
    The plan of an observation, on its driver, of the light of what it
    sees of a planned group (see Sight.of), at the values of the
    parameters of the group.
    """

    def __init__(
            self, plan: GroupPlan, index: int, sight: Sight,
            values: ParamValues
    ):
        self._group = plan.group()
        self._index = index
        self._driver = plan.observation_drivers()[index]
        self._state = sight.state
        self._values = values
        self._plan = self._group.observations()[index].plan(
            self._driver, sight.seen, _reference(plan))

    def model(self, **changes: Any) -> HostModelData:
        """
        Return its model, on the host, at its values, but those given by
        name (of parameters of its light).
        """
        values = self._group.moved(self._index, {**self._values, **changes})
        model = self._plan.evaluate(values, self._state, None)
        return models_to_host([model], [self._driver])[0]


def _reference(plan: GroupPlan) -> Reference | None:
    """
    Return the reference that the plans of the observations of a planned
    group take (see GroupPlan.reference), if it has one.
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
