"""
The galaxies of the projects, as the library describes them without
devices or observations (see gbkfit.setup.describe_galaxy): the
parameters a galaxy has, and its problems. A galaxy the library does not
make as a whole (it has a problem) is described part by part, so that a
problem in one part does not hide the parameters of the others.
"""

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

from gbkfit.config import ConfigError, ConfigProblem, config_leaves
from gbkfit.cosmology import DEFAULT
from gbkfit.model import Galaxy, LineCatalogue, MassComponent
from gbkfit.observation import ObservationGroup
from gbkfit.params import ParamDesc, ParamSpace
from gbkfit.setup import describe_galaxy
from gbkfit.utils.iterutils import listify

from .errors import MISTAKES
from .workspace import Workspace, setup_lines


__all__ = [
    'Galaxies',
    'GalaxyDescription',
    'param_info',
    'param_values'
]


@dataclasses.dataclass
class GalaxyDescription:
    """
    A galaxy as the library describes it: its parameters (their names,
    titles and descriptions for people, sizes, defaults, units, valid
    ranges and periods, and the paths of the options that make them in
    the galaxy, see Galaxy.param_owners; in its order), its problems
    (their severities, paths in the galaxy and messages), whether the
    library made it as a whole (else its parameters are those of its
    parts made on their own; see Galaxies.describe), the length (kpc) of
    an arcsec at it, if its distance has no parameters (e.g. from its
    redshift; in the default cosmology, as a galaxy alone is drawn), and
    the indices of its components that its mass moves (see
    Galaxy.moved_by_mass; None if it was not made as a whole).
    """
    parameters: list[dict[str, Any]]
    problems: list[dict[str, Any]]
    whole: bool
    kpc_per_arcsec: float | None
    moved_by_mass: tuple[int, ...] | None


class Galaxies:
    """
    The galaxies of the projects of a workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def describe(
            self, project: str, galaxy: Mapping[str, Any]
    ) -> GalaxyDescription:
        """
        Describe a galaxy of the options of a piece of a project (its
        files relative to the project): its parameters, its problems
        (none but those of the galaxy: the values of its parameters are
        not given), and its scale (see GalaxyDescription). Of a galaxy
        not made as a whole, the parameters are those of its parts made
        on their own (see _parameters_by_part).

        Raises
        ------
        NotFound
            If the project does not exist.
        """
        opened = self._workspace.open_project(project)
        # It may name the lines that the setups of the project declare
        lines = setup_lines(opened)
        description = describe_galaxy(galaxy, opened.path, lines)
        made = description.galaxy
        if made is not None:
            parameters, with_distance = _parameters(made), made
        else:
            parameters, with_distance = _parameters_by_part(
                opened.path, lines, galaxy, description.problems)
        problems = [problem._asdict() for problem in description.problems]
        return GalaxyDescription(
            parameters, problems, made is not None,
            _kpc_per_arcsec(with_distance),
            None if made is None else made.moved_by_mass())

    def check_values(
            self, project: str, galaxy: Mapping[str, Any],
            properties: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        """
        Return the problems of the options of a galaxy at the values of
        its parameters (see Galaxy.value_problems), each at the path of
        its option; none of a galaxy or values that are not valid, whose
        errors its description and its renders say.

        Raises
        ------
        NotFound
            If the project does not exist.
        """
        opened = self._workspace.open_project(project)
        made = describe_galaxy(
            galaxy, opened.path, setup_lines(opened)).galaxy
        if made is None:
            return []
        try:
            problems = made.value_problems(param_values(made, properties))
        except MISTAKES:
            return []
        return [problem._asdict() for problem in problems]


def _parameters(galaxy: Galaxy) -> list[dict[str, Any]]:
    """
    Return the parameters of a galaxy, in its order
    (see GalaxyDescription).
    """
    owners = galaxy.param_owners()
    return [
        param_info(name, desc, owners.get(name, ()))
        for name, desc in galaxy.pdescs().items()]


def param_info(
        name: str, desc: ParamDesc, owner: Sequence[str | int]
) -> dict[str, Any]:
    """
    Return a parameter of a piece as the API gives it (see ParamInfo):
    by its name, its description and the option of the piece that makes
    it.
    """
    valid = desc.valid_range()
    return dict(
        name=name, title=desc.title(), desc=desc.desc(), size=desc.size(),
        default=desc.default(),
        unit=None if desc.unit() is None else str(desc.unit()),
        range=dict(
            min=valid.min if math.isfinite(valid.min) else None,
            max=valid.max if math.isfinite(valid.max) else None,
            min_exclusive=valid.min_exclusive,
            max_exclusive=valid.max_exclusive),
        period=desc.period(), owner=list(owner))


def param_values(
        group: ObservationGroup | Galaxy, properties: Mapping[str, Any]
) -> dict[str, Any]:
    """
    Return the values of the parameters of a group (or of a galaxy
    alone): those of the given properties (numbers or lists of them, of
    keys that can select elements, e.g. disk_posa[0:4], and ties), and
    the defaults of the parameters that no key names.

    Raises
    ------
    ConfigError
        If a property is not of a parameter of the group, or the
        properties are not valid (see ParamSpace).
    """
    pdescs = group.pdescs()
    # The parameter of each key: its name, without the elements it
    # selects
    named = {key.split('[', 1)[0].strip() for key in properties}
    if unknown := sorted(named - set(pdescs)):
        raise ConfigError(f"unknown parameters: {unknown}")
    filled = dict(properties) | {
        name: _default(desc) for name, desc in pdescs.items()
        if name not in named}
    space = ParamSpace.from_properties(pdescs, filled)
    return dict(space.evaluate())


def _default(desc: Any) -> Any:
    """Return the default value of a parameter, a list for a vector."""
    default = desc.default()
    return [default] * desc.size() if desc.size() > 1 else default


def _kpc_per_arcsec(galaxy: Galaxy | None) -> float | None:
    """
    Return the length (kpc) of an arcsec at a galaxy, if its distance
    has no parameters, in the default cosmology (see GalaxyDescription).
    """
    if galaxy is None:
        return None
    distance = galaxy.distance()
    if distance is None or distance.pdescs():
        return None
    return distance.kpc_per_arcsec({}, galaxy.redshift(), DEFAULT)


def _parameters_by_part(
        root: str,
        lines: LineCatalogue,
        galaxy: Mapping[str, Any],
        problems: Sequence[ConfigProblem]
) -> tuple[list[dict[str, Any]], Galaxy | None]:
    """
    Return the parameters of the parts of a galaxy that the library does
    not make as a whole: of each of its components that it makes on its
    own (with the parts of its mass that follow it or no component, and
    have no problem), then of its distance, gravity and mass (with the
    components made on their own, and the parts of the mass that follow
    none of the others and have no problem, else those of them made
    with their components), each with the path of its option in the
    whole galaxy. A part made without the mass is made without its
    gravity too (which can follow the mass). The parameters of a part
    that is not made are not known. A component keeps its name on its
    own, and so the names of its parameters. Return too the galaxy of
    its distance, if made.
    """
    components = listify(galaxy.get('components'))
    mass = listify(galaxy.get('mass'))
    names = [component.get('name') for component in components]
    broken = {
        p.path[1] for p in problems
        if p.path[:1] == ['mass'] and len(p.path) > 1}

    def kept(made: set[str]) -> list[int]:
        # The parts of the mass with no problem that follow only the
        # components made
        return [
            j for j, part in enumerate(mass)
            if j not in broken and _followed(part) <= made]

    parameters = []
    made = []
    # The parts of the mass made with the components they follow
    proven = set()
    for index, component in enumerate(components):
        found = _made_part(root, lines, galaxy, [component], mass, [kept(
            {names[index]})])
        if found is None:
            continue
        part, used = found
        made.append(index)
        proven.update(used)
        parameters += [
            dict(p, owner=['components', index, *p['owner'][2:]])
            for p in _parameters(part) if p['owner'][:1] == ['components']]
    # The problems of a galaxy stop at its first: a part of its mass can
    # have one that is found only when it is made with its components
    indices = kept({names[i] for i in made})
    with_distance, used = _made_part(
        root, lines, galaxy, [components[i] for i in made], mass,
        [indices, [j for j in indices if j in proven]]) or (None, [])
    for p in [] if with_distance is None else _parameters(with_distance):
        if p['owner'][:1] == ['mass']:
            parameters.append(
                dict(p, owner=['mass', used[p['owner'][1]],
                               *p['owner'][2:]]))
        elif p['owner'][:1] != ['components']:
            parameters.append(p)
    return parameters, with_distance


def _made_part(
        root: str, lines: LineCatalogue, galaxy: Mapping[str, Any],
        components: list[dict[str, Any]], mass: list[dict[str, Any]],
        choices: list[list[int]]
) -> tuple[Galaxy, list[int]] | None:
    """
    Return the galaxy of the given components and the first of the
    given choices of parts of its mass (by their indices) that makes it,
    else of the components alone (without mass and gravity), and the
    indices of the parts made; None if none is made.
    """
    part = {
        key: value for key, value in galaxy.items()
        if key not in ('components', 'mass')}
    part['components'] = components
    tried = []
    for indices in choices:
        if not indices or indices in tried:
            continue
        tried.append(indices)
        made = describe_galaxy(
            part | dict(mass=[mass[j] for j in indices]), root,
            lines).galaxy
        if made is not None:
            return made, indices
    part.pop('gravity', None)
    made = describe_galaxy(part, root, lines).galaxy
    return None if made is None else (made, [])


def _followed(part: Any) -> set[str]:
    """
    Return the names of the components that a part of the mass names
    (e.g. the component it follows; see config_leaves).
    """
    return {
        leaf.value for leaf in config_leaves(part, MassComponent)
        if leaf.kind == 'components'}
