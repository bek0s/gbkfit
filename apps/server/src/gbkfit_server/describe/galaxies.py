"""
The descriptions of galaxies: their parameters and their problems. No
device and no observation is needed (see gbkfit.setup.describe_galaxy).

If a galaxy has an error, the library cannot make it as a whole. The
galaxy is then described part by part, so that an error in one part does
not hide the parameters of the others.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import gbkfit.setup
from gbkfit.config import ConfigProblem, config_leaves
from gbkfit.cosmology import DEFAULT
from gbkfit.model import Galaxy, LineCatalogue, MassComponent
from gbkfit.utils.iterutils import listify
from gbkfit_server.errors import MISTAKES
from gbkfit_server.model import Problems
from gbkfit_server.scene.param_values import param_values
from gbkfit_server.workspace.drafts import Draft, GalaxyDraft
from gbkfit_server.workspace.named_pieces import draft_options, given_values
from gbkfit_server.workspace.setup_lines import setup_lines
from gbkfit_server.workspace.workspace import Workspace

from .nodes import element_radii, node_radii
from .owners import galaxy_parameter_keys
from .parameters import Parameter, parameter_of
from .problems import problem_of


__all__ = [
    'GalaxyDescription',
    'describe_galaxy',
    'galaxy_value_problems'
]


class GalaxyDescription(Problems):
    """The parameters and the problems of a galaxy."""
    parameters: tuple[Parameter, ...]
    """In the order of the library."""
    is_whole: bool
    """
    Whether the galaxy could be made as a whole. If not, the parameters
    are those of the parts that could be made alone.
    """
    node_radii: tuple[tuple[float, ...] | None, ...]
    """
    The radii of the nodes of each component (arcsec), e.g. of the rings
    of a disk; null if the options of the component give no nodes, or
    nodes that are not valid.
    """
    kpc_per_arcsec: float | None
    """
    The length of an arcsec at the galaxy, in the default cosmology.
    null if the galaxy has no distance, or if its distance has
    parameters.
    """
    moved_by_mass: tuple[int, ...] | None
    """
    The indices of the components that take their velocities from the
    mass of the galaxy; null if the galaxy could not be made as a whole.
    """


def describe_galaxy(workspace: Workspace, draft: Draft) -> GalaxyDescription:
    """
    Describe a galaxy. The values of its parameters are not given, so
    the problems are only those of the options.
    """
    project, options = draft_options(workspace, draft, 'galaxies')
    lines = setup_lines(project)
    description = gbkfit.setup.describe_galaxy(options, project.path, lines)
    made = description.galaxy
    if made is not None:
        parameters, with_distance = _parameters(made), made
    else:
        parameters, with_distance = _parameters_by_part(
            project.path, lines, options, description.problems)
    return GalaxyDescription(
        problems=tuple(map(problem_of, description.problems)),
        parameters=tuple(parameters), is_whole=made is not None,
        node_radii=tuple(map(node_radii, listify(options.get('components')))),
        kpc_per_arcsec=_kpc_per_arcsec(with_distance),
        moved_by_mass=None if made is None else made.moved_by_mass())


def galaxy_value_problems(
        workspace: Workspace, draft: GalaxyDraft) -> Problems:
    """
    Return the problems that the options of a galaxy have only at the
    given values of its parameters (see Galaxy.value_problems). An
    example is a largest height that cuts off the density of a disk.

    There are none if the galaxy or the values are not valid. The
    description and the renders of the galaxy report these errors.
    """
    project, options = draft_options(workspace, draft, 'galaxies')
    given = given_values(project, draft.content, draft.values)
    made = gbkfit.setup.describe_galaxy(
        options, project.path, setup_lines(project)).galaxy
    if made is None:
        return Problems(problems=())
    try:
        problems = made.value_problems(param_values(made, given.properties))
    except MISTAKES:
        problems = ()
    return Problems(problems=tuple(map(problem_of, problems)))


def _parameters(galaxy: Galaxy) -> list[Parameter]:
    """
    Return the parameters of a galaxy, in the order of the library.
    """
    keys, owners = galaxy_parameter_keys(galaxy), galaxy.param_owners()
    return [
        parameter_of(
            name, keys[name], description, owners[name],
            element_radii(galaxy, owners[name], description))
        for name, description in galaxy.pdescs().items()]


def _owned(parameter: Parameter, *owner: str | int) -> Parameter:
    """Return a copy of a parameter with another owner."""
    return parameter.model_copy(update=dict(owner=owner))


def _kpc_per_arcsec(galaxy: Galaxy | None) -> float | None:
    """
    Return the length of an arcsec at a galaxy, in the default
    cosmology. None if the galaxy has no distance, or if its distance
    has parameters.
    """
    if galaxy is None:
        return None
    distance = galaxy.distance()
    if distance is None or distance.pdescs():
        return None
    return distance.kpc_per_arcsec({}, galaxy.redshift(), DEFAULT)


def _parameters_by_part(
        folder: str,
        lines: LineCatalogue,
        galaxy: Mapping[str, Any],
        problems: Sequence[ConfigProblem]
) -> tuple[list[Parameter], Galaxy | None]:
    """
    Return the parameters of the parts of a galaxy that the library
    cannot make as a whole.

    First, each component is made alone, with the parts of the mass that
    follow this component or no component. Then the distance, the
    gravity and the mass are made, together with the components that
    could be made. The parameters of a part that cannot be made are not
    known.

    A part of the mass is left out if it has a problem, or if it follows
    a component that cannot be made. Gravity can depend on the mass, so
    without mass it is left out too. The parameters keep the names that
    they have in the whole galaxy.

    Parameters
    ----------
    folder : str
        The folder that the paths in the options are relative to.
    lines : LineCatalogue
        The lines that the galaxy can name.
    galaxy : Mapping
        The options of the galaxy.
    problems : Sequence of ConfigProblem
        The problems of the whole galaxy.

    Returns
    -------
    list of Parameter
        The parameters, each with the path of its option in the whole
        galaxy.
    Galaxy or None
        The galaxy with the distance; None if it cannot be made.
    """
    components = listify(galaxy.get('components'))
    mass = listify(galaxy.get('mass'))
    names = [component.get('name') for component in components]
    broken = {
        p.path[1] for p in problems
        if p.path[:1] == ['mass'] and len(p.path) > 1}

    def kept(made: set[str]) -> list[int]:
        # The parts of the mass without a problem that follow only the
        # given components
        return [
            j for j, part in enumerate(mass)
            if j not in broken and _followed(part) <= made]

    parameters: list[Parameter] = []
    made = []
    # The parts of the mass with which one of the components could be
    # made
    proven = set()
    for index, component in enumerate(components):
        found = _made_part(folder, lines, galaxy, [component], mass, [kept(
            {names[index]})])
        if found is None:
            continue
        part, used = found
        made.append(index)
        proven.update(used)
        parameters += [
            _owned(p, 'components', index, *p.owner[2:])
            for p in _parameters(part) if p.owner[:1] == ('components',)]
    # The library stops at the first problem of a galaxy. So a part of
    # the mass can have a problem that shows only when it is made with
    # its component. If the galaxy cannot be made with all parts, the
    # second choice has only the parts that have been made before.
    indices = kept({names[i] for i in made})
    with_distance, used = _made_part(
        folder, lines, galaxy, [components[i] for i in made], mass,
        [indices, [j for j in indices if j in proven]]) or (None, [])
    for p in [] if with_distance is None else _parameters(with_distance):
        if p.owner[:1] == ('mass',):
            parameters.append(
                _owned(p, 'mass', used[int(p.owner[1])], *p.owner[2:]))
        elif p.owner[:1] != ('components',):
            parameters.append(p)
    return parameters, with_distance


def _made_part(
        folder: str, lines: LineCatalogue, galaxy: Mapping[str, Any],
        components: list[dict[str, Any]], mass: list[dict[str, Any]],
        choices: list[list[int]]
) -> tuple[Galaxy, list[int]] | None:
    """
    Make a galaxy from some of its components and some parts of its
    mass.

    The first choice of parts that makes a galaxy is used. If none does,
    the galaxy is made from the components alone, without mass and
    gravity.

    Parameters
    ----------
    folder : str
        The folder that the paths in the options are relative to.
    lines : LineCatalogue
        The lines that the galaxy can name.
    galaxy : Mapping
        The options of the whole galaxy.
    components : list of dict
        The options of the components.
    mass : list of dict
        The options of all parts of the mass.
    choices : list of list of int
        The choices of parts of the mass, by index, in the order to try.

    Returns
    -------
    tuple or None
        The galaxy and the indices of the parts of the mass that it has;
        None if no galaxy could be made.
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
        made = gbkfit.setup.describe_galaxy(
            part | dict(mass=[mass[j] for j in indices]), folder,
            lines).galaxy
        if made is not None:
            return made, indices
    part.pop('gravity', None)
    made = gbkfit.setup.describe_galaxy(part, folder, lines).galaxy
    return None if made is None else (made, [])


def _followed(part: Any) -> set[str]:
    """
    Return the names of the components that the options of a part of the
    mass name, e.g. the component that the part follows (see
    config_leaves).
    """
    return {
        leaf.value for leaf in config_leaves(part, MassComponent)
        if leaf.kind == 'components'}
