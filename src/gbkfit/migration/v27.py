"""
The rules of version 27 of the format (2026-11-27 on), which rewrite
configurations of version 26: the type of a component says what its
light is.
"""

import re
from collections.abc import Mapping, MutableMapping
from typing import Any

from ruamel.yaml.comments import CommentedMap

from .rules import EXPRESSIONS, Change, Rule, components, items


__all__ = [
    'RULES',
    'ComponentRoleTypes'
]


# The shapes of the types of components of version 26
_SHAPES = (
    'thin_disk', 'thick_disk', 'cone', 'spheroid', 'jeans_spheroid',
    'orbit_spheroid', 'point', 'particles')

# The shapes of each role of version 27 (a type {role}_{shape} of each),
# and those whose lines can absorb themselves
_ROLE_SHAPES = dict(
    line=(
        'thin_disk', 'thick_disk', 'cone', 'spheroid', 'jeans_spheroid',
        'point', 'particles'),
    continuum=_SHAPES,
    dust=('thick_disk', 'cone', 'spheroid'))
_SELF_ABSORBING = ('thick_disk', 'cone', 'spheroid')

# The options of the kinematics of the shapes that can be dust, the
# prefixes of their parameters (with the trait number, e.g. vpt2_), and
# those that dust in vertical equilibrium keeps
_KINEMATICS = dict(
    thick_disk=(
        'vptraits', 'dptraits', 'vhtraits', 'dhtraits', 'equilibrium',
        'pressure_support'),
    cone=('vptraits', 'dptraits', 'vhtraits', 'dhtraits'),
    spheroid=('vptraits', 'dptraits', 'vhtraits', 'rstep'))
_KINEMATIC_PARAMS = re.compile(r'(vpt|dpt|vht|dht)\d*_\w+|vsys')
_EQUILIBRIUM_KEEPS = ('vptraits', 'dptraits')


class ComponentRoleTypes(Rule):
    """
    The type of a component says what its light is (2026-11-27), and the
    options light and opacity are gone: a component of light {type:
    lines} is of the type line_{shape}, with the options of its light
    (lines, unit) its own, and the coefficients of its opacity {type:
    line} its option self_absorption; one of light {type: continuum} is
    of the type continuum_{shape} (bands, unit); one of opacity {type:
    dust} is of the type dust_{shape} (law). Dust takes no kinematics,
    and no systemic velocity, but the velocity and dispersion traits of
    the vertical equilibrium of its thickness: the others are removed,
    with their parameters (they did nothing). The combinations that were
    errors are left to change by hand.
    """

    @staticmethod
    def version() -> int:
        return 27

    def rewrite(self, config: MutableMapping[str, Any]) -> list[Change]:
        changes = []
        galaxies = list(items(config, 'galaxies'))
        for gpath, galaxy in galaxies:
            listed = [c for _, c in components(galaxy)]
            for cpath, component in components(galaxy):
                path = gpath + cpath
                if component.get('type') not in _SHAPES:
                    continue
                removed = _component(component, path, changes)
                if removed:
                    prefix = _prefix(
                        galaxy, component, len(galaxies), len(listed))
                    changes += _removed_params(config, prefix, removed, path)
        return changes


def _component(
        component: MutableMapping[str, Any],
        path: list[str | int],
        changes: list[Change]
) -> list[str]:
    """
    Rewrite a component of version 26 in place, adding its changes;
    return the kinds of parameters it no longer has ('kinematics', or
    'vsys' alone; none if it keeps them all).
    """
    shape = component['type']
    light, opacity = component.get('light'), component.get('opacity')
    kind = light.get('type') if isinstance(light, Mapping) else None
    absorbs = opacity.get('type') if isinstance(opacity, Mapping) else None
    role = None
    if kind == 'lines' and (
            absorbs is None
            or absorbs == 'line' and shape in _SELF_ABSORBING):
        role = 'line'
    elif kind == 'continuum' and absorbs is None:
        role = 'continuum'
    elif light is None and absorbs == 'dust':
        role = 'dust'
    if role is None or shape not in _ROLE_SHAPES[role]:
        changes.append(Change(path, (
            "by hand: a component is of lines (and their self-absorption, "
            "of a thick disk, a cone or a spheroid), of a continuum, or of "
            "dust (a thick disk, a cone or a spheroid); give it the type "
            "line_{shape}, continuum_{shape} or dust_{shape} and the "
            "options of its light or dust")))
        return []
    component['type'] = f'{role}_{shape}'
    changes.append(Change(path, f"type {shape} -> {role}_{shape}"))
    if light is not None:
        options = {k: v for k, v in light.items() if k != 'type'}
        _replace(component, 'light', options)
        changes.append(Change(path, (
            f"light: its options {sorted(options)} its own" if options
            else "light removed (its type says it)")))
    if absorbs == 'line':
        coefficients = {
            k: v for k, v in opacity.items() if k != 'type'}
        _replace(component, 'opacity', dict(self_absorption=coefficients))
        changes.append(Change(path, "opacity {type: line} -> self_absorption"))
    elif absorbs == 'dust':
        options = {k: v for k, v in opacity.items() if k != 'type'}
        _replace(component, 'opacity', options)
        changes.append(Change(path, (
            "opacity: its law its own" if options
            else "opacity removed (its type says it)")))
        return _dust_kinematics(component, shape, path, changes)
    return []


def _dust_kinematics(
        component: MutableMapping[str, Any],
        shape: str,
        path: list[str | int],
        changes: list[Change]
) -> list[str]:
    """
    Remove the kinematics that dust no longer takes, in place (all, or
    with the vertical equilibrium of its thickness, those that it does
    not use); return the kinds of parameters it no longer has.
    """
    moves = component.get('vptraits') is not None
    heights = component.get('rhtraits')
    balanced = isinstance(heights, Mapping) \
        and heights.get('type') == 'equilibrium'
    keeps = _EQUILIBRIUM_KEEPS if balanced else ()
    gone = [
        k for k in _KINEMATICS.get(shape, ())
        if k in component and k not in keeps]
    for key in gone:
        del component[key]
    if gone:
        changes.append(Change(path, (
            f"{', '.join(gone)} removed: dust moves only for the vertical "
            f"equilibrium of its thickness")))
    if not moves:
        return []
    return ['vsys'] if balanced else ['kinematics']


def _replace(
        mapping: MutableMapping[str, Any], key: str, pairs: Mapping[str, Any]
) -> None:
    """
    Replace a key of a dictionary in place by the given pairs, at its
    position (of YAML, with its comments on the first of them).
    """
    position = list(mapping).index(key)
    mapping.pop(key)
    if isinstance(mapping, CommentedMap):
        comment = mapping.ca.items.pop(key, None)
        for i, (name, value) in enumerate(pairs.items()):
            mapping.insert(position + i, name, value)
        if comment is not None and pairs:
            mapping.ca.items[next(iter(pairs))] = comment
        return
    entries = list(mapping.items())
    entries[position:position] = list(pairs.items())
    mapping.clear()
    mapping.update(entries)


def _prefix(
        galaxy: Mapping[str, Any],
        component: Mapping[str, Any],
        ngalaxies: int,
        ncomponents: int
) -> str:
    """
    Return the prefix of the parameters of a component in a setup: the
    name of its galaxy when there are several, and its own when its
    galaxy has several components.
    """
    prefix = ''
    if ngalaxies > 1 and galaxy.get('name'):
        prefix += f"{galaxy['name']}_"
    if ncomponents > 1 and component.get('name'):
        prefix += f"{component['name']}_"
    return prefix


def _removed_params(
        config: MutableMapping[str, Any],
        prefix: str,
        removed: list[str],
        path: list[str | int]
) -> list[Change]:
    """
    Remove the parameters of a component that it no longer has (its
    kinematics, or its systemic velocity alone) from the properties and
    the modes of the section params, in place; expressions that name them
    are left to change by hand.
    """
    params = config.get('params')
    if not isinstance(params, MutableMapping):
        return []
    pattern = re.compile(
        rf'{re.escape(prefix)}(vsys)$' if removed == ['vsys']
        else rf'{re.escape(prefix)}({_KINEMATIC_PARAMS.pattern})$')
    changes = []
    for option in ('properties', 'modes'):
        mapping = params.get(option)
        if not isinstance(mapping, MutableMapping):
            continue
        for key in list(mapping):
            if pattern.match(key.split('[')[0]):
                del mapping[key]
                changes.append(Change(['params', option], (
                    f"{key} removed (of the dust of {path})")))
    named = re.compile(
        rf'(?<![\w.]){pattern.pattern[:-1]}(?!\w)')
    for key in [k for k in EXPRESSIONS if k in params]:
        if named.search(str(params[key])):
            changes.append(Change(['params', key], (
                f"by hand: its expressions name parameters of the dust of "
                f"{path}, which it no longer has")))
    return changes


# The rules, in the order of the changes
RULES: tuple[Rule, ...] = (
    ComponentRoleTypes(),
)
