"""
The rules of version 25 of the format (2026-11-26 on), which rewrite
configurations of version 24: the dispersion of a spheroid of traits is
on spheres, without height traits.
"""

from collections.abc import MutableMapping
from typing import Any

from .rules import Change, Rule, components, items


__all__ = [
    'RULES',
    'SpheroidDispersionOnSpheres'
]


class SpheroidDispersionOnSpheres(Rule):
    """
    The dispersion of a spheroid of traits is on spheres (2026-11-26): its
    dispersion traits are of the spherical radius, with a velocity
    ellipsoid aligned with spheres (along the radius, the azimuth and the
    polar angle: the radial, tangential and vertical directions of the
    cylinder at the midplane, where it is as it was), and it takes no
    height traits for them (dhtraits), which are removed: a change of the
    dispersion with height is that of the spherical radius now, by hand
    where they were not of the factor one.
    """

    @staticmethod
    def version() -> int:
        return 25

    def rewrite(self, config: MutableMapping[str, Any]) -> list[Change]:
        changes = []
        for gpath, galaxy in items(config, 'galaxies'):
            for cpath, component in components(galaxy):
                if component.get('type') != 'spheroid' \
                        or 'dptraits' not in component:
                    continue
                path = gpath + cpath
                heights = component.pop('dhtraits', None)
                changes.append(Change(path + ['dptraits'], (
                    "now on spheres: of the spherical radius, the velocity "
                    "ellipsoid aligned with spheres (as it was at the "
                    "midplane)")))
                if heights is not None:
                    given = heights if isinstance(heights, list) \
                        else [heights]
                    plain = all(
                        h is None or (isinstance(h, MutableMapping)
                                      and h.get('type') == 'one')
                        for h in given)
                    changes.append(Change(path + ['dhtraits'], (
                        "removed (of the factor one)" if plain else
                        "by hand: removed; the dispersion of a spheroid is "
                        "on spheres, and changes with height as the "
                        "spherical radius does (fold the change into its "
                        "dispersion traits)")))
        return changes


RULES: tuple[Rule, ...] = (
    SpheroidDispersionOnSpheres(),
)
