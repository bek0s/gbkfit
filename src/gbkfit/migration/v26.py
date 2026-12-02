"""
The rules of version 26 of the format (2026-11-26 on), which rewrite
configurations of version 25: a Jeans spheroid chooses the alignment of
its velocity ellipsoid, with spheres by default.
"""

from collections.abc import MutableMapping
from typing import Any

from .rules import Change, Rule, components, items


__all__ = [
    'RULES',
    'JeansSpheroidAlignment'
]


class JeansSpheroidAlignment(Rule):
    """
    A Jeans spheroid chooses the alignment of its velocity ellipsoid
    (2026-11-26): with spheres (JAM 9, of any anisotropy beta(r,
    theta)), the default, or with cylinders (JAM_cyl, of the parameter
    beta_z), as all were before. Those without one are given alignment:
    cylindrical, as they were.
    """

    @staticmethod
    def version() -> int:
        return 26

    def rewrite(self, config: MutableMapping[str, Any]) -> list[Change]:
        changes = []
        for gpath, galaxy in items(config, 'galaxies'):
            for cpath, component in components(galaxy):
                if component.get('type') != 'jeans_spheroid' \
                        or 'alignment' in component:
                    continue
                component['alignment'] = 'cylindrical'
                changes.append(Change(gpath + cpath + ['alignment'], (
                    "cylindrical, as it was (the default is spherical "
                    "now)")))
        return changes


RULES: tuple[Rule, ...] = (
    JeansSpheroidAlignment(),
)
