"""
The rules of version 32 of the format (2026-12-22 on), which rewrite
configurations of version 31: the clouds of a disk of clouds have a
type, of what stays fixed: their number ('fixed_count', of nclouds),
or the flux of each ('fixed_flux', of cflux, the clouds of version
31).
"""

from collections.abc import MutableMapping
from typing import Any

from .rules import Change, Rule, components, insert_first, items


__all__ = [
    'RULES',
    'CloudTypes'
]


class CloudTypes(Rule):
    """
    The clouds of a disk of clouds have a type (2026-12-22): a fixed
    number of them, or a number that follows the flux of each ring at
    a fixed flux cflux each, 'fixed_flux', the clouds of version 31
    (whose sampling, quasi-random by default, the change names).
    """

    @staticmethod
    def version() -> int:
        return 32

    def rewrite(self, config: MutableMapping[str, Any]) -> list[Change]:
        changes = []
        for galaxy_path, galaxy in items(config, 'galaxies'):
            for path, component in components(galaxy):
                clouds = component.get('clouds')
                if not (isinstance(clouds, MutableMapping)
                        and 'cflux' in clouds and 'type' not in clouds):
                    continue
                insert_first(clouds, 'type', 'fixed_flux')
                changes.append(Change(
                    galaxy_path + path + ['clouds'],
                    "clouds of a cflux are of type 'fixed_flux' (now "
                    "quasi-random by default: sampling 'random' for those "
                    "of before)"))
        return changes


RULES: tuple[Rule, ...] = (
    CloudTypes(),
)
