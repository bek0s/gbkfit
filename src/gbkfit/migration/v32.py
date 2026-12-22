"""
The rules of version 32 of the format (2026-12-22 on), which rewrite
configurations of version 31: the clouds of a disk of clouds give their
number (nclouds), not the flux of each (cflux).
"""

from collections.abc import MutableMapping
from typing import Any

from .rules import Change, Rule, components, items, rename


__all__ = [
    'RULES',
    'CloudCount'
]


# The number of clouds that a cflux becomes (the start of Clouds)
_NCLOUDS = 1_000_000


class CloudCount(Rule):
    """
    The clouds of a disk of clouds give their number, nclouds
    (2026-12-22; was the flux of each, cflux, whose number followed the
    flux of the disk). The number that a cflux gave depends on the flux
    of the disk, which a configuration does not hold: a cflux becomes
    1000000 clouds, which the change says to check.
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
                        and 'cflux' in clouds):
                    continue
                cflux = clouds['cflux']
                rename(clouds, 'cflux', 'nclouds')
                clouds['nclouds'] = _NCLOUDS
                changes.append(Change(
                    galaxy_path + path + ['clouds'],
                    f"cflux {cflux} -> nclouds {_NCLOUDS} (the number of "
                    f"clouds, no longer their flux: check it)"))
        return changes


RULES: tuple[Rule, ...] = (
    CloudCount(),
)
