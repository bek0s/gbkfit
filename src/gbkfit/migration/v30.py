"""
The rules of version 30 of the format (2026-12-03 on), which rewrite
configurations of version 29: the relations of the Dekel-Zhao halo
calibrated on NIHAO name their simulation in expressions, as those
calibrated on APOSTLE do (relations.dz_s1_nihao, not relations.dz_s1).
"""

import re
from collections.abc import MutableMapping
from typing import Any

from .rules import EXPRESSIONS, Change, Rule, items, replaced


__all__ = [
    'RULES',
    'NihaoRelations'
]


# The new name of each relation renamed, and the calls of the old ones
_RENAMES = dict(dz_s1='dz_s1_nihao', dz_c2='dz_c2_nihao')
_CALLS = re.compile(rf'\brelations\.({"|".join(_RENAMES)})(?!\w)')


class NihaoRelations(Rule):
    """
    The relations of the Dekel-Zhao halo calibrated on NIHAO name their
    simulation (2026-12-03): relations.dz_s1_nihao and
    relations.dz_c2_nihao, as relations.dz_s1_apostle and
    relations.dz_c2_apostle name APOSTLE.
    """

    @staticmethod
    def version() -> int:
        return 30

    def rewrite(self, config: MutableMapping[str, Any]) -> list[Change]:
        changes = []
        for path, params in items(config, 'params'):
            for key in [k for k in EXPRESSIONS if k in params]:
                params[key], found = replaced(
                    params[key], _CALLS,
                    lambda m: f'relations.{_RENAMES[m.group(1)]}')
                if found:
                    changes.append(Change(path + [key], (
                        "relations.dz_s1 -> dz_s1_nihao, dz_c2 -> "
                        "dz_c2_nihao")))
        return changes


RULES: tuple[Rule, ...] = (
    NihaoRelations(),
)
