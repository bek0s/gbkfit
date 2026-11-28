"""
The rules of version 28 of the format (2026-11-27 on), which rewrite
configurations of version 27: the instrument of an observation has the
parts its kind takes (an image no LSF, visibilities no PSF).
"""

from collections.abc import MutableMapping
from typing import Any

from .rules import Change, Rule, items


__all__ = [
    'RULES',
    'InstrumentParts'
]


# The part of the instrument that each kind of observation does not take
_NOT_TAKEN = dict(pixel_brightness='lsf', visibilities='psf')


class InstrumentParts(Rule):
    """
    The instrument of an observation has the parts its kind takes
    (2026-11-27): an image no LSF, visibilities no PSF. Those parts were
    refused unless null, as dumps wrote them: a null one is removed; one
    given (refused before too) is removed by hand.
    """

    @staticmethod
    def version() -> int:
        return 28

    def rewrite(self, config: MutableMapping[str, Any]) -> list[Change]:
        changes = []
        for path, observation in items(config, 'observations'):
            part = _NOT_TAKEN.get(observation.get('type'))
            instrument = observation.get('instrument')
            if part is None or not isinstance(instrument, MutableMapping) \
                    or part not in instrument:
                continue
            where = path + ['instrument', part]
            if instrument[part] is None:
                del instrument[part]
                changes.append(Change(where, (
                    f"removed (null: a {observation['type']} observation "
                    f"takes no {part.upper()})")))
            else:
                changes.append(Change(where, (
                    f"by hand: a {observation['type']} observation takes "
                    f"no {part.upper()}: remove it")))
        return changes


RULES: tuple[Rule, ...] = (
    InstrumentParts(),
)
