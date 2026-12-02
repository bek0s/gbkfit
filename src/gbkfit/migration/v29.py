"""
The rules of version 29 of the format (2026-12-02 on), which rewrite
configurations of version 28: the spectral axes of datasets and
observations name their rest frames and what their values are in words,
not in the codes of FITS (frame: barycentric, not BARYCENT; kind:
air_wavelength, not type: AWAV), and so do the coverages of visibilities
(frame: lsrk, not that of CASA, LSRK).
"""

from collections.abc import Mapping, MutableMapping
from typing import Any

from .rules import Change, Rule, items, rename


__all__ = [
    'RULES',
    'SpectralWords'
]


# The rest frame of each code of FITS (SPECSYS) of the spectral axes,
# and of each code of CASA of the coverages of visibilities
_FRAMES = dict(
    TOPOCENT='topocentric', GEOCENTR='geocentric', BARYCENT='barycentric',
    HELIOCEN='heliocentric', LSRK='lsrk', LSRD='lsrd',
    GALACTOC='galactocentric', LOCALGRP='local_group',
    CMBDIPOL='cmb_dipole', SOURCE='source')
_COVERAGE_FRAMES = dict(LSRK='lsrk', BARY='barycentric')

# The kind of the spectral axis of data of each type of FITS (CTYPE)
_KINDS = {
    'WAVE': 'wavelength', 'AWAV': 'air_wavelength',
    'WAVE-LOG': 'log_wavelength', 'AWAV-LOG': 'log_air_wavelength',
    'FREQ': 'frequency', 'VRAD': 'radio_velocity',
    'VOPT': 'optical_velocity'}


class SpectralWords(Rule):
    """
    The spectral axes of datasets and observations name their rest
    frames and what their values are in words (2026-12-02): frame:
    barycentric, not BARYCENT, and kind: air_wavelength, not type: AWAV;
    so do the coverages of visibilities: frame: lsrk, not LSRK. A value
    that is not a code of version 28 (refused then too) is left to
    change by hand.
    """

    @staticmethod
    def version() -> int:
        return 29

    def rewrite(self, config: MutableMapping[str, Any]) -> list[Change]:
        changes = []
        for section in ('datasets', 'observations'):
            for path, piece in items(config, section):
                spectral = piece.get('spectral')
                if isinstance(spectral, MutableMapping):
                    where = path + ['spectral']
                    if 'type' in spectral:
                        rename(spectral, 'type', 'kind')
                        changes += _words(
                            spectral, 'kind', _KINDS, where, 'type')
                    changes += _words(spectral, 'frame', _FRAMES, where)
                coverage = piece.get('coverage')
                if isinstance(coverage, MutableMapping):
                    changes += _words(
                        coverage, 'frame', _COVERAGE_FRAMES,
                        path + ['coverage'])
        return changes


def _words(
        options: MutableMapping[str, Any],
        key: str,
        words: Mapping[str, str],
        path: list[str | int],
        renamed: str | None = None
) -> list[Change]:
    """
    Replace the code of an option, if given, by its word (of the codes
    given), in place, and return the change (of the option of the old
    name renamed, if any).
    """
    if key not in options:
        return []
    code = options[key]
    if not isinstance(code, str) or code not in words:
        return [Change(path + [key], (
            f"by hand: {code!r} is not a code of version 28; give one of "
            f"{sorted(set(words.values()))}"))]
    options[key] = words[code]
    message = f"{code} -> {words[code]}" if renamed is None \
        else f"{renamed}: {code} -> {key}: {words[code]}"
    return [Change(path + [key], message)]


RULES: tuple[Rule, ...] = (
    SpectralWords(),
)
