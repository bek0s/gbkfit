"""
The rules of version 31 of the format (2026-12-04 on), which rewrite
configurations of version 30: Gaussian solves give the standard
deviation of their prior as std (and std_aicp), as the priors do, not
sigma (and sigma_aicp); and soft bounds among the joint priors give
their bounds as min and max, as the free elements do, not lower and
upper.
"""

from collections.abc import Mapping, MutableMapping
from typing import Any

from .rules import Change, Rule, items, rename


__all__ = [
    'RULES',
    'BoundMinMax',
    'SolveStd'
]


class SolveStd(Rule):
    """
    Gaussian solves give the standard deviation of their prior as std
    and std_aicp (2026-12-04; were sigma and sigma_aicp), as the priors
    do.
    """

    @staticmethod
    def version() -> int:
        return 31

    def rewrite(self, config: MutableMapping[str, Any]) -> list[Change]:
        changes = []
        for path, params in items(config, 'params'):
            for solve_path, solve in _solves(path, params):
                if solve.get('type') != 'gauss':
                    continue
                for old, new in (('sigma', 'std'), ('sigma_aicp', 'std_aicp')):
                    if old in solve:
                        rename(solve, old, new)
                        changes.append(Change(solve_path, f"{old} -> {new}"))
        return changes


class BoundMinMax(Rule):
    """
    Soft bounds among the joint priors give their bounds as min and max
    (2026-12-04; were lower and upper), as the free elements do.
    """

    @staticmethod
    def version() -> int:
        return 31

    def rewrite(self, config: MutableMapping[str, Any]) -> list[Change]:
        changes = []
        for path, params in items(config, 'params'):
            priors = params.get('priors')
            for i, prior in enumerate(priors if isinstance(priors, list)
                                      else ()):
                if not (isinstance(prior, MutableMapping)
                        and prior.get('type') == 'bound'):
                    continue
                for old, new in (('lower', 'min'), ('upper', 'max')):
                    if old in prior:
                        rename(prior, old, new)
                        changes.append(Change(
                            path + ['priors', i], f"{old} -> {new}"))
        return changes


def _solves(
        path: list[str | int], params: Mapping[str, Any]
) -> list[tuple[list[str | int], MutableMapping[str, Any]]]:
    """
    Return the solves of the properties of a params section with their
    paths: of the elements that it solves ({solve: ...}), of a key or of
    each in a list of them.
    """
    properties = params.get('properties')
    if not isinstance(properties, Mapping):
        return []
    found = []
    for key, value in properties.items():
        values = (
            enumerate(value) if isinstance(value, list)
            else [(None, value)])
        for i, item in values:
            solve = item.get('solve') if isinstance(item, Mapping) else None
            if isinstance(solve, MutableMapping):
                found.append((
                    path + ['properties', key]
                    + ([] if i is None else [i]) + ['solve'], solve))
    return found


RULES: tuple[Rule, ...] = (
    SolveStd(),
    BoundMinMax(),
)
