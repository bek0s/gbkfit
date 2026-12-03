"""
Helpers for sequences, mappings and other iterables.

A sequence here is a list, a tuple or a one-dimensional numpy array (not
a string), and a mapping is a dict, as in configurations.
"""

import collections
import itertools
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


__all__ = [
    'all_unique',
    'duplicates',
    'is_ascending',
    'is_mapping',
    'is_sequence',
    'is_sequence_or_mapping',
    'is_sorted',
    'listify',
    'merge_with_prefixes',
    'setify',
    'tuplify'
]


def is_mapping(x: Any) -> bool:
    """
    Check whether an object is a mapping (a dict).

    Parameters
    ----------
    x : Any
        An object.

    Returns
    -------
    bool
        Whether it is a dict.
    """
    return isinstance(x, dict)


def is_sequence(x: Any) -> bool:
    """
    Check whether an object is a sequence.

    Parameters
    ----------
    x : Any
        An object.

    Returns
    -------
    bool
        Whether it is a list, a tuple or a one-dimensional numpy array.
    """
    is_array = isinstance(x, np.ndarray) and x.ndim == 1
    return isinstance(x, (list, tuple)) or is_array


def is_sequence_or_mapping(x: Any) -> bool:
    """
    Check whether an object is a sequence or a mapping.

    Parameters
    ----------
    x : Any
        An object.

    Returns
    -------
    bool
        Whether it is a sequence or a mapping (see is_sequence and
        is_mapping).
    """
    return is_sequence(x) or is_mapping(x)


def listify[T](x: T | Sequence[T] | None) -> list[T]:
    """
    Return an object as a list.

    Parameters
    ----------
    x : Any
        An object.

    Returns
    -------
    list
        The items of a sequence (see is_sequence), no items for None, or
        else the object as the only item.
    """
    if x is None:
        return []
    return list(x) if is_sequence(x) else [x]


def tuplify[T](x: T | Sequence[T] | None) -> tuple[T, ...]:
    """
    Return an object as a tuple (see listify).

    Parameters
    ----------
    x : Any
        An object.

    Returns
    -------
    tuple
        The items of a sequence, no items for None, or else the object
        as the only item.
    """
    return tuple(listify(x))


def setify[T](x: T | Iterable[T] | None) -> set[T]:
    """
    Return an object as a set (see listify).

    Parameters
    ----------
    x : Any
        An object.

    Returns
    -------
    set
        The items of a set or of a sequence, no items for None, or else
        the object as the only item.
    """
    return set(x) if isinstance(x, set) else set(listify(x))


def merge_with_prefixes(
        dicts: list[dict[str, Any]],
        prefixes: list[str]
) -> tuple[dict[str, Any], tuple[dict[str, str], ...]]:
    """
    Merge dicts, with the keys of each prefixed by its prefix.

    Parameters
    ----------
    dicts : list[dict[str, Any]]
        The dicts.
    prefixes : list[str]
        The prefix of each dict.

    Returns
    -------
    dict[str, Any]
        The merged dict.
    tuple[dict[str, str], ...]
        For each dict, its keys and their prefixed keys.

    Raises
    ------
    ValueError
        If a prefixed key is repeated.
    """
    merged = {}
    mappings = []
    for item, prefix in zip(dicts, prefixes, strict=True):
        mapping = {key: f'{prefix}{key}' for key in item}
        repeated = sorted(set(mapping.values()) & merged.keys())
        if repeated:
            raise ValueError(f"names are repeated: {repeated}")
        merged |= {mapping[key]: value for key, value in item.items()}
        mappings.append(mapping)
    return merged, tuple(mappings)


def is_sorted(x: Sequence[Any], ascending: bool = True) -> bool:
    """
    Check whether a sequence is sorted (equal neighbours allowed).

    Parameters
    ----------
    x : Sequence
        A sequence.
    ascending : bool
        Whether in ascending (else descending) order.

    Returns
    -------
    bool
        Whether no item is after one greater (or, descending, smaller)
        than it.
    """
    if ascending:
        return all(a <= b for a, b in itertools.pairwise(x))
    return all(a >= b for a, b in itertools.pairwise(x))


def is_ascending(x: Sequence[Any]) -> bool:
    """
    Check whether a sequence is in ascending order (see is_sorted).

    Parameters
    ----------
    x : Sequence
        A sequence.

    Returns
    -------
    bool
        Whether it is in ascending order.
    """
    return is_sorted(x, ascending=True)


def duplicates[T](x: Iterable[T]) -> set[T]:
    """
    Return the items that appear more than once in an iterable.

    Parameters
    ----------
    x : Iterable
        An iterable of hashable items.

    Returns
    -------
    set
        The repeated items.
    """
    return {item for item, count in collections.Counter(x).items()
            if count > 1}


def all_unique(x: Iterable[Any]) -> bool:
    """
    Check whether no item appears more than once in an iterable.

    Parameters
    ----------
    x : Iterable
        An iterable of hashable items.

    Returns
    -------
    bool
        Whether all the items are unique.
    """
    return not duplicates(x)

