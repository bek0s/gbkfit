"""
The values of parameters, by name (see ParamValues), and new values of
some of their elements (see with_elements).
"""

from collections.abc import Mapping, Sequence
from typing import TypeAlias

import numpy as np


__all__ = [
    'ElementId',
    'ParamValues',
    'with_elements'
]


# An element of a parameter: the name of the parameter, and the index
# of the element (None for a scalar)
ElementId: TypeAlias = tuple[str, int | None]

# The values of parameters, by name: a float for a scalar, an array for
# a vector
ParamValues: TypeAlias = dict[str, float | np.ndarray]


def with_elements(
        values: Mapping[str, float | np.ndarray],
        elements: Sequence[ElementId],
        new: float | Sequence[float] | np.ndarray
) -> ParamValues:
    """
    Return the values of parameters with the given elements (each the
    name of its parameter and its index, None for a scalar) at new
    values (one for all, or one for each); copies of the vectors it
    changes.

    Parameters
    ----------
    values : Mapping
        The values of the parameters, by name.
    elements : Sequence of tuple
        The elements: the name of the parameter of each, and its index
        (None for a scalar).
    new : float or Sequence of float
        The new values: one for all the elements, or one for each.

    Returns
    -------
    ParamValues
        The values, with those of the elements replaced.
    """
    result = dict(values)
    new = np.broadcast_to(np.asarray(new, dtype=float), len(elements))
    copied = set()
    for (name, index), value in zip(elements, new):
        if index is None:
            result[name] = float(value)
            continue
        if name not in copied:
            result[name] = np.array(result[name], dtype=float)
            copied.add(name)
        result[name][index] = value
    return result
