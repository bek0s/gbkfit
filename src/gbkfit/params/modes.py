"""
The modes of parameters: how the values of a vector parameter are given.

A parameter with a mode is given (fixed, free or tied) by coded values,
e.g. offsets from one of its elements, which the mode decodes into the
values of the parameter. The models and the expressions that read the
parameter see its decoded values, and a fit varies its coded ones.
"""

import abc

import numpy as np

from gbkfit.config import (
    TypedParser, TypedSerializable, check_options)
from gbkfit.utils import numutils


__all__ = [
    'ParamMode',
    'ParamModeIncrements',
    'ParamModeOffsets',
    'param_mode_parser'
]


class ParamMode(TypedSerializable, abc.ABC):
    """
    How the values of a vector parameter are given: by coded values,
    which the mode decodes.
    """

    @abc.abstractmethod
    def check(self, size: int) -> None:
        """
        Check that the mode suits a vector parameter.

        Parameters
        ----------
        size : int
            The number of elements of the parameter.

        Raises
        ------
        ValueError
            If the mode does not suit the parameter.
        """

    @abc.abstractmethod
    def decode(self, values: np.ndarray) -> np.ndarray:
        """
        Decode the coded values of a parameter.

        Parameters
        ----------
        values : np.ndarray
            The coded values.

        Returns
        -------
        np.ndarray
            The values of the parameter (a new array).
        """

    @abc.abstractmethod
    def encode(self, values: np.ndarray) -> np.ndarray:
        """
        Code the values of a parameter (the inverse of decode).

        Parameters
        ----------
        values : np.ndarray
            The values.

        Returns
        -------
        np.ndarray
            The coded values (a new array).
        """


class _OriginMode(ParamMode, abc.ABC):
    """
    A mode of the values of a vector parameter given from one element,
    at an origin, whose value is given as it is.
    """

    def dump(self) -> dict[str, str | int]:
        return dict(type=self.type(), origin=self._origin)

    def __init__(self, origin: int = 0):
        check_options(_OriginMode.__init__, locals())
        self._origin = origin

    def origin(self) -> int:
        """Return the index of the element whose value is given."""
        return self._origin

    def check(self, size: int) -> None:
        if not -size <= self._origin < size:
            raise ValueError(
                f"origin must be an index of the {size} elements of the "
                f"parameter; it is {self._origin}")


class ParamModeOffsets(_OriginMode):
    """
    Values given as offsets from the value of one element. The element
    at the origin is given as its value, and each other one as its
    offset from it (e.g. the position angles of the rings of a warp as
    offsets from that of the innermost ring).

    Parameters
    ----------
    origin : int, optional
        The index of the element whose value is given (negative indices
        count from the end).

    Raises
    ------
    ValueError
        If the origin is not an integer.
    """

    @staticmethod
    def type() -> str:
        return 'offsets'

    @staticmethod
    def type_title() -> str:
        return 'Offsets'

    def decode(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        decoded = values + values[self._origin]
        decoded[self._origin] = values[self._origin]
        return decoded

    def encode(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        coded = values - values[self._origin]
        coded[self._origin] = values[self._origin]
        return coded


class ParamModeIncrements(_OriginMode):
    """
    Values given as increments outward from one element. The element at
    the origin is given as its value, and each other one as its
    increment over its neighbour towards the origin (e.g. the change of
    the position angle from each ring of a warp to the next).

    Parameters
    ----------
    origin : int, optional
        The index of the element whose value is given (negative indices
        count from the end).

    Raises
    ------
    ValueError
        If the origin is not an integer.
    """

    @staticmethod
    def type() -> str:
        return 'increments'

    @staticmethod
    def type_title() -> str:
        return 'Increments'

    def decode(self, values: np.ndarray) -> np.ndarray:
        return numutils.cumsum_from(
            np.asarray(values, dtype=float), self._origin)

    def encode(self, values: np.ndarray) -> np.ndarray:
        # Each value less its neighbour towards the origin
        values = np.asarray(values, dtype=float)
        origin = self._origin % len(values)
        coded = values.copy()
        coded[origin + 1:] = values[origin + 1:] - values[origin:-1]
        coded[:origin] = values[:origin] - values[1:origin + 1]
        return coded


param_mode_parser = TypedParser(ParamMode, [
    ParamModeIncrements,
    ParamModeOffsets], family='param_mode', family_title='Parameter mode')
