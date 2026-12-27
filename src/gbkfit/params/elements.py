"""
What sets the elements of the parameters of a space (see ParamSpace): a
number, or an element of this module. A Python caller gives them, and
the parsing of the properties of a configuration makes them
(see ParamSpace.from_properties). Also the kinds of elements
(see ParamKind), and the function that sets the Transformed ones
(see Transforms).
"""

import dataclasses
import enum
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple, TypeAlias

from gbkfit.config import (
    ExpressionText, InputError, Serializable, config_path,
    parse_options_for_callable, raise_all)
from .pdescs import ValidRange
from .priors import (
    Prior, PriorTruncated, PriorUniform, check_range, prior_parser)
from .solves import Solve
from .values import ParamValues


__all__ = [
    'Element',
    'Elements',
    'FreeElement',
    'ParamKind',
    'PropertyConfig',
    'Solved',
    'Tied',
    'Transformed',
    'Transforms'
]


class FreeElement(Serializable):
    """
    A free element, and its properties: the same for every fitter.

    A fitter tries values within the bounds and the support of the
    prior; a prior with bounds is cut to them (see PriorTruncated), and
    without a prior an element is flat within its bounds (optimizers add
    no prior to the cost; samplers take the uniform prior of the bounds,
    see proper_prior). The tuning of some fitters is here too: each
    fitter reads its own and ignores the others, so that the properties
    suit every fitter.

    Parameters
    ----------
    value : float, optional
        The starting value (optimizers need it; walkers start around
        it, see width).
    min : float, optional
        The lower bound (by default, the lowest valid value of its
        parameter, if any; see within).
    max : float, optional
        The upper bound (by default, the highest valid value of its
        parameter, if any).
    prior : Prior, optional
        The prior.
    sigma : float, optional
        The width of the first search of CMA-ES.
    width : float, optional
        The width of the box around the value where the walkers of emcee
        and zeus start.
    n : int, optional
        The number of values of a grid, evenly spaced from the minimum
        to the maximum.
    step : float, optional
        The relative step of the finite differences of least squares, a
        fraction of the value (see FitParamLeastSquares).

    Raises
    ------
    ValueError
        If the bounds, with the support of the prior, are empty, the
        value is not finite or not within them, sigma, width or step is
        not finite and positive, or n is not an integer of at least 2.
    """

    config_titles = dict(
        value='Value', min='Min', max='Max', prior='Prior', sigma='Sigma',
        width='Width of the starts', n='Values per element',
        step='Step of the differences')
    # One value for each element of a vector (see parse_properties)
    config_options = {
        f'*{name}': Sequence[type_] for name, type_ in dict(
            value=float, min=float, max=float, prior=Prior, sigma=float,
            width=float, n=int, step=float).items()}

    @classmethod
    def load(cls, info: Mapping[str, Any]) -> FreeElement:
        """Return the element of its properties (see dump)."""
        return cls(**parse_options_for_callable(
            dict(info), cls.__init__))

    def dump(self) -> dict[str, Any]:
        """
        Return the properties as a configuration gives them: those given
        (the prior as it was given, not cut to the bounds).
        """
        info: dict[str, Any] = {}
        for name, value in self._given.items():
            if value is None or (name in ('min', 'max') and math.isinf(value)):
                continue
            info[name] = (
                prior_parser.dump(value) if name == 'prior' else value)
        return info

    def __init__(
            self,
            value: float | None = None,
            min: float = -math.inf,
            max: float = math.inf,
            prior: Prior | None = None,
            sigma: float | None = None,
            width: float | None = None,
            n: int | None = None,
            step: float | None = None
    ):
        with config_path('min'):
            check_range(min, max)
        self._given = dict(
            value=value, min=min, max=max, prior=prior, sigma=sigma,
            width=width, n=n, step=step)
        minimum, maximum = min, max
        if prior is not None:
            low, high = prior.support()
            if minimum > low or maximum < high:
                prior = PriorTruncated(prior, minimum, maximum)
            minimum, maximum = prior.support()
        with config_path('value'):
            if value is not None and not math.isfinite(value):
                raise ValueError(
                    f"option 'value' must be finite; it is {value}")
            if value is not None and not minimum <= value <= maximum:
                raise ValueError(
                    f"option 'value' ({value}) must be in the range "
                    f"[{minimum}, {maximum}]")
        for name, option in (
                ('sigma', sigma), ('width', width), ('step', step)):
            if option is not None and not (
                    math.isfinite(option) and option > 0):
                with config_path(name):
                    raise ValueError(
                        f"option '{name}' must be finite and positive; it "
                        f"is {option}")
        if n is not None and (
                isinstance(n, bool) or not isinstance(n, int) or n < 2):
            with config_path('n'):
                raise ValueError(
                    f"option 'n' must be an integer of at least 2 (a fixed "
                    f"value is not free); it is {n!r}")
        self._value = None if value is None else float(value)
        self._minimum = float(minimum)
        self._maximum = float(maximum)
        self._prior = prior
        self._sigma = sigma
        self._width = width
        self._n = n
        self._step = step

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FreeElement) and self.dump() == other.dump()

    def __repr__(self) -> str:
        options = ', '.join(f'{k}={v!r}' for k, v in self.dump().items())
        return f"FreeElement({options})"

    def with_value(self, value: float | None) -> FreeElement:
        """Return a copy of it that starts at another value."""
        return FreeElement(**self._given | dict(value=value))

    def within(self, valid: ValidRange) -> FreeElement:
        """
        Return a copy of it with the ends of a valid range as the bounds
        that it was not given (e.g. of its parameter; see ParamDesc).

        Raises
        ------
        ValueError
            If its bounds are then empty, or its value is not in them.
        """
        given = self._given
        return FreeElement(**given | dict(
            min=valid.min if math.isinf(given['min']) else given['min'],
            max=valid.max if math.isinf(given['max']) else given['max']))

    def value(self) -> float | None:
        """Return the starting value, if any."""
        return self._value

    def minimum(self) -> float:
        """
        Return the lowest value the fitters may try: the lower bound, or
        that of the support of the prior, whichever is higher.
        """
        return self._minimum

    def maximum(self) -> float:
        """
        Return the highest value the fitters may try: the upper bound,
        or that of the support of the prior, whichever is lower.
        """
        return self._maximum

    def prior(self) -> Prior | None:
        """Return the prior (cut to the bounds), if any."""
        return self._prior

    def proper_prior(self) -> Prior:
        """
        Return the prior, or else the uniform prior of the bounds (of
        the samplers, which need a proper one).

        Raises
        ------
        InputError
            If there is no prior, and a bound is missing.
        """
        if self._prior is not None:
            return self._prior
        self.check_bounded("a sampler needs option '{}', or a prior")
        return PriorUniform(self._minimum, self._maximum)

    def check_bounded(self, message: str) -> None:
        """
        Raise InputError for each bound that is missing, at its option.

        Parameters
        ----------
        message : str
            The message, with {} for the name of the option.
        """
        raise_all([
            InputError(message.format(name), [name])
            for name, bound in (
                ('min', self._minimum), ('max', self._maximum))
            if math.isinf(bound)], "bounds are missing")

    def sigma(self) -> float | None:
        """Return the width of the first search of CMA-ES, if any."""
        return self._sigma

    def width(self) -> float | None:
        """
        Return the width of the box of the starts of walkers, if any.
        """
        return self._width

    def n(self) -> int | None:
        """Return the number of values of a grid, if any."""
        return self._n

    def step(self) -> float | None:
        """
        Return the relative step of the finite differences of least
        squares, if any.
        """
        return self._step


@dataclasses.dataclass(frozen=True)
class Tied:
    """
    Elements tied to an expression of other parameters and constants
    (e.g. Tied('vmax * 0.9'); see ParamSpace for what it can use).
    """
    expr: ExpressionText


@dataclasses.dataclass(frozen=True)
class Solved:
    """
    Elements solved at each evaluation of an objective, from the data,
    by a solve (see Solve), in the valid range of the parameter: only
    those of parameters that the model is linear in can be.
    """
    solve: Solve


@dataclasses.dataclass(frozen=True)
class Transformed:
    """Elements that the transforms function of the space sets."""


# What sets some elements of a parameter: a number fixes them
Element: TypeAlias = float | Tied | FreeElement | Solved | Transformed

# What sets the elements of the parameters, by key (e.g. 'v[1:]'): one
# element for all those of the key, or one for each
Elements: TypeAlias = Mapping[str, Element | Sequence[Element]]


class _SolveConfig(NamedTuple):
    """
    The configuration of solved elements.

    Parameters
    ----------
    solve : Solve
        How their values are solved.
    """

    solve: Solve


# What sets an element (or all those of a key) in a configuration, by
# the type of its options (see gbkfit.config.schema): the forms that
# parse_properties reads
_ElementConfig: TypeAlias = (
    float | ExpressionText | FreeElement | _SolveConfig | None)
PropertyConfig: TypeAlias = _ElementConfig | Sequence[_ElementConfig]


class ParamKind(enum.Enum):
    """What sets the value of an element of a parameter."""
    FIXED = 'fixed'              # a number
    TIED = 'tied'                # an expression
    FREE = 'free'                # the caller (e.g. a fitter)
    SOLVED = 'solved'            # its solve, of the data (see Solve)
    TRANSFORMED = 'transformed'  # the transforms function (set to None)


# A function that sets the Transformed elements, in the values of all
# parameters (see ParamSpace)
Transforms: TypeAlias = Callable[[ParamValues], None]
