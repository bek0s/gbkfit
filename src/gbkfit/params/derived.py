"""
The derived values of the parameters of a space (see ParamSpace):
quantities that the models compute from the parameters, which no
expression of them can, and the functions of the models they can use
(see ParamFunctions).
"""

import abc
import dataclasses
from collections.abc import Collection, Mapping
from typing import Any

import numpy as np

from gbkfit.config import ExpressionText
from ._problems import ParamProblem
from .errors import ParamEvaluationError
from .expressions import (
    Expression, InvalidExpressionError, param_name_problem)
from .pdescs import ParamDesc, ParamUnit, make_param_unit
from .values import ParamValues


__all__ = [
    'DerivedValue',
    'ParamFunctions'
]


class ParamFunctions(abc.ABC):
    """
    Names that the derived values of parameters can use besides the
    parameters and the constants (see ParamSpace): functions of the
    models (e.g. the circular velocity of a galaxy at any radius) and
    numbers (e.g. the gravitational constant), whose values can depend
    on those of the parameters.
    """

    @abc.abstractmethod
    def names(self) -> tuple[str, ...]:
        """Return the names."""

    @abc.abstractmethod
    def bind(self, values: ParamValues) -> dict[str, Any]:
        """
        Return the value of each name (a function or a number) at the
        values of the parameters, by name.
        """


@dataclasses.dataclass(frozen=True)
class DerivedValue:
    """
    A derived value (see ParamSpace): its expression, and the unit of
    its values (an astropy unit, or a label as those of parameters;
    see ParamDesc), if any.
    """
    expr: ExpressionText
    unit: ParamUnit | str | None = None


@dataclasses.dataclass(frozen=True, eq=False)
class DerivedValues:
    """
    The derived values of a space, compiled (see compile_derived): the
    expression of each and the units of those that have one, by name, in
    order; the expressions compiled; and the constants and the names of
    the functions of the models that they can use.
    """
    sources: dict[str, str]
    units: dict[str, ParamUnit]
    expressions: dict[str, Expression]
    constants: Mapping[str, np.ndarray]
    function_names: tuple[str, ...]

    def evaluate(
            self,
            values: ParamValues,
            functions: ParamFunctions | None = None,
            names: Collection[str] | None = None
    ) -> ParamValues:
        """
        Evaluate the derived values of the given names (all if None),
        with those they read (see ParamSpace.derived_values).
        """
        needed = self._needed(names)
        namespace: dict[str, Any] = dict(self.constants) | dict(values)
        if calling := sorted(
                name for name in needed
                if set(self.expressions[name].uses)
                & set(self.function_names)):
            if functions is None:
                raise ValueError(
                    f"the derived values {calling} call functions of the "
                    f"models: give them")
            namespace |= functions.bind(values)
        derived = {}
        for name, expression in self.expressions.items():
            if name not in needed:
                continue
            try:
                result = np.asarray(
                    expression.evaluate(namespace), dtype=float)
            except Exception as e:
                raise ParamEvaluationError(
                    f"the derived value '{name}' ('{expression.source}') "
                    f"failed: {e}") from e
            namespace[name] = derived[name] = (
                float(result) if result.ndim == 0 else result)
        return derived

    def finite(
            self,
            values: ParamValues,
            functions: ParamFunctions | None,
            names: Collection[str]
    ) -> ParamValues:
        """
        Return the derived values that an expression reads
        (see ParamSpace.expression), by name.

        Raises
        ------
        ParamEvaluationError
            If one fails or is not finite (e.g. of solved elements,
            see ParamSpace.without_solved).
        """
        derived = self.evaluate(values, functions, names)
        if bad := [
                f"'{name}' is {derived[name]}" for name in sorted(names)
                if not np.all(np.isfinite(derived[name]))]:
            solved = [
                name for name, value in values.items()
                if np.any(np.isnan(value))]
            raise ParamEvaluationError(
                f"the derived values that an expression reads must be "
                f"finite: {', '.join(bad)}" + (
                    f" ({solved} have solved elements, known only after "
                    f"the objective solves them: make them free)"
                    if solved else ''))
        return derived

    def _needed(self, names: Collection[str] | None) -> set[str]:
        """
        Return the derived values of the given names (all if None) and
        those they read, and so on.
        """
        if names is None:
            return set(self.expressions)
        needed = set()
        pending = list(names)
        while pending:
            name = pending.pop()
            if name not in needed:
                needed.add(name)
                pending += [
                    used for used in self.expressions[name].uses
                    if used in self.expressions]
        return needed


def compile_derived(
        given: Mapping[str, str | DerivedValue],
        pdescs: Mapping[str, ParamDesc],
        constants: Mapping[str, np.ndarray],
        function_names: tuple[str, ...]
) -> tuple[DerivedValues, list[ParamProblem]]:
    """
    Compile the expressions of derived values, each of which can read
    the parameters, the constants, the functions of the models and the
    derived values before it. Return them, and their problems: invalid
    names, units or expressions.
    """
    sources, units, problems = _split(given)

    def add(name: str, message: str) -> None:
        problems.append(ParamProblem(('derived', name), message))
    taken = set(pdescs) | set(constants) | set(function_names)
    names = list(sources)
    expressions = {}
    for i, (name, source) in enumerate(sources.items()):
        if reason := param_name_problem(name):
            add(name, f"an invalid name of a derived value: {reason}")
        elif name in taken:
            add(name, "a derived value cannot have the name of a parameter, "
                      "a constant or a function of the models")
        elif not isinstance(source, str):
            add(name, f"a derived value must be an expression (a string); "
                      f"it is {source!r}")
        else:
            later = {
                other: "derived values can read only those before them"
                for other in names[i:]}
            try:
                expressions[name] = Expression(
                    source, pdescs, constants,
                    function_names + tuple(names[:i]), later)
            except InvalidExpressionError as e:
                add(name, str(e))
    derived = DerivedValues(
        sources, units, expressions, constants, function_names)
    return derived, problems


def _split(
        given: Mapping[str, str | DerivedValue]
) -> tuple[dict[str, str], dict[str, ParamUnit], list[ParamProblem]]:
    """
    Split derived values into their expressions and the units of those
    that have one, by name, and return them with the problems of the
    units.
    """
    sources = {}
    units = {}
    problems = []
    for name, value in given.items():
        if isinstance(value, DerivedValue):
            if value.unit is not None:
                try:
                    units[name] = make_param_unit(value.unit)
                except ValueError as e:
                    problems.append(ParamProblem(('derived', name), str(e)))
            value = value.expr
        sources[name] = value
    return sources, units, problems
