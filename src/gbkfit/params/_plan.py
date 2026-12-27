"""
The evaluation of the parameters of a space (see ParamSpace.evaluate):
its plan, laid out once (see Plan), and the order of its steps
(see order_steps).
"""

import copy
import graphlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._problems import ParamProblem
from ._settings import Settings, Tie
from .elements import ParamKind, Transforms
from .errors import ParamEvaluationError
from .keys import all_elements, element_name, element_names
from .modes import ParamMode
from .pdescs import ParamDesc
from .values import ParamValues


class Plan:
    """
    The evaluation of the parameters of a space, laid out once: the
    values of all elements in one buffer, in the order of the
    parameters, with the position of each element and parameter in it
    and its values before each evaluation (those of the fixed elements,
    the solved ones without data, and nan for the others); then the
    steps in order (see order_steps), the transforms function, and the
    checks of the values.

    Parameters
    ----------
    pdescs : Mapping
        The descriptions of the parameters, by name.
    settings : Settings
        What sets each element, without problems.
    steps : Sequence
        The ties and the names of the parameters to decode, in order.
    constants : Mapping
        The values that expressions can use, by name.
    modes : Mapping
        The modes of vector parameters, by name.
    transforms : Transforms, optional
        The function that sets the Transformed elements.
    """

    def __init__(
            self,
            pdescs: Mapping[str, ParamDesc],
            settings: Settings,
            steps: Sequence[Tie | str],
            constants: Mapping[str, np.ndarray],
            modes: Mapping[str, ParamMode],
            transforms: Transforms | None
    ):
        self._pdescs = pdescs
        self._free = settings.free
        self._steps = list(steps)
        self._constants = constants
        self._modes = modes
        self._transforms = transforms
        self._elements = all_elements(pdescs)
        self._flat = {e: i for i, e in enumerate(self._elements)}
        self._layout: dict[str, tuple[int, int, bool]] = {}
        start = 0
        for name, pdesc in pdescs.items():
            self._layout[name] = (
                start, start + pdesc.size(), pdesc.is_scalar())
            start += pdesc.size()
        self._template = np.array([
            settings.fixed[e] if e in settings.fixed
            else settings.solves[e].default() if e in settings.solves
            else np.nan
            for e in self._elements])
        self._free_names = [element_name(*e) for e in settings.free]
        self._free_flat = np.array(
            [self._flat[e] for e in settings.free], dtype=int)
        self._solved_flat = {
            element_name(*e): self._flat[e] for e in settings.solves}
        self._transformed = [
            e for e, kind in settings.kinds.items()
            if kind is ParamKind.TRANSFORMED]
        self._ranged = [
            name for name, pdesc in pdescs.items()
            if pdesc.valid_range().bounded()]

    def evaluate(
            self,
            free: Mapping[str, float] | Sequence[float] | None,
            solved: Mapping[str, float] | None
    ) -> ParamValues:
        """Evaluate the parameters (see ParamSpace.evaluate)."""
        buffer = self._template.copy()
        buffer[self._free_flat] = self._free_values(free)
        if solved:
            if extra := [n for n in solved if n not in self._solved_flat]:
                raise ValueError(f"these parameters are not solved: {extra}")
            for name, value in solved.items():
                buffer[self._solved_flat[name]] = value
        namespace: dict[str, Any] = dict(self._constants)
        for name, (start, stop, scalar) in self._layout.items():
            namespace[name] = (
                float(buffer[start]) if scalar else buffer[start:stop])
        for step in self._steps:
            if isinstance(step, Tie):
                self._tie(buffer, namespace, step)
            else:
                namespace[step] = self._modes[step].decode(namespace[step])
        values = {name: namespace[name] for name in self._pdescs}
        if self._transforms:
            self._apply_transforms(buffer, values)
        self._check_values(buffer, values)
        return values

    def _free_values(
            self, free: Mapping[str, float] | Sequence[float] | None
    ) -> list[float]:
        """
        Return the values of the free elements, in order (see evaluate).
        """
        if free is None:
            given = list(self._free.values())
            if missing := [
                    name for name, element in zip(self._free_names, given)
                    if element.value() is None]:
                raise ValueError(
                    f"these free parameters have no 'value' to evaluate "
                    f"them at: {missing}")
            return [element.value() for element in given]
        if not isinstance(free, Mapping):
            free = list(free)
            if len(free) != len(self._free_names):
                raise ValueError(
                    f"expected {len(self._free_names)} free values, "
                    f"got {len(free)}")
            return free
        problems = []
        if missing := [n for n in self._free_names if n not in free]:
            problems.append(f"these free parameters are missing: {missing}")
        if extra := [n for n in free if n not in self._free_names]:
            problems.append(f"these parameters are not free: {extra}")
        if problems:
            raise ValueError('; '.join(problems))
        return [free[n] for n in self._free_names]

    def _tie(
            self, buffer: np.ndarray, namespace: dict[str, Any], tie: Tie
    ) -> None:
        """Evaluate the expression of a tie, and set its elements."""
        try:
            result = np.asarray(
                tie.expression.evaluate(namespace), dtype=float)
        except Exception as e:
            raise ParamEvaluationError(
                f"the expression of '{tie.key}' "
                f"('{tie.expression.source}') failed: {e}") from e
        if tie.indices is None:
            if result.ndim != 0:
                raise ParamEvaluationError(
                    f"the expression of '{tie.key}' gives a vector of size "
                    f"{result.size}, but '{tie.name}' is a scalar")
            namespace[tie.name] = buffer[self._flat[(tie.name, None)]] = (
                float(result))
            return
        if result.ndim > 1 or (
                result.ndim == 1 and result.size != len(tie.indices)):
            raise ParamEvaluationError(
                f"the expression of '{tie.key}' gives a vector of size "
                f"{result.size}, for a key of size {len(tie.indices)}")
        # The namespace has a view of the buffer
        namespace[tie.name][tie.indices] = result

    def _apply_transforms(
            self, buffer: np.ndarray, values: ParamValues
    ) -> None:
        """
        Apply the transforms function. It works on a copy of the values,
        and only the Transformed elements are taken from it.
        """
        result = copy.deepcopy(values)
        try:
            self._transforms(result)
        except Exception as e:
            raise ParamEvaluationError(
                f"the transforms function failed: {e}") from e
        for element in self._transformed:
            name, index = element
            try:
                if index is None:
                    value = float(result[name])
                    values[name] = buffer[self._flat[element]] = value
                else:
                    values[name][index] = result[name][index]
            except Exception as e:
                raise ParamEvaluationError(
                    f"the transforms function did not set "
                    f"'{element_name(name, index)}' to a number: {e}") from e

    def _check_values(self, buffer: np.ndarray, values: ParamValues) -> None:
        """
        Raise ParamEvaluationError if a value is not finite, or outside
        its valid range. The buffer has the coded values of the
        parameters with a mode, so those are checked in values.
        """
        if not (np.all(np.isfinite(buffer)) and all(
                np.all(np.isfinite(values[name])) for name in self._modes)):
            bad = [
                f"'{element_name(name, index)}' is {value}"
                for name, index in self._elements
                if not np.isfinite(value := (
                    values[name] if index is None else values[name][index]))]
            raise ParamEvaluationError(
                f"the values of parameters must be finite: {', '.join(bad)}")
        bad = []
        for name in self._ranged:
            pdesc = self._pdescs[name]
            value = np.atleast_1d(values[name])
            outside = np.logical_not(pdesc.valid_range().contains(value))
            if np.any(outside):
                names = element_names(
                    name, None if pdesc.is_scalar()
                    else np.flatnonzero(outside))
                bad += [
                    f"'{n}' is {v} (valid: {pdesc.valid_range()})"
                    for n, v in zip(names, value[outside])]
        if bad:
            raise ParamEvaluationError(
                f"the values of parameters must be in their valid ranges: "
                f"{', '.join(bad)}")


def order_steps(
        ties: Sequence[Tie], modes: Mapping[str, ParamMode]
) -> tuple[list[Tie | str], list[ParamProblem]]:
    """
    Order the ties and the decoding of the parameters with a mode (their
    names), so that each comes after those that set the elements it
    reads, and return them and the problems (a cycle, without steps). An
    expression that reads a parameter with a mode reads its decoded
    values, so it comes after its decoding, which comes after the ties
    of its elements.
    """
    writer = {}
    for i, tie in enumerate(ties):
        for index in [None] if tie.indices is None else tie.indices:
            writer[(tie.name, None if index is None else int(index))] = i
    graph: graphlib.TopologicalSorter = graphlib.TopologicalSorter()
    for name in modes:
        graph.add(name)
        for (written, _), i in writer.items():
            if written == name:
                graph.add(name, i)
    for i, tie in enumerate(ties):
        graph.add(i)
        for name, indices in tie.expression.reads.items():
            if name in modes:
                graph.add(i, name)
                continue
            for index in [None] if indices is None else sorted(indices):
                if (name, index) in writer:
                    graph.add(i, writer[(name, index)])
    try:
        order = list(graph.static_order())
    except graphlib.CycleError as e:
        steps = e.args[1]
        cycle = ' -> '.join(
            f"the mode of '{step}'" if isinstance(step, str)
            else f"'{ties[step].key}'"
            for step in steps)
        # At one of its expressions: a cycle has one at least
        key = next(ties[step].key for step in steps if isinstance(step, int))
        return [], [ParamProblem(
            ('properties', key),
            f"the expressions depend on each other in a cycle: {cycle}")]
    steps = [step if isinstance(step, str) else ties[step] for step in order]
    return steps, []
