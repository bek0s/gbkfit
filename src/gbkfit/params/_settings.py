"""
What sets each element of the parameters of a space (see ParamSpace):
read from the elements given by key (see read_settings), with its
problems (see Settings), and the given elements with the free ones at
new start values (see start_elements).
"""

import collections
import dataclasses
import logging
import math
import numbers
from collections.abc import Collection, Mapping, Sequence

import numpy as np

from gbkfit.config import describe_unknown
from ._problems import ParamProblem, one_for_each_path
from .elements import (
    Element, FreeElement, ParamKind, Solved, Tied, Transformed, Transforms)
from .expressions import Expression
from .keys import (
    ElementId, InvalidKeyError, Key, all_elements, element_name,
    element_names, parse_key)
from .modes import ParamMode
from .pdescs import ParamDesc
from .properties import is_list
from .solves import Solve


_log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, eq=False)
class Tie:
    """
    An expression, and the elements of a parameter it sets (ties are
    equal only to themselves: their indices are arrays).
    """
    key: str
    name: str
    indices: np.ndarray | None
    expression: Expression


@dataclasses.dataclass(frozen=True)
class Settings:
    """
    What sets each element of the parameters of a space
    (see read_settings), by element, in the order of the parameters: its
    key, its kind, and the values of the fixed elements, the free
    elements and the solves of the solved ones; and the ties, by key, as
    given.
    """
    keys: dict[ElementId, str]
    kinds: dict[ElementId, ParamKind]
    fixed: dict[ElementId, float]
    free: dict[ElementId, FreeElement]
    solves: dict[ElementId, Solve]
    ties: list[Tie]

    def solved_names(self) -> set[str]:
        """Return the names of the parameters with solved elements."""
        return {name for name, _ in self.solves}

    def transforms_problems(
            self, transforms: Transforms | None
    ) -> list[ParamProblem]:
        """
        Return the problems of the transforms function: ties too, or
        elements set to None without one.
        """
        nones = [self.keys[e] for e, k in self.kinds.items()
                 if k is ParamKind.TRANSFORMED]
        if transforms and self.ties:
            return [ParamProblem(
                ('transforms',),
                "expressions and a transforms function are mutually "
                "exclusive")]
        if nones and not transforms:
            return [
                ParamProblem(
                    ('properties', key),
                    "set to None, so a transforms function must set it, but "
                    "there is none")
                for key in dict.fromkeys(nones)]
        if transforms and not nones:
            _log.warning(
                "a transforms function was given, but no parameters are "
                "set to None (tied to it)")
        return []

    def mode_problems(
            self,
            pdescs: Mapping[str, ParamDesc],
            modes: Mapping[str, ParamMode]
    ) -> list[ParamProblem]:
        """
        Return the problems of the modes: of unknown or scalar
        parameters, of parameters they do not suit, or of elements that
        the transforms function sets.
        """
        messages = []
        for name, mode in modes.items():
            pdesc = pdescs.get(name)
            if pdesc is None:
                messages.append((name, "no parameter has this name"))
            elif pdesc.is_scalar():
                messages.append((
                    name, "only vector parameters can have a mode; this one "
                          "is a scalar"))
            else:
                try:
                    mode.check(pdesc.size())
                except ValueError as e:
                    messages.append((name, str(e)))
                if any(self.kinds.get((name, i)) is ParamKind.TRANSFORMED
                       for i in range(pdesc.size())):
                    messages.append((
                        name, "the transforms function cannot set elements "
                              "of a parameter with a mode"))
        return [
            ParamProblem(('modes', name), message)
            for name, message in messages]

    def fixed_problems(
            self,
            pdescs: Mapping[str, ParamDesc],
            modes: Mapping[str, ParamMode]
    ) -> list[ParamProblem]:
        """
        Return the fixed values outside the valid ranges of their
        parameters. Those of parameters with a mode are coded, so they
        are checked when evaluated.
        """
        return one_for_each_path([
            ParamProblem(
                ('properties', self.keys[e]),
                f"'{element_name(*e)}' is {value}, outside its valid range "
                f"{pdescs[e[0]].valid_range()}")
            for e, value in self.fixed.items()
            if e[0] not in modes
            and not pdescs[e[0]].valid_range().contains(value)])

    def bounded_free(
            self,
            pdescs: Mapping[str, ParamDesc],
            modes: Mapping[str, ParamMode]
    ) -> tuple[dict[ElementId, FreeElement], list[ParamProblem]]:
        """
        Return the free elements with the ends of the valid ranges of
        their parameters as the bounds that they were not given
        (see FreeElement.within), and the starts and the bounds outside
        those ranges. Those of parameters with a mode are coded, so they
        stay as given.
        """
        free, outside = {}, []
        for element, given in self.free.items():
            free[element] = given
            valid = pdescs[element[0]].valid_range()
            if element[0] in modes or not valid.bounded():
                continue
            key, value = self.keys[element], given.value()
            if value is not None and not valid.contains(value):
                outside.append(ParamProblem(
                    ('properties', key, 'value'),
                    f"'{element_name(*element)}' starts at {value}, outside "
                    f"its valid range {valid}"))
                continue
            try:
                free[element] = given.within(valid)
            except ValueError as e:
                # Of what it was given: its prior, or its only bound
                option = (
                    'prior' if given.prior() is not None
                    else 'max' if math.isinf(given.minimum()) else 'min')
                outside.append(ParamProblem(
                    ('properties', key, option),
                    f"'{element_name(*element)}', of valid range {valid}: "
                    f"{e}"))
        return free, one_for_each_path(outside)

    def solve_problems(
            self,
            pdescs: Mapping[str, ParamDesc],
            modes: Mapping[str, ParamMode],
            derived: Mapping[str, Expression]
    ) -> list[ParamProblem]:
        """
        Return the problems of the solved elements: those of parameters
        with a mode, those whose solves give values outside the valid
        range of their parameter, and expressions (of ties or of the
        given derived values) that read their parameters.
        """
        names = self.solved_names()
        problems = [
            ParamProblem(
                ('modes', name),
                "a parameter with solved elements cannot have a mode")
            for name in sorted(names & set(modes))]
        outside = []
        for element, solve in self.solves.items():
            valid = pdescs[element[0]].valid_range()
            low, high = solve.bounds()
            if not (valid.contains(low) and valid.contains(high)):
                outside.append(ParamProblem(
                    ('properties', self.keys[element]),
                    f"the solve of '{element_name(*element)}' gives values "
                    f"in [{low}, {high}], outside its valid range {valid} "
                    f"(e.g. give it a minimum)"))
        readers = [
            (('properties', tie.key), tie.expression) for tie in self.ties
        ] + [
            (('derived', name), expression)
            for name, expression in derived.items()]
        return problems + one_for_each_path(outside) + [
            ParamProblem(
                path,
                f"it reads {read}, which have solved elements: no "
                f"expression can (their values are known only after the "
                f"objective solves them)")
            for path, expression in readers
            if (read := sorted(names & set(expression.reads)))]


class _Reader:
    """What sets each element, as read so far (see read_settings)."""

    def __init__(
            self,
            pdescs: Mapping[str, ParamDesc],
            constants: Mapping[str, np.ndarray],
            unavailable: Mapping[str, str]
    ):
        self._pdescs = pdescs
        self._constants = constants
        self._unavailable = unavailable
        self._keys: dict[ElementId, str] = {}
        self._kinds: dict[ElementId, ParamKind] = {}
        self._fixed: dict[ElementId, float] = {}
        self._free: dict[ElementId, FreeElement] = {}
        self._solves: dict[ElementId, Solve] = {}
        self._ties: list[Tie] = []

    def set(
            self,
            key: str,
            name: str,
            indices: np.ndarray | None,
            item: Element
    ) -> None:
        """
        Record what sets the given elements of a parameter. Raise
        ValueError (or InvalidExpressionError) if it is invalid.
        """
        elements = _elements_of(name, indices)
        if isinstance(item, bool):
            raise ValueError(f"{item} is not a number")
        if isinstance(item, numbers.Real):
            kind = ParamKind.FIXED
            self._fixed.update(dict.fromkeys(elements, float(item)))
        elif isinstance(item, Tied):
            kind = ParamKind.TIED
            expression = Expression(
                item.expr, self._pdescs, self._constants,
                unavailable=self._unavailable)
            self._ties.append(Tie(key, name, indices, expression))
        elif isinstance(item, Transformed):
            kind = ParamKind.TRANSFORMED
        elif isinstance(item, Solved):
            kind = ParamKind.SOLVED
            self._solves.update(dict.fromkeys(elements, item.solve))
        elif isinstance(item, FreeElement):
            kind = ParamKind.FREE
            self._free.update(dict.fromkeys(elements, item))
        else:
            raise ValueError(
                f"invalid element: {item!r} (a number, Tied, FreeElement, "
                f"Solved or Transformed)")
        self._keys.update(dict.fromkeys(elements, key))
        self._kinds.update(dict.fromkeys(elements, kind))

    def settings(self, order: Sequence[ElementId]) -> Settings:
        """
        Return what sets each element, by element in the given order.
        """
        return Settings(
            _in_order(self._keys, order), _in_order(self._kinds, order),
            _in_order(self._fixed, order), _in_order(self._free, order),
            _in_order(self._solves, order), list(self._ties))


def read_settings(
        given: Mapping[str, Element | list[Element]],
        pdescs: Mapping[str, ParamDesc],
        constants: Mapping[str, np.ndarray],
        unavailable: Mapping[str, str]
) -> tuple[Settings, list[ParamProblem]]:
    """
    Read what sets each element from the elements given by key
    (see ParamSpace), whose expressions cannot read the unavailable
    names (with why), and return it with its problems: invalid keys or
    elements, elements set more than once or never, and unknown
    parameters.
    """
    reader = _Reader(pdescs, constants, unavailable)
    problems = []

    def add(key: str, message: str) -> None:
        problems.append(ParamProblem(('properties', key), message))
    keys_of = collections.defaultdict(list)
    unknown_keys = []
    for key, value in given.items():
        try:
            parsed = parse_key(key, pdescs)
        except InvalidKeyError as e:
            add(key, str(e))
            continue
        if parsed is None:
            unknown_keys.append(key)
            continue
        # A key with an invalid element still sets its elements, so
        # that they are not also reported as missing
        for element in _elements_of(parsed.name, parsed.indices):
            keys_of[element].append(key)
        try:
            for indices, item in _items(parsed, value):
                reader.set(key, parsed.name, indices, item)
        except ValueError as e:
            add(key, str(e))
    for element, keys in keys_of.items():
        if len(keys) > 1:
            add(keys[-1], f"'{element_name(*element)}' is set more than "
                          f"once, by: {keys}")
    for name, pdesc in pdescs.items():
        if message := _missing_text(name, pdesc, keys_of):
            add(name, message)
    if unknown_keys:
        problems.append(ParamProblem(
            ('properties',),
            f"unknown parameters: {describe_unknown(unknown_keys, pdescs)}"))
    return reader.settings(all_elements(pdescs)), problems


def _missing_text(
        name: str, pdesc: ParamDesc, given: Collection[ElementId]
) -> str | None:
    """
    Return the message of a parameter that has elements without a value,
    of the elements given one; None if all have one.
    """
    elements = all_elements({name: pdesc})
    missing = [element for element in elements if element not in given]
    if not missing:
        return None
    if len(missing) == len(elements):
        return "no value; give it one"
    message = f"'{element_name(*missing[0])}' has no value; give it one"
    others = len(missing) - 1
    if others:
        message += f" (and {others} more element{'s' if others > 1 else ''})"
    return message


def start_elements(
        given: Mapping[str, Element | list[Element]],
        values: Mapping[str, float],
        settings: Settings,
        pdescs: Mapping[str, ParamDesc],
        modes: Mapping[str, ParamMode]
) -> dict[str, Element | list[Element]]:
    """
    Return the given elements, by key, with the free ones starting at
    the given values, by element name (see ParamSpace.with_values).

    Raises
    ------
    ValueError
        If some but not all the values of a parameter with a mode are
        given, or a key of several free elements gets values for some of
        them only, and the others have none.
    """
    starts = _start_values(values, settings.free, pdescs, modes)
    return {
        key: _start_element(key, parse_key(key, pdescs), value, starts)
        for key, value in given.items()}


def _items(
        key: Key, value: Element | Sequence[Element]
) -> list[tuple[np.ndarray | None, Element]]:
    """
    Split what sets the elements of a key into pairs of the indices of
    elements (None for a scalar) and one element.
    """
    if not is_list(value):
        return [(key.indices, value)]
    if key.indices is None or key.element:
        raise ValueError(
            "a list of elements needs a key of more than one element")
    if len(value) != len(key.indices):
        raise ValueError(
            f"a list of {len(value)} elements for {len(key.indices)} "
            f"elements")
    return [(key.indices[i:i + 1], v) for i, v in enumerate(value)]


def _elements_of(name: str, indices: np.ndarray | None) -> list[ElementId]:
    """Return the given elements of a parameter (all if a scalar)."""
    if indices is None:
        return [(name, None)]
    return [(name, int(i)) for i in indices]


def _in_order[T](
        mapping: Mapping[ElementId, T], order: Sequence[ElementId]
) -> dict[ElementId, T]:
    """Return the items of a mapping of elements in the given order."""
    return {e: mapping[e] for e in order if e in mapping}


def _start_values(
        values: Mapping[str, float],
        free: Mapping[ElementId, FreeElement],
        pdescs: Mapping[str, ParamDesc],
        modes: Mapping[str, ParamMode]
) -> dict[ElementId, float]:
    """
    Return the start values of the free elements that the given values
    (by element name) have, coded for the parameters with a mode.
    """
    starts = {}
    for name, index in free:
        ename = element_name(name, index)
        if name not in modes and ename in values:
            starts[(name, index)] = float(values[ename])
    for name, mode in modes.items():
        moded = [e for e in free if e[0] == name]
        names = element_names(name, range(pdescs[name].size()))
        given = [n for n in names if n in values]
        if not moded or not given:
            continue
        if len(given) < len(names):
            raise ValueError(
                f"'{name}' has a mode: give all its values, or none; "
                f"missing: {[n for n in names if n not in values]}")
        coded = mode.encode(np.array([values[n] for n in names]))
        starts.update({e: float(coded[e[1]]) for e in moded})
    return starts


def _start_element(
        key: str,
        parsed: Key,
        value: Element | list[Element],
        starts: dict[ElementId, float]
) -> Element | list[Element]:
    """
    Return what sets the elements of a key with the free ones starting
    at the start values: one free element for each, for a key of
    several elements with start values.
    """
    if is_list(value):
        return [
            _start_element(
                key, Key(parsed.name, parsed.indices[i:i + 1], True), item,
                starts)
            for i, item in enumerate(value)]
    elements = _elements_of(parsed.name, parsed.indices)
    if (not isinstance(value, FreeElement)
            or not any(e in starts for e in elements)):
        return value
    if parsed.indices is None or parsed.element or len(elements) == 1:
        return value.with_value(starts[elements[0]])
    if missing := [
            element_name(*e) for e in elements
            if e not in starts and value.value() is None]:
        raise ValueError(
            f"'{key}': no start values for {missing}, but for the other "
            f"elements of the key")
    return [value.with_value(starts.get(e, value.value())) for e in elements]
