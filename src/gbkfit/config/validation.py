"""
The validation of the values of options against their annotations
(see matches_type and type_problem), and the words of its messages: what
an annotation admits (see describe_type), and what is wrong with a value
that it does not (e.g. "must be greater than 0; it is -1").
"""

import enum
import functools
import math
import operator
import re
import types
import typing
import warnings
from collections.abc import Callable
from typing import Annotated, Any, Literal

import annotated_types
import astropy.units
import numpy as np
import pydantic
import pydantic.warnings

import gbkfit.units
from .annotations import (
    SEQUENCE_ORIGINS, split_bounds, unannotated, union_members, unit_kinds_of,
    without_none)
from .families import member_of
from .serializable import TypedSerializable


__all__ = [
    'describe_type',
    'matches_type',
    'type_error',
    'type_problem'
]


def matches_type(value: Any, type_: Any) -> bool:
    """
    Check whether a configuration value matches a type annotation.

    A bool is not a number, an int is a float, and a str is not a
    sequence of strings.

    Parameters
    ----------
    value : Any
        The value of a configuration option.
    type_ : Any
        A type annotation (e.g. ``Sequence[float] | None``).

    Returns
    -------
    bool
        Whether the value matches the annotation.

    Raises
    ------
    TypeError
        If pydantic cannot validate values of the annotation.
    """
    try:
        _adapter(type_).validate_python(value)
    except pydantic.ValidationError:
        return False
    return True


def describe_type(type_: Any) -> str:
    """
    Return the label of a type annotation, for messages.

    Parameters
    ----------
    type_ : Any
        A type annotation.

    Returns
    -------
    str
        The label: the name of a type, or the annotation without the
        names of its modules.
    """
    if type_ is type(None):
        return 'None'
    if typing.get_origin(type_) is Annotated:
        return describe_type(typing.get_args(type_)[0])
    if len(members := union_members(type_)) > 1:
        return ' | '.join(describe_type(x) for x in members)
    # Of its arguments without their markers, e.g. Sequence[int], not
    # Sequence[Annotated[int, Ge(ge=1)]]
    type_ = _without_markers(type_)
    name = getattr(type_, '__name__', None)
    label = str(type_) if typing.get_args(type_) or name is None else name
    return re.sub(r'\b(collections\.abc|types|typing)\.', '', label)


def type_problem(value: Any, type_: Any) -> str | None:
    """
    Return what is wrong with the value of an option of a type
    annotation, or None if nothing.

    The value must be of the type, and within the range of the bounds of
    the annotation (Gt, Ge, Lt and Le of annotated_types, and finite, of
    pydantic.FiniteFloat). A numpy value is checked as its Python value
    (e.g. an array as a list).

    Parameters
    ----------
    value : Any
        The value.
    type_ : Any
        The annotation (e.g. ``Annotated[float, Gt(0)] | None``).

    Returns
    -------
    str or None
        The problem (e.g. "must be greater than 0; it is -1", or
        "required; give it"), or None.

    Raises
    ------
    TypeError
        If pydantic cannot validate values of the annotation.
    """
    error = type_error(value, type_)
    return None if error is None else str(error)


def type_error(value: Any, type_: Any) -> TypeError | ValueError | None:
    """
    Return the error of the value of an option of a type annotation, of
    the problem that type_problem describes: a TypeError if the value is
    not of the type (or is null), a ValueError if it is outside the
    range or the choices of the annotation, or None if nothing is wrong.

    Parameters
    ----------
    value : Any
        The value.
    type_ : Any
        The annotation.

    Returns
    -------
    TypeError or ValueError or None
        The error, whose message is the problem, or None.

    Raises
    ------
    TypeError
        If pydantic cannot validate values of the annotation.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if value is None:
        if type(None) in union_members(type_):
            return None
        return TypeError("required; give it")
    kinds = unit_kinds_of(type_)
    if kinds is not None and _lacks_unit(value):
        number = float(getattr(value, 'value', value))
        return TypeError(
            f"needs its unit, written after the number: a unit of "
            f"{kinds.described()}; it is {number!r}")
    type_, bounds = split_bounds(without_none(type_))
    # A plain array (not a subclass, e.g. a Quantity) is checked as
    # a list
    if not matches_type(value, type_) and not (
            type(value) is np.ndarray
            and matches_type(value.tolist(), type_)):
        # A union of one value and a list of them (e.g. one value for
        # every axis, or one for each): the error of the member of the
        # form of the value
        members = union_members(unannotated(type_))
        if (len(members) > 1
                and (member := _member_of_form(value, members)) is not None):
            return type_error(value, member)
        # A union of choices or ranges is checked by each of its members
        if len(members) > 1 and any(
                _choices(x) is not None or split_bounds(x)[1]
                for x in members):
            alternatives = ' or '.join(_describe_member(x) for x in members)
            return ValueError(f"must be {alternatives}; it is {value!r}")
        if (choices := _choices(type_)) is not None:
            listed = ', '.join(repr(x) for x in choices)
            return ValueError(f"must be one of {listed}; it is {value!r}")
        if (item := _item_error(value, unannotated(type_))) is not None:
            return item
        # A list of a given length, as such
        if any(isinstance(x, annotated_types.Len) for x in bounds):
            return TypeError(
                f"must be {_describe_member(Annotated[type_, *bounds])}; "
                f"it is {value!r}")
        if (typed := _typed_error(value, members)) is not None:
            return typed
        return TypeError(
            f"must be of type {describe_type(type_)}; it is {value!r}")
    checks = [_bound(x) for x in bounds]
    if not all(check(value) for _, check in checks):
        # The whole range; "finite" only if the value is not
        within = ' and '.join(
            words for words, check in checks
            if words != 'finite' or not check(value))
        return ValueError(f"must be {within}; it is {_shown(value)}")
    if (kinds is not None and isinstance(value, astropy.units.Quantity)
            and not kinds.admits(value.unit)):
        return ValueError(
            f"must be in a unit of {kinds.names()}; it is {_shown(value)}")
    return None


@functools.cache
def _adapter(type_: Any) -> pydantic.TypeAdapter:
    """
    Return the strict pydantic validator of a type annotation.

    Raise TypeError if pydantic cannot validate values of the
    annotation. For an annotation that is not a type (e.g. 5), pydantic
    would instead warn and accept any value.
    """
    # pydantic only warns of an annotation that is not a type, so its
    # warning is made an error while the validator is made. That changes
    # the warning filters of the whole process for a moment, but only
    # once per annotation (the validator is cached), and pydantic has no
    # other way to tell. Another thread changing the filters at the same
    # moment can lose a filter, which can only show or hide a warning. A
    # program that validates in threads avoids it with context-aware
    # warnings, which give each thread filters of its own
    # (-X context_aware_warnings, or PYTHON_CONTEXT_AWARE_WARNINGS=1).
    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                'error', pydantic.warnings.ArbitraryTypeWarning)
            return pydantic.TypeAdapter(
                _lax_enums(type_), config=pydantic.ConfigDict(
                    strict=True, arbitrary_types_allowed=True))
    except (pydantic.PydanticUserError,
            pydantic.warnings.ArbitraryTypeWarning) as e:
        raise TypeError(
            f"unknown type of option: {describe_type(type_)}") from e


def _lax_enums(type_: Any) -> Any:
    """
    Return an annotation with each Enum in it validated laxly
    (pydantic.Strict(False)): configurations give the values of enums
    (e.g. 'radio'), which strict validation refuses (it takes members).
    """
    if isinstance(type_, type) and issubclass(type_, enum.Enum):
        return Annotated[type_, pydantic.Strict(False)]
    origin, args = typing.get_origin(type_), typing.get_args(type_)
    if origin is Annotated:
        return Annotated[_lax_enums(args[0]), *args[1:]]
    if origin in (typing.Union, types.UnionType):
        return typing.Union[tuple(_lax_enums(x) for x in args)]
    if args and origin in SEQUENCE_ORIGINS:
        return origin[tuple(
            x if x is Ellipsis else _lax_enums(x) for x in args)]
    return type_


def _typed_error(value: Any, members: tuple[Any, ...]) -> TypeError | None:
    """
    Return the error of a value not of an annotation of members of
    families (e.g. some tracers), in the words of configurations: their
    types, and that of the value, if it is of one; None for another
    annotation.
    """
    if not all(isinstance(x, type) and member_of(x) for x in members):
        return None
    expected = ', '.join(repr(x.type()) for x in members)
    shown = repr(
        value.type() if isinstance(value, TypedSerializable) else value)
    plural = 's' if len(members) > 1 else ''
    return TypeError(
        f"must be of the type{plural} {expected}; it is {shown}")


def _without_markers(type_: Any) -> Any:
    """
    Return an annotation without the markers of the Annotated in it, of
    its arguments too (e.g. Mapping[str, float], of
    ``Mapping[str, Annotated[float, Ge(0)]]``).
    """
    if typing.get_origin(type_) is Annotated:
        return _without_markers(typing.get_args(type_)[0])
    origin, args = typing.get_origin(type_), typing.get_args(type_)
    if not args or origin is Literal:
        return type_
    args = tuple(map(_without_markers, args))
    if origin in (typing.Union, types.UnionType):
        return functools.reduce(operator.or_, args)
    return origin[args]


def _member_of_form(value: Any, members: tuple[Any, ...]) -> Any:
    """
    Return the member of a union annotation of the form of a value, if
    it is the only one, of a union of numbers and lists alone (e.g. one
    value for every axis, or one for each; not of choices, whose message
    names them all): of a list or a tuple, its one sequence member; of a
    number, its one number member; else None.
    """
    def form(member: Any) -> str | None:
        inner = split_bounds(member)[0]
        if typing.get_origin(inner) is Annotated:
            inner = typing.get_args(inner)[0]
        if typing.get_origin(inner) in SEQUENCE_ORIGINS:
            return 'sequence'
        if inner in (int, float):
            return 'number'
        return None
    if any(form(x) is None for x in members):
        return None
    if isinstance(value, list | tuple):
        wanted = 'sequence'
    elif isinstance(value, int | float) and not isinstance(value, bool):
        wanted = 'number'
    else:
        return None
    matching = [x for x in members if form(x) == wanted]
    return matching[0] if len(matching) == 1 else None


def _shown(value: Any) -> str:
    """Return a value as messages show it: a Quantity as its text."""
    if isinstance(value, astropy.units.Quantity) and value.isscalar:
        return gbkfit.units.format_quantity(value)
    return repr(value)


def _lacks_unit(value: Any) -> bool:
    """
    Return whether the value of a quantity option lacks its unit: a real
    number, or a Quantity without a unit (e.g. read from the text
    '2.5').
    """
    if isinstance(value, astropy.units.Quantity):
        return value.unit == astropy.units.dimensionless_unscaled
    return isinstance(value, int | float) and not isinstance(value, bool)


def _item_error(value: Any, type_: Any) -> TypeError | ValueError | None:
    """
    Return the error of the first wrong item of a sequence of a sequence
    annotation (e.g. "item [1] must be greater than 0; it is -2", or
    "item [1][0] ..." in a sequence of sequences), of the type of that
    of the item, or None if the value is not a sequence of one, or no
    item is wrong.
    """
    if type(value) is np.ndarray:
        value = value.tolist()
    origin = typing.get_origin(type_)
    args = typing.get_args(type_)
    if not isinstance(value, list | tuple) or origin not in SEQUENCE_ORIGINS:
        return None
    # Of the tuples, only those of any length (e.g. tuple[int, ...])
    if origin is tuple and (len(args) != 2 or args[1] is not Ellipsis):
        return None
    item_type = args[0] if args else Any
    for i, item in enumerate(value):
        if (error := type_error(item, item_type)) is not None:
            wrong = str(error)
            # Of an item of an item, after the index of this one
            if wrong.startswith('item ['):
                inner = wrong.removeprefix('item ')
            else:
                inner = f' {wrong}'
            return type(error)(f"item [{i}]{inner}")
    return None


def _choices(type_: Any) -> tuple[Any, ...] | None:
    """
    Return the choices of an annotation of choices (a Literal or an
    Enum, or one with markers, e.g. Choices), or None if it is not one.
    """
    if typing.get_origin(type_) is Annotated:
        type_ = typing.get_args(type_)[0]
    if typing.get_origin(type_) is Literal:
        return typing.get_args(type_)
    if isinstance(type_, type) and issubclass(type_, enum.Enum):
        return tuple(member.value for member in type_)
    return None


def _describe_member(type_: Any) -> str:
    """
    Return the wording of a member of a union annotation, for messages:
    its choices (of a Literal or an Enum), or its type and range
    (e.g. "of type float greater than 0").
    """
    if (choices := _choices(type_)) is not None:
        return ', '.join(repr(x) for x in choices)
    inner, bounds = split_bounds(type_)
    lengths = [x for x in bounds if isinstance(x, annotated_types.Len)]
    # The sequence under its other markers (e.g. a unit)
    base = unannotated(inner)
    args = typing.get_args(base)
    # A list of a given length: its length and its items
    # (e.g. "a list of 2 values of type int at least 1")
    if lengths and args and typing.get_origin(base) in SEQUENCE_ORIGINS:
        length = _length_words(lengths[0].min_length, lengths[0].max_length)
        return f"{length} {_describe_member(args[0])}"
    # Finite before the type: "of type finite float greater than 0"
    finite = pydantic.AllowInfNan(False)
    within = ' and '.join(_bound(x)[0] for x in bounds if x != finite)
    kind = ('finite ' if finite in bounds else '') + describe_type(inner)
    return f"of type {kind}" + (f" {within}" if within else "")


def _bound(bound: Any) -> tuple[str, Callable[[Any], bool]]:
    """
    Return the wording of a bound of a range (e.g. 'greater than 0'),
    and its check.
    """
    match bound:
        case annotated_types.Gt(gt=b):
            return f"greater than {b}", lambda x: x > b
        case annotated_types.Ge(ge=b):
            return f"at least {b}", lambda x: x >= b
        case annotated_types.Lt(lt=b):
            return f"less than {b}", lambda x: x < b
        case annotated_types.Le(le=b):
            return f"at most {b}", lambda x: x <= b
        case pydantic.AllowInfNan(allow_inf_nan=False):
            return "finite", math.isfinite
        case annotated_types.Len(min_length=low, max_length=high):
            return _length_words(low, high), (
                lambda x: low <= len(x) and (high is None or len(x) <= high))
    raise TypeError(f"unknown bound {bound!r}")


def _length_words(low: int, high: int | None) -> str:
    """
    Return the wording of the bounds of the length of a sequence
    (see annotated_types.Len), e.g. 'a list of 2 values'.
    """
    if high == low:
        return f"a list of {low} value{'s' if low != 1 else ''}"
    if high is None:
        return f"a list of at least {low} value{'s' if low != 1 else ''}"
    return f"a list of {low} to {high} values"
