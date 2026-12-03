"""
Helpers for the type annotations of options.

The options of the constructors of GBKFIT are described by the type
annotations of their parameters: their types, their ranges and choices
(e.g. ``Annotated[float, Gt(0)]``, ``Literal['a', 'b']``) and their
units (``Unit``). They are checked against them in Python calls
(see check_options) and in configurations
(see parse_options_for_callable).
"""

import collections.abc
import dataclasses
import enum
import functools
import math
import re
import types
import typing
import warnings
from collections.abc import Callable, Mapping
from typing import Annotated, Any, Literal, NamedTuple, Self, TypeAlias

import annotated_types
import astropy.units
import numpy as np
import pydantic
import pydantic.warnings

import gbkfit.units


__all__ = [
    'Choices',
    'Column',
    'DataFile',
    'FilePath',
    'LabelledEnum',
    'QuantityOrText',
    'ScalarQuantity',
    'Seed',
    'Unit',
    'UnitKinds',
    'Varying',
    'config_form',
    'describe_type',
    'inclusive_bound',
    'is_asdf_file',
    'is_quantity',
    'matches_type',
    'option_types',
    'split_data_file',
    'type_error',
    'type_problem',
    'union_members',
    'unit_kinds_of',
    'unit_of',
    'varying_options',
    'varying_table'
]


@dataclasses.dataclass(frozen=True)
class Unit:
    """
    The unit of an option, as a marker of its annotation, e.g.
    ``Annotated[float, Gt(0), Unit('arcsec')]``.

    It labels the values (in descriptions and schemas); it does not
    convert them.

    Parameters
    ----------
    unit : str
        The unit (e.g. 'arcsec', 'km/s').
    """

    unit: str


@dataclasses.dataclass(frozen=True, init=False)
class UnitKinds:
    """
    The kinds of unit of a quantity option, as a marker of its
    annotation: each by its name for people, with units of it, from the
    smallest; e.g. ``UnitKinds(wavelength=('Angstrom',
    'nm'), frequency=('kHz', 'MHz'))``. A value is in a unit of one of
    the kinds (e.g. um, or GHz).

    Unlike Unit, the values carry their unit, which is checked
    (see type_problem): messages name the kinds, and schemas list their
    units (e.g. as the units a form of the option suggests).

    Parameters
    ----------
    **kinds : str or Sequence of str
        The units of each kind, by its name.
    """

    kinds: tuple[tuple[str, tuple[str, ...]], ...]

    def __init__(self, **kinds: str | tuple[str, ...]):
        object.__setattr__(self, 'kinds', tuple(
            (name, (units,) if isinstance(units, str) else tuple(units))
            for name, units in kinds.items()))

    def admits(self, unit: Any) -> bool:
        """Return whether a unit is of one of the kinds."""
        return _admits(unit, tuple(units[0] for _, units in self.kinds))

    def names(self) -> str:
        """
        Return the names of the kinds, e.g. 'wavelength or frequency'.
        """
        return _either([name for name, _ in self.kinds])

    def described(self) -> str:
        """
        Return the kinds with their units, e.g. 'wavelength
        (Angstrom, nm) or frequency (kHz, MHz)'.
        """
        return _either([
            f"{name} ({', '.join(units)})" for name, units in self.kinds])


def _either(words: list[str]) -> str:
    """Words joined by commas, the last by 'or'."""
    return words[0] if len(words) == 1 \
        else f"{', '.join(words[:-1])} or {words[-1]}"


@functools.cache
def _admits(unit: Any, units: tuple[str, ...]) -> bool:
    """
    Whether a unit is of the kind of one of units (see UnitKinds), found
    once for each: astropy takes long to tell.
    """
    import astropy.units
    return any(unit.is_equivalent(astropy.units.Unit(x)) for x in units)


@dataclasses.dataclass(frozen=True, init=False)
class Choices:
    """
    The titles of the choices of an option, as a marker of its
    annotation, e.g. ``Annotated[Literal['tan',
    'rad'], Choices(tan='Tangential', rad='Radial')]``: a name for
    people of each choice (in schemas), in sentence case. Choices that
    are not names (e.g. numbers) are given as a mapping, ``Choices({1:
    'First order'})``.

    Parameters
    ----------
    titles : Mapping, optional
        The title of each choice, by choice.
    **named : str
        The title of each choice, by choice (choices that are names).
    """

    titles: tuple[tuple[Any, str], ...]

    def __init__(
            self, titles: Mapping[Any, str] | None = None, **named: str
    ):
        object.__setattr__(
            self, 'titles', tuple({**(titles or {}), **named}.items()))

    def of(self, choice: Any) -> str | None:
        """Return the title of a choice, if it has one."""
        return dict(self.titles).get(choice)


class LabelledEnum(enum.StrEnum):
    """
    An enum of the choices of an option whose members carry their
    titles, as Choices gives those of a Literal: e.g. ``AIR = 'air',
    'Air'``, the value and then the label (a name for people, in
    sentence case; not 'title', a method of str). Configurations give
    the values.
    """

    label: str

    def __new__(cls, value: str, label: str) -> Self:
        member = str.__new__(cls, value)
        member._value_ = value
        member.label = label
        return member


@dataclasses.dataclass(frozen=True)
class Varying:
    """
    The marker of an option that can vary along the spectral axis, e.g.
    ``Annotated[float, Gt(0), Unit('arcsec'), Varying(SpectralTable)]``:
    given as a value, or as a table of values, of its class (table;
    see gbkfit.instrument.SpectralTable, and PSF.varying).
    """

    table: type


@dataclasses.dataclass(frozen=True)
class _ConfigForm:
    """
    The marker of a type whose values configurations give in a form of
    their own (see parse_options_for_callable).
    """

    name: str


def config_form(type_: Any) -> str | None:
    """
    Return the name of the form of their own that configurations give
    the values of an annotation in (e.g. 'path', of FilePath;
    see _ConfigForm), or None if none.

    Parameters
    ----------
    type_ : Any
        The type annotation.

    Returns
    -------
    str or None
        The name of its form, if any.
    """
    if typing.get_origin(type_) is not Annotated:
        return None
    return next((
        x.name for x in type_.__metadata__ if isinstance(x, _ConfigForm)),
        None)


# The path of a file; in a configuration, relative to the directory of
# the configuration (see resolve_path)
FilePath: TypeAlias = Annotated[str, _ConfigForm('path')]

# A quantity of one value (e.g. a width of the light): in a
# configuration, its text, a number and its unit (e.g. '2.5 Angstrom';
# see gbkfit.units.parse_quantity); its kinds of unit are given by a
# marker (see UnitKinds)
ScalarQuantity: TypeAlias = Annotated[
    astropy.units.Quantity, _ConfigForm('quantity')]

# A quantity of one value that Python also gives as its text, which the
# callee reads (e.g. a rest, see gbkfit.grid.make_rest); in a
# configuration, its text, as of a ScalarQuantity
QuantityOrText: TypeAlias = Annotated[
    str | astropy.units.Quantity, _ConfigForm('quantity')]

# A file of data, an array or a table (see gbkfit.io): its filename (of
# a FITS file, its first HDU with data), or its filename and where the
# data are in it: the HDU of a FITS file (e.g. 'SCI'), or the path of an
# array in the tree of an ASDF file (e.g. 'roman/data'); in a
# configuration, a filename, or a dict with the filename (file) and the
# HDU (hdu) or the path (path)
DataFile: TypeAlias = Annotated[
    str | tuple[str, int | str], _ConfigForm('data_file')]

# The seed of random numbers: of NumPy, whose legacy generator (which
# the seeds of some fitters go to) takes those below 2^32
Seed: TypeAlias = Annotated[
    int, annotated_types.Ge(0), annotated_types.Le(2**32 - 1)]


class Column(NamedTuple):
    """
    A column of a table file; in a configuration, a dict with its name
    (column) and its unit (unit).

    Parameters
    ----------
    column : str
        Its name.
    unit : str, optional
        The unit of its values: if the file gives one, they are
        converted to it; if not (e.g. a CSV file), they are taken to be
        in it. By default, the unit of the file.
    """

    config_titles = dict(column='Column', unit='Unit')

    column: str
    unit: str | None = None


def is_asdf_file(filename: str) -> bool:
    """
    Return whether a file of data is an ASDF file (see DataFile).

    Parameters
    ----------
    filename : str
        The filename.

    Returns
    -------
    bool
        Whether it is an ASDF file (by its extension).
    """
    return filename.lower().endswith('.asdf')


def split_data_file(file: DataFile) -> tuple[str, int | str | None]:
    """
    Return the filename of a file of data (see DataFile) and where the
    data are in it, None if not given (the first of the format).

    Parameters
    ----------
    file : DataFile
        The file.

    Returns
    -------
    str
        The filename.
    int or str or None
        Where the data are: the HDU of a FITS file or the path of an
        ASDF file; None if not given.
    """
    return (file, None) if isinstance(file, str) else (file[0], file[1])


# The bounds of the ranges of options, and finiteness (e.g. of
# pydantic.FiniteFloat; see type_problem)
_BOUNDS = (
    annotated_types.Gt, annotated_types.Ge, annotated_types.Lt,
    annotated_types.Le, annotated_types.Len, pydantic.AllowInfNan(False))

# The origins of the annotations of sequences (e.g. Sequence[float])
_SEQUENCES = (list, tuple, collections.abc.Sequence)


@functools.cache
def _adapter(type_: typing.Any) -> pydantic.TypeAdapter:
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
    # moment can lose a filter, which can only show or hide a warning.
    # TODO: once Python 3.14 is the minimum, have the server run with
    # context-aware warnings (-X context_aware_warnings, or the variable
    # PYTHON_CONTEXT_AWARE_WARNINGS=1). Each thread then has filters of
    # its own, which tested as fixing this (2026-11-04); it has to be
    # set when Python starts, and Python 3.12 and 3.13 do not have it.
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
            f"the following type is not recognized: "
            f"{describe_type(type_)}") from e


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
    if args and origin in _SEQUENCES:
        return origin[tuple(
            x if x is Ellipsis else _lax_enums(x) for x in args)]
    return type_


def matches_type(value: typing.Any, type_: typing.Any) -> bool:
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


def describe_type(type_: typing.Any) -> str:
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
    origin, args = typing.get_origin(type_), typing.get_args(type_)
    if origin in _SEQUENCES and args:
        # Of its items without their markers, e.g. Sequence[int], not
        # Sequence[Annotated[int, Ge(ge=1)]]
        type_ = origin[tuple(
            typing.get_args(x)[0] if typing.get_origin(x) is Annotated
            else x for x in args)]
    name = getattr(type_, '__name__', None)
    label = str(type_) if args or name is None else name
    return re.sub(r'\b(collections\.abc|types|typing)\.', '', label)


def option_types(func: Callable) -> dict[str, Any]:
    """
    Return the type annotations of the parameters of a callable, with
    their markers (the metadata of Annotated).

    Parameters
    ----------
    func : Callable
        A function or a method (e.g. ``cls.__init__``).

    Returns
    -------
    dict
        The annotation of each annotated parameter.
    """
    return dict(_option_types(getattr(func, '__func__', func)))


@functools.cache
def _option_types(func: Callable) -> dict[str, Any]:
    """
    The annotations of a function, resolved once (see option_types).
    """
    hints = typing.get_type_hints(func, include_extras=True)
    hints.pop('return', None)
    return hints


def union_members(type_: Any) -> tuple[Any, ...]:
    """
    Return the members of a union annotation (e.g. ``int | None``), or
    the annotation itself.

    Parameters
    ----------
    type_ : Any
        The type annotation.

    Returns
    -------
    tuple
        Its members, or the annotation alone.
    """
    if typing.get_origin(type_) in (typing.Union, types.UnionType):
        return typing.get_args(type_)
    return (type_,)


def _without_none(type_: Any) -> Any:
    """Return an annotation without None, if it is a union with it."""
    members = [x for x in union_members(type_) if x is not type(None)]
    if not members:
        return type_
    return functools.reduce(lambda a, b: a | b, members) \
        if len(members) > 1 else members[0]


def _is_bound(x: Any) -> bool:
    """
    Return whether the metadata of an Annotated is a bound
    (see _BOUNDS).
    """
    return any(
        x == bound if isinstance(bound, pydantic.AllowInfNan)
        else isinstance(x, bound) for bound in _BOUNDS)


def inclusive_bound(bound: Any) -> Any:
    """
    Return a bound of a range of integers as inclusive: Gt(0) as Ge(1)
    (a positive integer is at least 1), Lt(10) as Le(9); another bound
    as it is.

    Parameters
    ----------
    bound : Any
        The bound (e.g. Gt(0)).

    Returns
    -------
    Any
        The bound, inclusive.
    """
    match bound:
        case annotated_types.Gt(gt=b):
            return annotated_types.Ge(math.floor(b) + 1)
        case annotated_types.Lt(lt=b):
            return annotated_types.Le(math.ceil(b) - 1)
    return bound


def _split_bounds(type_: Any) -> tuple[Any, list[Any]]:
    """
    Return an annotation without the bounds of its range (those of an
    Annotated, see _BOUNDS), and the bounds (of an integer, inclusive).
    """
    if typing.get_origin(type_) is not Annotated:
        return type_, []
    inner, *metadata = typing.get_args(type_)
    bounds = [x for x in metadata if _is_bound(x)]
    if inner is int:
        bounds = [inclusive_bound(x) for x in bounds]
    others = [x for x in metadata if not _is_bound(x)]
    return (Annotated[inner, *others] if others else inner), bounds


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
        The problem (e.g. "must be greater than 0; it is -1", or "cannot
        be null"), or None.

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
        return None if type(None) in union_members(type_) \
            else TypeError("required; give it")
    kinds = unit_kinds_of(type_)
    if kinds is not None and _lacks_unit(value):
        number = float(getattr(value, 'value', value))
        return TypeError(
            f"needs its unit, written after the number: a unit of "
            f"{kinds.described()}; it is {number!r}")
    type_, bounds = _split_bounds(_without_none(type_))
    # A plain array (not a subclass, e.g. a Quantity) is checked as a
    # list
    if not matches_type(value, type_) and not (
            type(value) is np.ndarray
            and matches_type(value.tolist(), type_)):
        # A union of one value and a list of them (e.g. one value for
        # every axis, or one for each): the error of the member of the
        # form of the value
        members = union_members(_unmarked(type_))
        if len(members) > 1 \
                and (member := _member_of_form(value, members)) is not None:
            return type_error(value, member)
        # A union of choices or ranges is checked by each of its members
        if len(members) > 1 and any(
                _choices(x) is not None or _split_bounds(x)[1]
                for x in members):
            alternatives = ' or '.join(_describe_member(x) for x in members)
            return ValueError(f"must be {alternatives}; it is {value!r}")
        if (choices := _choices(type_)) is not None:
            listed = ', '.join(repr(x) for x in choices)
            return ValueError(f"must be one of {listed}; it is {value!r}")
        if (item := _item_error(value, _unmarked(type_))) is not None:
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
    bounds = [_bound(x) for x in bounds]
    if not all(check(value) for _, check in bounds):
        # The whole range; "finite" only if the value is not
        within = ' and '.join(
            words for words, check in bounds
            if words != 'finite' or not check(value))
        return ValueError(f"must be {within}; it is {_shown(value)}")
    if kinds is not None and isinstance(value, astropy.units.Quantity) \
            and not kinds.admits(value.unit):
        return ValueError(
            f"must be in a unit of {kinds.names()}; it is {_shown(value)}")
    return None


def _typed_error(value: Any, members: tuple[Any, ...]) -> TypeError | None:
    """
    Return the error of a value not of an annotation of members of
    families (e.g. some tracers), in the words of configurations: their
    types, and that of the value, if it is of one; None for another
    annotation.
    """
    # serializable and families import this module
    from .families import member_of
    from .serializable import TypedSerializable
    if not all(isinstance(x, type) and member_of(x) for x in members):
        return None
    types = ', '.join(repr(x.type()) for x in members)
    shown = repr(value.type()) if isinstance(value, TypedSerializable) \
        else repr(value)
    plural = 's' if len(members) > 1 else ''
    return TypeError(f"must be of the type{plural} {types}; it is {shown}")


def _unmarked(type_: Any) -> Any:
    """
    Return an annotation without the markers of an Annotated of markers
    that are not bounds (e.g. a Unit, which type_error checks first),
    for the errors of its members or its items.
    """
    return typing.get_args(type_)[0] \
        if typing.get_origin(type_) is Annotated else type_


def _member_of_form(value: Any, members: tuple[Any, ...]) -> Any:
    """
    Return the member of a union annotation of the form of a value, if
    it is the only one, of a union of numbers and lists alone (e.g. one
    value for every axis, or one for each; not of choices, whose message
    names them all): of a list or a tuple, its one sequence member; of a
    number, its one number member; else None.
    """
    def form(member: Any) -> str | None:
        inner = _split_bounds(member)[0]
        if typing.get_origin(inner) is Annotated:
            inner = typing.get_args(inner)[0]
        if typing.get_origin(inner) in _SEQUENCES:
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
    """A value in messages: a Quantity as its text, others as code."""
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
    if not isinstance(value, list | tuple) or origin not in _SEQUENCES:
        return None
    # Of the tuples, only those of any length (e.g. tuple[int, ...])
    if origin is tuple and (len(args) != 2 or args[1] is not Ellipsis):
        return None
    item_type = args[0] if args else Any
    for i, item in enumerate(value):
        if (error := type_error(item, item_type)) is not None:
            wrong = str(error)
            inner = wrong.removeprefix('item ') if wrong.startswith(
                'item [') else f' {wrong}'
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
    inner, bounds = _split_bounds(type_)
    lengths = [x for x in bounds if isinstance(x, annotated_types.Len)]
    # A list of a given length: its length and its items, e.g. "a list
    # of 2 values of type int at least 1"
    # Of the sequence under its other markers, e.g. a unit
    base = typing.get_args(inner)[0] \
        if typing.get_origin(inner) is Annotated else inner
    args = typing.get_args(base)
    if lengths and args and typing.get_origin(base) in _SEQUENCES:
        length = lengths[0]
        return f"{_length_words(length.min_length, length.max_length)} " \
            f"{_describe_member(args[0])}"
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
            return _length_words(low, high), \
                lambda x: low <= len(x) and (high is None or len(x) <= high)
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


def unit_kinds_of(type_: Any) -> UnitKinds | None:
    """
    Return the kinds of unit of an option of a type annotation (its
    UnitKinds marker; that of the annotation without None), or None if
    it has none.

    Parameters
    ----------
    type_ : Any
        The type annotation.

    Returns
    -------
    UnitKinds or None
        Its kinds of unit, if any.
    """
    type_ = _without_none(type_)
    if typing.get_origin(type_) is not Annotated:
        return None
    kinds = [x for x in type_.__metadata__ if isinstance(x, UnitKinds)]
    return kinds[0] if kinds else None


def unit_of(type_: Any) -> str | None:
    """
    Return the unit of an option of a type annotation, or None if it has
    none: that of the Unit markers of the annotation and of the types
    it is made of (the members of a union, the items of a sequence), so
    that a list of lengths, or 'auto' or a length, has the unit of a
    length.

    Parameters
    ----------
    type_ : Any
        The type annotation.

    Returns
    -------
    str or None
        Its unit, if any.

    Raises
    ------
    TypeError
        If the markers give more than one unit.
    """
    units = _units(type_)
    if len(units) > 1:
        raise TypeError(f"an option of more than one unit: {sorted(units)}")
    return units.pop() if units else None


def _units(type_: Any) -> set[str]:
    """Return the units of the Unit markers in an annotation."""
    origin = typing.get_origin(type_)
    if origin is Annotated:
        inner, *metadata = typing.get_args(type_)
        return _units(inner) | {
            x.unit for x in metadata if isinstance(x, Unit)}
    if origin in (typing.Union, types.UnionType) or origin in _SEQUENCES:
        return set().union(*(
            _units(x) for x in typing.get_args(type_) if x is not Ellipsis))
    return set()


def is_quantity(type_: Any) -> bool:
    """
    Return whether an option of a type annotation is a Quantity (e.g. a
    ScalarQuantity, whose configurations give its text).

    Parameters
    ----------
    type_ : Any
        The type annotation.

    Returns
    -------
    bool
        Whether the option is a Quantity.
    """
    return any(
        x is astropy.units.Quantity
        or typing.get_args(x)[:1] == (astropy.units.Quantity,)
        for x in union_members(type_))


def varying_table(type_: Any) -> type | None:
    """
    Return the class of the tables of the values of an option of a type
    annotation that can vary along the spectral axis (of its Varying
    marker; see Varying), or None if it cannot.

    Parameters
    ----------
    type_ : Any
        The type annotation.

    Returns
    -------
    type or None
        The class of its tables, if it can vary.
    """
    type_ = _without_none(type_)
    if typing.get_origin(type_) is not Annotated:
        return None
    return next((
        x.table for x in type_.__metadata__ if isinstance(x, Varying)), None)


def varying_options(func: Callable) -> tuple[str, ...]:
    """
    Return the names of the parameters of a callable
    (e.g. ``cls.__init__``) that can vary along the spectral axis
    (see Varying).

    Parameters
    ----------
    func : Callable
        The callable.

    Returns
    -------
    tuple of str
        The names of the parameters that can vary.
    """
    return tuple(
        name for name, type_ in option_types(func).items()
        if varying_table(type_) is not None)
