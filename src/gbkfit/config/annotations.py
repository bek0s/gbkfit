"""
The annotations of the options of the constructors that configurations
call: the markers that say more of an option than its type (its unit,
its kinds of unit, the titles of its choices, whether it varies along
the spectral axis, and the form configurations give it in), the aliases
of options of their own forms (e.g. FilePath, DataFile), and the
functions that read annotations (e.g. option_types, unit_of).
"""

import collections.abc
import dataclasses
import enum
import functools
import math
import types
import typing
from collections.abc import Callable, Mapping
from typing import Annotated, Any, NamedTuple, Self, TypeAlias

import annotated_types
import astropy.units
import pydantic


__all__ = [
    'Choices',
    'Column',
    'DataFile',
    'ExpressionText',
    'FilePath',
    'FinitePositive',
    'LabelledEnum',
    'QuantityOrText',
    'ScalarQuantity',
    'Seed',
    'Unit',
    'UnitKinds',
    'Varying',
    'config_form',
    'inclusive_bound',
    'is_quantity',
    'is_record',
    'option_types',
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
    smallest. A value is in a unit of one of the kinds (e.g. um, or
    GHz). For example,

        UnitKinds(
            wavelength=('Angstrom', 'nm'), frequency=('kHz', 'MHz'))

    Unlike Unit, the values carry their unit, which is checked
    (see type_problem): messages name the kinds, and schemas list their
    units (e.g. as the units a form of the option suggests).

    Parameters
    ----------
    **kinds : str or tuple of str
        The units of each kind, by its name.
    """

    kinds: tuple[tuple[str, tuple[str, ...]], ...]

    def __init__(self, **kinds: str | tuple[str, ...]):
        object.__setattr__(self, 'kinds', tuple(
            (name, (units,) if isinstance(units, str) else tuple(units))
            for name, units in kinds.items()))

    def admits(self, unit: Any) -> bool:
        """Return whether a unit is of one of the kinds."""
        return self.kind_of(unit) is not None

    def kind_of(self, unit: Any) -> str | None:
        """Return the name of the kind of a unit, or None if of none."""
        return next(
            (name for name, units in self.kinds if _admits(unit, units[:1])),
            None)

    def names(self) -> str:
        """
        Return the names of the kinds, e.g. 'wavelength or frequency'.
        """
        return _either([name for name, _ in self.kinds])

    def described(self) -> str:
        """
        Return the kinds with their units,
        e.g. 'wavelength (Angstrom, nm) or frequency (kHz, MHz)'.
        """
        return _either([
            f"{name} ({', '.join(units)})" for name, units in self.kinds])


@dataclasses.dataclass(frozen=True, init=False)
class Choices:
    """
    The titles of the choices of an option, as a marker of its
    annotation: a name for people of each choice (in schemas), in
    sentence case. For example,

        Annotated[Literal['tan', 'rad'], Choices(tan='Tangential',
                                                 rad='Radial')]

    Choices that are not names (e.g. numbers) are given as a mapping,
    ``Choices({1: 'First order'})``.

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
    titles, as Choices gives those of a Literal: each member its value
    and then its label (a name for people, in sentence case; not
    'title', a method of str), e.g. ``AIR = 'air', 'Air'``.
    Configurations give the values.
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
    The marker of an option that can vary along the spectral axis,
    given as a value or as a table of values of its class (table), e.g.
    ``Annotated[float, Gt(0), Unit('arcsec'), Varying(SpectralTable)]``.
    """

    table: type


@dataclasses.dataclass(frozen=True)
class _ConfigForm:
    """
    The marker of a type whose values configurations give in a form of
    their own (see parse_options_for_callable).
    """

    name: str


# A finite number greater than 0 (e.g. a standard deviation or a scale)
FinitePositive: TypeAlias = Annotated[
    pydantic.FiniteFloat, annotated_types.Gt(0)]


# The path of a file; in a configuration, relative to the directory of
# the configuration (see resolve_path)
FilePath: TypeAlias = Annotated[str, _ConfigForm('path')]


# An expression (e.g. of parameters, 'vmax * 0.9'): in a configuration,
# its text, which the callee reads
ExpressionText: TypeAlias = Annotated[str, _ConfigForm('expression')]


# A quantity of one value (e.g. a width of the light): in a
# configuration, its text, a number and its unit (e.g. '2.5 Angstrom';
# see gbkfit.units.parse_quantity); its kinds of unit are given by a
# marker (see UnitKinds)
ScalarQuantity: TypeAlias = Annotated[
    astropy.units.Quantity, _ConfigForm('quantity')]


# A quantity of one value that Python also gives as its text, which the
# callee reads (e.g. a rest wavelength); in a configuration, its text,
# as of a ScalarQuantity
QuantityOrText: TypeAlias = Annotated[
    str | astropy.units.Quantity, _ConfigForm('quantity')]


# A file of data, an array or a table: its filename (of a FITS file, its
# first HDU with data), or its filename and where the data are in it:
# the HDU of a FITS file (e.g. 'SCI'), or the path of an array in the
# tree of an ASDF file (e.g. 'roman/data'); and, of an array of several
# images (e.g. those of the MAPS of MaNGA, one per line), which of them,
# counted from 0 along the last axis of a FITS file (None for where the
# data are: the first HDU with data). In a configuration, a filename, or
# a dict with the filename (file), the HDU (hdu) or the path (path), and
# the image (plane)
DataFile: TypeAlias = Annotated[
    str | tuple[str, int | str] | tuple[str, int | str | None, int],
    _ConfigForm('data_file')]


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


# The origins of the annotations of sequences (e.g. Sequence[float])
SEQUENCE_ORIGINS = (list, tuple, collections.abc.Sequence)


# The bounds of the ranges of options, and finiteness (e.g. of
# pydantic.FiniteFloat; see type_problem)
_BOUNDS = (
    annotated_types.Gt, annotated_types.Ge, annotated_types.Lt,
    annotated_types.Le, annotated_types.Len, pydantic.AllowInfNan(False))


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
    form = _marker(type_, _ConfigForm)
    return None if form is None else form.name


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
    dict of str to Any
        The annotation of each annotated parameter, by name.
    """
    return dict(_option_types(getattr(func, '__func__', func)))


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
    return _marker(without_none(type_), UnitKinds)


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


def is_quantity(type_: Any) -> bool:
    """
    Return whether an option of a type annotation takes a Quantity: a
    Quantity, or a union with one (e.g. ScalarQuantity, whose
    configurations give its text, or QuantityOrText).

    Parameters
    ----------
    type_ : Any
        The type annotation.

    Returns
    -------
    bool
        Whether the option takes a Quantity.
    """
    return any(
        x is astropy.units.Quantity
        for member in union_members(type_)
        for x in union_members(unannotated(member)))


def is_record(type_: Any) -> bool:
    """
    Return whether a type annotation is a record (a NamedTuple, e.g.
    Column), which configurations give as a dict of its fields.

    Parameters
    ----------
    type_ : Any
        The type annotation.

    Returns
    -------
    bool
        Whether it is a record.
    """
    return (isinstance(type_, type) and issubclass(type_, tuple)
            and hasattr(type_, '_fields'))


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
    varying = _marker(without_none(type_), Varying)
    return None if varying is None else varying.table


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


def without_none(type_: Any) -> Any:
    """Return an annotation without None, if it is a union with it."""
    members = [x for x in union_members(type_) if x is not type(None)]
    if not members:
        return type_
    if len(members) == 1:
        return members[0]
    return functools.reduce(lambda a, b: a | b, members)


def split_bounds(type_: Any) -> tuple[Any, list[Any]]:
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


def unannotated(type_: Any) -> Any:
    """Return the type of an Annotated, or the annotation itself."""
    if typing.get_origin(type_) is Annotated:
        return typing.get_args(type_)[0]
    return type_


def item_annotation(type_: Any) -> Any:
    """
    Return the annotation of the items of a sequence annotation
    (e.g. ``Sequence[PSF]``, or ``tuple[PSF, ...]``; Any of a bare
    ``list``), or None if it is not one (a tuple of a given length is
    not).
    """
    origin, args = typing.get_origin(type_), typing.get_args(type_)
    if origin in (list, collections.abc.Sequence):
        return args[0] if args else Any
    if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
        return args[0]
    return None


def _either(words: list[str]) -> str:
    """Return words joined by commas, the last by 'or'."""
    if len(words) == 1:
        return words[0]
    return f"{', '.join(words[:-1])} or {words[-1]}"


@functools.cache
def _admits(unit: Any, units: tuple[str, ...]) -> bool:
    """
    Return whether a unit is of the kind of one of units
    (see UnitKinds), found once for each: astropy takes long to tell.
    """
    return any(unit.is_equivalent(astropy.units.Unit(x)) for x in units)


def _marker[T](type_: Any, cls: type[T]) -> T | None:
    """
    Return the first marker of a class in an Annotated, or None if it
    has none (or is not one).
    """
    if typing.get_origin(type_) is not Annotated:
        return None
    return next((x for x in type_.__metadata__ if isinstance(x, cls)), None)


@functools.cache
def _option_types(func: Callable) -> dict[str, Any]:
    """
    Return the annotations of a function, resolved once
    (see option_types).
    """
    hints = typing.get_type_hints(func, include_extras=True)
    hints.pop('return', None)
    return hints


def _is_bound(x: Any) -> bool:
    """
    Return whether the metadata of an Annotated is a bound
    (see _BOUNDS).
    """
    return any(
        x == bound if isinstance(bound, pydantic.AllowInfNan)
        else isinstance(x, bound) for bound in _BOUNDS)


def _units(type_: Any) -> set[str]:
    """Return the units of the Unit markers in an annotation."""
    origin = typing.get_origin(type_)
    if origin is Annotated:
        inner, *metadata = typing.get_args(type_)
        return _units(inner) | {
            x.unit for x in metadata if isinstance(x, Unit)}
    if origin in (typing.Union, types.UnionType) or origin in SEQUENCE_ORIGINS:
        return set().union(*(
            _units(x) for x in typing.get_args(type_) if x is not Ellipsis))
    return set()
