"""
The values of options, read from the forms configurations give them in
(see from_config, and parse_options_for_callable for the options of a
constructor): a relative path is relative to the directory of the
configuration, a quantity is its text or a dict of its value and unit, a
member of a family is chosen by its type, and a record or an object of
a class by its options.
"""

import inspect
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import astropy.units
import numpy as np

import gbkfit.units
from gbkfit.utils import funcutils, iterutils
from .annotations import (
    config_form, is_record, item_annotation, option_types, unannotated,
    union_members)
from .errors import ConfigError, config_path, quoted_names
from .families import family_of, member_of
from .files import parse_data_file, resolve_path
from .options import parse_options
from .serializable import Serializable, TypedSerializable
from .validation import type_problem

if typing.TYPE_CHECKING:
    from .parsers import TypedParser


__all__ = [
    'dump_quantity',
    'from_config',
    'parse_options_for_callable'
]


# The value of a Quantity given as a dict (see dump_quantity)
_QUANTITY_VALUE = float | Sequence[float]


def parse_options_for_callable(
        info: dict[str, Any],
        func: Callable,
        ignore_params: Iterable[str] | None = None
) -> dict[str, Any]:
    """
    Check the options of a configuration against the parameters of a
    callable, and return them as its arguments.

    The parameters without a default value are required options, and the
    others optional ones; a ``**kwargs`` parameter takes the other
    options. An option must match the type annotation of its parameter,
    if any, and its range (see type_problem). Unknown options are
    reported (see report_unknown) and left out.

    Options of some types are given in a form of their own
    (see from_config): a FilePath is relative to the directory of the
    configuration (see resolve_path), a ScalarQuantity is its text
    (e.g. '2.5 Angstrom'; see gbkfit.units.parse_quantity), a DataFile
    is a filename or a dict with the filename (file) and the HDU (hdu)
    or the path of its array (path), a record (a NamedTuple, e.g. a
    Column) is a dict of its fields, another Quantity is a dict with its
    value and unit (e.g. {value: [1, 2], unit: kpc}), an object of a
    family (e.g. a PSF) is a dict of its options with its type, one of
    another serializable class (e.g. an Instrument) is a dict of its
    options, and the items of a sequence and the values of a Mapping are
    in the forms of their type.

    Parameters
    ----------
    info : dict
        The options; those read from text as plain values
        (see plain_values).
    func : Callable
        The callable (e.g. the __init__ of a class).
    ignore_params : Iterable of str, optional
        The parameters that are not options (e.g. those given by the
        caller).

    Returns
    -------
    dict
        The options, by parameter.

    Raises
    ------
    ConfigError
        If a required option is missing, an option does not match its
        type, or an option is unknown (unless in lenient mode).
    RuntimeError
        If func has no parameters of the names of ignore_params.
    """
    ignore_params = iterutils.setify(ignore_params)
    required, optional = funcutils.parameter_names(func)
    if unknown := ignore_params - set(required) - set(optional):
        raise RuntimeError(
            f"{func.__qualname__} has no parameters {quoted_names(unknown)}")
    # The parameter of the other options (**kwargs), if any; not that of
    # object.__init__, of a class without options, which refuses them
    others = None
    if func is not object.__init__:
        others = next((
            p.name for p in inspect.signature(func).parameters.values()
            if p.kind is inspect.Parameter.VAR_KEYWORD), None)
    known = set(required) | set(optional) | ignore_params
    options = parse_options(
        info,
        [p for p in required if p not in ignore_params],
        [p for p in optional if p not in ignore_params]
        + ([] if others is None else [k for k in info if k not in known]))
    types = option_types(func)
    args = {}
    for option, value in options.items():
        type_ = types.get(option if option in known else others)
        if type_ is not None:
            with config_path(option):
                value = from_config(value, type_)
                if problem := type_problem(value, type_):
                    raise ConfigError(problem)
        args[option] = value
    return args


def from_config(value: Any, type_: Any) -> Any:
    """
    Return the value of an option of a type annotation from the form a
    configuration gives it in (see parse_options_for_callable); values
    in no form of their own are returned as they are (e.g. numbers, and
    objects given in Python).

    A dict is in the form of a member of a union annotation that takes
    dicts: a member of a family, if the dict has a type (or no other
    member takes dicts), or else the first other one. A list is in the
    form of the first sequence member: each item in that of its items.

    Parameters
    ----------
    value : Any
        The value in the configuration; one read from text as plain
        values (see plain_values).
    type_ : Any
        The annotation.

    Returns
    -------
    Any
        The value.

    Raises
    ------
    ConfigError
        If the value is in a form of its own and invalid.
    """
    # An object given in Python, which may be a mapping (e.g. a Dataset)
    if isinstance(value, Serializable):
        return value
    members = config_members(type_)
    if isinstance(value, str):
        return _from_string(value, members)
    if isinstance(value, Mapping):
        return _from_dict(value, members)
    if isinstance(value, list | tuple):
        return _from_list(value, members)
    # A whole number of an integer, as JSON Schema takes it (e.g. 1e3)
    if (isinstance(value, float) and value.is_integer()
            and int in members and float not in members):
        return int(value)
    return value


def dump_quantity(quantity: astropy.units.Quantity) -> dict[str, Any]:
    """
    Return the configuration of a Quantity: a dict with its value and
    its unit (as gbkfit.units.format_unit writes it), which
    configurations read back (see from_config).

    Parameters
    ----------
    quantity : Quantity
        The quantity: a number, or a 1-D array.

    Returns
    -------
    dict
        The configuration.
    """
    value = quantity.value
    return dict(
        value=value.tolist() if np.ndim(value) else float(value),
        unit=gbkfit.units.format_unit(quantity.unit))


def without_metadata(type_: Any) -> Any:
    """
    Return an annotation without its metadata (e.g. its Unit), whose
    form in configurations is that of its type; but for the types of a
    form of their own (e.g. FilePath), which are annotations.
    """
    return type_ if config_form(type_) is not None else unannotated(type_)


def takes_dicts(type_: Any) -> bool:
    """
    Return whether configurations give the values of a member of a union
    annotation as dicts (see from_config).
    """
    return (
        config_form(type_) == 'data_file'
        or type_ is astropy.units.Quantity
        or typing.get_origin(type_) in (dict, Mapping)
        or is_record(type_)
        or family_parser(type_) is not None
        or (isinstance(type_, type) and issubclass(type_, Serializable)
            and not inspect.isabstract(type_)))


def config_members(type_: Any) -> tuple[Any, ...]:
    """
    Return the members of a union annotation (itself, if it is not one),
    each without its metadata (see without_metadata), of whose forms
    configurations give its values in (see from_config).
    """
    return tuple(
        member for x in union_members(type_)
        for member in union_members(without_metadata(x)))


def dict_member(
        value: Mapping[str, Any], members: tuple[Any, ...]
) -> Any:
    """
    Return the member of a union annotation (see config_members) that a
    dict is in the form of: a member of a family, if the dict has a
    type (or no other member takes dicts), or else the first other
    member that takes dicts; None if none does.
    """
    forms = [x for x in members if takes_dicts(x)]
    families = [x for x in forms if family_parser(x) is not None]
    others = [x for x in forms if family_parser(x) is None]
    if families and ('type' in value or not others):
        return families[0]
    return others[0] if others else None


def list_items(members: tuple[Any, ...]) -> Any:
    """
    Return the annotation of the items of a list of a union annotation
    (see config_members): that of its first sequence member, or None if
    it has none.
    """
    return next(
        (x for x in map(item_annotation, members) if x is not None), None)


def family_parser(type_: Any) -> TypedParser | None:
    """
    Return the parser of the family of an annotation, its base or one of
    its members (e.g. that of the PSFs, for PSF or PSFGauss;
    see family_of), or None if it is of none. A member loads by its type
    too, and the annotation then checks its class (see type_problem).
    """
    if not (isinstance(type_, type) and issubclass(type_, TypedSerializable)):
        return None
    family = family_of(type_)
    if family is None and (found := member_of(type_)) is not None:
        family = found[0]
    return None if family is None else family.parser


def _from_string(value: str, members: tuple[Any, ...]) -> Any:
    """
    Return the value of a string, of the members of a union annotation.
    """
    for member in members:
        form = config_form(member)
        if form == 'path':
            return resolve_path(value)
        if form == 'data_file':
            return parse_data_file(value)
        if form == 'quantity':
            try:
                return gbkfit.units.parse_quantity(value)
            except ValueError as e:
                raise ConfigError(str(e)) from None
    return value


def _from_dict(value: Mapping[str, Any], members: tuple[Any, ...]) -> Any:
    """
    Return the value of a dict, of the members of a union annotation.
    """
    member = dict_member(value, members)
    if member is None:
        return value
    if (parser := family_parser(member)) is not None:
        return parser.load(dict(value))
    if config_form(member) == 'data_file':
        return parse_data_file(value)
    if member is astropy.units.Quantity:
        return _quantity(value)
    if typing.get_origin(member) in (dict, Mapping):
        annotation = typing.get_args(member)[1]
        items = {}
        for key, item in value.items():
            with config_path(key):
                items[key] = _from_item(item, annotation)
        return items
    if is_record(member):
        return member(**parse_options_for_callable(dict(value), member))
    return member.load(dict(value))


def _from_list(value: list | tuple, members: tuple[Any, ...]) -> Any:
    """
    Return the value of a list, of the members of a union annotation.
    """
    annotation = list_items(members)
    if annotation is None:
        return value
    items = []
    for i, item in enumerate(value):
        with config_path(i):
            items.append(_from_item(item, annotation))
    return tuple(items) if isinstance(value, tuple) else items


def _from_item(value: Any, type_: Any) -> Any:
    """
    Return the value of an item of a sequence or a Mapping of an
    annotation, checked against it, so that an error is at the item.

    Raises
    ------
    ConfigError
        If the item is invalid.
    """
    value = from_config(value, type_)
    if (problem := type_problem(value, type_)) is not None:
        raise ConfigError(problem)
    return value


def _quantity(info: Mapping[str, Any]) -> astropy.units.Quantity:
    """Return the Quantity of a dict with its value and unit."""
    options = parse_options(dict(info), required={'value', 'unit'})
    if problem := type_problem(options['value'], _QUANTITY_VALUE):
        raise ConfigError(problem, ['value'])
    # The unit is parsed here, so that what is wrong with it is a
    # mistake of the configuration
    try:
        unit = gbkfit.units.parse_unit(options['unit'])
    except ValueError as e:
        raise ConfigError(str(e), ['unit']) from e
    return astropy.units.Quantity(options['value'], unit, dtype=float)
