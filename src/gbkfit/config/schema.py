"""
The JSON Schema (2020-12) of the configurations of GBKFIT, written from
the signatures of the constructors that configurations call
(see Serializable.config_constructors): their parameters are the
options, with the types, ranges and choices of their annotations, their
units (Unit; the keyword 'unit'), their defaults, the descriptions of
their docstrings and their titles (see Serializable.config_titles),
what is done without them where 'none' would not say it (the keyword
'unset', see Serializable.config_unset), and what they name if they name
other things (the keyword 'references',
see Serializable.config_references). Each member of a family is
described by the first paragraph of the docstring of its class, and
named by the title of its type (see TypedSerializable.type_title), and
each form of the configurations of a class of several
(see Serializable.config_constructors) by that of its named constructor
(not __init__, which the class describes). The choices of an option with
titles (see Choices) are each a constant with its title. The
configuration that a new object of a class starts with is its example
(the keyword 'examples', see start_config).

The options of a family (e.g. a PSF) are one of its members, chosen by
their type (see Family); a member that needs modules that are not
installed has the keywords 'available' (false) and 'requires' (what to
install), so that the schema is the same on every machine.
"""

import collections.abc
import enum
import inspect
import re
import types
import typing
from collections.abc import Callable, Mapping
from typing import Annotated, Any, Literal

import annotated_types
import astropy.units
import numpy as np
import numpy.typing as npt

from .annotations import (
    Choices, DataFile, ExpressionText, FilePath, LabelledEnum, config_form,
    inclusive_bound, is_record, option_types, unit_kinds_of, unit_of,
    varying_table)
from .families import Family, Member, family_of, member_of
from .files import DATA_FORMATS
from .serializable import (
    Serializable, constructor_function, constructor_own_options,
    option_titles, option_unset, start_config)
from .validation import describe_type


__all__ = [
    'SchemaWriter',
    'class_schema'
]


# The dialect of the schemas
_DIALECT = 'https://json-schema.org/draft/2020-12/schema'

# The keywords of JSON Schema of the bounds of a range
_BOUND_KEYWORDS = {
    annotated_types.Gt: ('exclusiveMinimum', 'gt'),
    annotated_types.Ge: ('minimum', 'ge'),
    annotated_types.Lt: ('exclusiveMaximum', 'lt'),
    annotated_types.Le: ('maximum', 'le')}

# The option of a file of data that gives its array, by its name
# (see DataFormat.option)
_DATA_OPTIONS = dict(
    hdu={'type': ['integer', 'string', 'null'], 'title': 'HDU'},
    path={'type': ['string', 'null'], 'title': 'Path in it'})
_DATA_PLANE = {
    'type': ['integer', 'null'], 'minimum': 0, 'title': 'Plane'}

# The types of units, which configurations give as strings (e.g. 'km/s')
_UNITS = (astropy.units.UnitBase, astropy.units.FunctionUnitBase)

# The schemas of the plain types
_PLAIN = {
    bool: {'type': 'boolean'},
    int: {'type': 'integer'},
    float: {'type': 'number'},
    str: {'type': 'string'},
    type(None): {'type': 'null'},
    Any: {}}

# The keywords of the schema of a parameter that an option of the same
# name of config_options keeps (see Serializable.config_options)
_KEPT = (
    'title', 'unset', 'references', 'description', 'default', 'unit')

# The marker of a default value that has no form in JSON
_NO_JSON = object()


def class_schema(cls: type[Serializable]) -> dict[str, Any]:
    """
    Return the JSON Schema (2020-12) of the configurations of a class
    (see Serializable.schema).

    Parameters
    ----------
    cls : type
        The class.

    Returns
    -------
    dict
        The schema.

    Raises
    ------
    TypeError
        If the class has no configurations.
    """
    writer = SchemaWriter()
    # A member of a family: its own options, as its load reads them; an
    # option of the type of members reads their type (see option)
    schema = writer.own(cls) if member_of(cls) else writer.option(cls)
    return writer.document(cls.__qualname__, schema)


class SchemaWriter:
    """
    The writer of the schemas of options and classes. The schemas of the
    families and the classes that options name are written once, into
    its definitions ($defs), which their options refer to ($ref).
    """

    def __init__(self):
        self._defs: dict[str, dict[str, Any]] = {}

    def defs(self) -> dict[str, dict[str, Any]]:
        """Return the definitions written so far, by name."""
        return dict(self._defs)

    def document(self, title: str, root: dict[str, Any]) -> dict[str, Any]:
        """
        Return a whole schema: a schema written by this writer, with its
        dialect, its title and the definitions it refers to.

        Parameters
        ----------
        title : str
            The title.
        root : dict
            The schema (e.g. of an option, see option).

        Returns
        -------
        dict
            The whole schema.
        """
        return {
            '$schema': _DIALECT, 'title': title, **root,
            '$defs': self.defs()}

    def option(self, type_: Any) -> dict[str, Any]:
        """
        Return the schema of the values of an option of a type
        annotation, as configurations give them (see from_config).

        Parameters
        ----------
        type_ : Any
            The type annotation.

        Returns
        -------
        dict
            The schema.

        Raises
        ------
        TypeError
            If the annotation has no form in configurations (e.g. a
            callable).
        """
        if type_ in _PLAIN:
            return dict(_PLAIN[type_])
        if type_ == FilePath:
            return {'type': 'string', 'format': 'path'}
        if type_ == ExpressionText:
            return {'type': 'string', 'format': 'expression'}
        if type_ == DataFile:
            return _data_file()
        if type_ == npt.ArrayLike:
            return {'type': ['number', 'array']}
        if type_ is np.ndarray:
            return {'type': 'array'}
        if type_ in _UNITS:
            return {'type': 'string', 'format': 'unit'}
        origin = typing.get_origin(type_)
        args = typing.get_args(type_)
        if origin is Annotated:
            return self._annotated(type_)
        if origin in (typing.Union, types.UnionType):
            members = []
            for schema in (self.option(x) for x in args):
                if schema not in members:
                    members.append(schema)
            return members[0] if len(members) == 1 else {'anyOf': members}
        if origin is Literal:
            return {'enum': list(args)}
        if isinstance(type_, type) and issubclass(type_, enum.Enum):
            schema = {'enum': [member.value for member in type_]}
            if issubclass(type_, LabelledEnum):
                return _titled_choices(schema, Choices(
                    {member.value: member.label for member in type_}))
            return schema
        if origin in (list, tuple, collections.abc.Sequence):
            return self._sequence(origin, args)
        if origin in (dict, collections.abc.Mapping):
            return {'type': 'object',
                    'additionalProperties': self.option(args[1])}
        if type_ is astropy.units.Quantity:
            return _object({
                'value': {'type': ['number', 'array'], 'title': 'Value'},
                'unit': {'type': 'string', 'title': 'Unit'}},
                ['value', 'unit'])
        if isinstance(type_, type) and is_record(type_):
            return self._record(type_)
        if isinstance(type_, type) and (family := family_of(type_)):
            return self._ref(family.name, lambda: self._family(family))
        if isinstance(type_, type) and (found := member_of(type_)):
            family, member = found
            return self._ref(
                f'{family.name}.{member.type}', lambda: self._member(member))
        if (isinstance(type_, type) and issubclass(type_, Serializable)
                and not inspect.isabstract(type_)):
            return self._ref(
                type_.__qualname__, lambda: self.constructors(type_))
        raise TypeError(
            f"options of the type {describe_type(type_)} have no "
            f"form in configurations")

    def own(self, cls: type[Serializable]) -> dict[str, Any]:
        """
        Return the schema of the configurations of a class as its own
        load reads them (a reference to a definition; see constructors),
        not as those of an option of its type (see option).

        Parameters
        ----------
        cls : type
            The class.

        Returns
        -------
        dict
            The schema.
        """
        return self._ref(cls.__qualname__, lambda: self.constructors(cls))

    def constructors(self, cls: type[Serializable]) -> dict[str, Any]:
        """
        Return the schema of the configurations of a class: the options
        of one of its config_constructors (see constructor_name), with
        the configuration that a new one starts with (see start_config).

        Parameters
        ----------
        cls : type
            The class.

        Returns
        -------
        dict
            The schema.
        """
        names = cls.config_constructors
        forms = [self._constructor(cls, name) for name in names]
        if len(forms) == 1:
            schema = forms[0]
        else:
            own = constructor_own_options(cls)
            default = not all(own.values())
            for form, name in zip(forms, names):
                summary = _summary(getattr(cls, name))
                if name != '__init__' and summary:
                    form['description'] = summary
                # As constructor_name chooses: if a form has no options
                # of its own, the others only with one of theirs
                if default and own[name]:
                    form['anyOf'] = [
                        {'required': [x]} for x in sorted(own[name])]
            schema = {'oneOf': forms}
        if start := start_config(cls):
            schema['examples'] = [start]
        return schema

    def with_options(
            self,
            schema: dict[str, Any],
            options: Mapping[str, Any]
    ) -> dict[str, Any]:
        """
        Return a schema (a reference to a definition) with options
        besides its own (e.g. the driver of a galaxy in a
        configuration): of every one of its forms, as a definition of
        its own.

        Parameters
        ----------
        schema : dict
            The schema.
        options : Mapping
            The type annotation of each option, by name.

        Returns
        -------
        dict
            The schema with the options.
        """
        name = schema['$ref'].removeprefix('#/$defs/')
        extra = {key: self.option(type_) for key, type_ in options.items()}
        return self._ref(
            f'{name}_with_{"_".join(options)}',
            lambda: _with_properties(self._defs[name], extra))

    def _annotated(self, type_: Any) -> dict[str, Any]:
        """Return the schema of an Annotated annotation."""
        inner, *metadata = typing.get_args(type_)
        if config_form(type_) == 'quantity':
            # Its text, with the units of its kinds, e.g. for the units
            # a form suggests; its bounds are checked when it is read
            schema = {'type': 'string', 'format': 'quantity'}
            if (kinds := unit_kinds_of(type_)) is not None:
                schema['unitKinds'] = {
                    kind: list(units) for kind, units in kinds.kinds}
            return schema
        schema = self.option(inner)
        for marker in metadata:
            if inner is int:
                marker = inclusive_bound(marker)
            if (bound := _BOUND_KEYWORDS.get(type(marker))) is not None:
                keyword, attribute = bound
                schema[keyword] = getattr(marker, attribute)
            if isinstance(marker, annotated_types.Len):
                # Of the items of an array, or the names of an object
                least, most = (
                    ('minProperties', 'maxProperties')
                    if schema.get('type') == 'object'
                    else ('minItems', 'maxItems'))
                schema[least] = marker.min_length
                if marker.max_length is not None:
                    schema[most] = marker.max_length
            if isinstance(marker, Choices):
                schema = _titled_choices(schema, marker)
        return schema

    def _sequence(self, origin: Any, args: tuple) -> dict[str, Any]:
        """Return the schema of a sequence annotation."""
        if origin is tuple and args and args[-1] is not Ellipsis:
            return {'type': 'array',
                    'prefixItems': [self.option(x) for x in args],
                    'minItems': len(args), 'maxItems': len(args)}
        schema: dict[str, Any] = {'type': 'array'}
        if args:
            schema['items'] = self.option(args[0])
        return schema

    def _record(self, cls: type) -> dict[str, Any]:
        """
        Return the schema of a record (a NamedTuple) in a configuration.
        """
        return self._properties(cls, cls, _param_docs(cls, None))

    def _family(self, family: Family) -> dict[str, Any]:
        """Return the schema of the configurations of a family."""
        return {
            'title': family.title,
            'oneOf': [self._member(member) for member in family.members]}

    def _member(self, member: Member) -> dict[str, Any]:
        """
        Return the schema of the configurations of a member of a family:
        those of its class, with its type (see _family).
        """
        schema = self.constructors(member.cls)
        forms = schema.get('oneOf', [schema])
        for form in forms:
            form['properties'] = {
                'type': {'const': member.type}} | form['properties']
            form['required'] = ['type', *form['required']]
        if not member.available():
            schema['available'] = False
            schema['requires'] = '; '.join(
                dict.fromkeys(member.missing.values()))
        schema |= {'title': member.cls.type_title()}
        if summary := _summary(member.cls):
            schema['description'] = summary
        return schema

    def _constructor(
            self, cls: type[Serializable], name: str
    ) -> dict[str, Any]:
        """Return the schema of the options of a config constructor."""
        func = constructor_function(cls, name)
        docs = _param_docs(cls, func if name != '__init__' else None)
        return self._properties(func, cls, docs)

    def _properties(
            self,
            func: Callable,
            owner: type,
            docs: dict[str, str]
    ) -> dict[str, Any]:
        """
        Return the schema of an object of the options of the parameters
        of a callable (a constructor, or a record), with their
        descriptions.
        """
        hints = option_types(func)
        params = inspect.signature(func).parameters
        titles = option_titles(owner)
        unset = option_unset(owner)
        references = getattr(owner, 'config_references', {})
        properties, required = {}, []
        others: Any = False
        for name, param in params.items():
            if name in ('self', 'cls') or param.kind is param.VAR_POSITIONAL:
                continue
            try:
                schema = self.option(hints.get(name, Any))
            except TypeError as e:
                raise TypeError(
                    f"{owner.__qualname__}, option '{name}': {e}") from e
            if param.kind is param.VAR_KEYWORD:
                others = schema
                continue
            if (table := varying_table(hints.get(name))) is not None:
                # An option that varies along the spectral axis is
                # given as a table of its values too (see Varying)
                schema = {'anyOf': [schema, self.option(table)]}
            if (unit := unit_of(hints.get(name))) is not None:
                schema['unit'] = unit
            if name in titles:
                schema['title'] = titles[name]
            if name in unset:
                schema['unset'] = unset[name]
            if name in references:
                schema['references'] = references[name]
            if name in docs:
                schema['description'] = docs[name]
            if param.default is param.empty:
                required.append(name)
            elif (default := _json(param.default)) is not _NO_JSON:
                schema['default'] = default
            properties[name] = schema
        # The options of configurations in other forms, or that are not
        # parameters (see Serializable.config_options)
        for name, type_ in getattr(owner, 'config_options', {}).items():
            own = properties.get(name, {})
            kept = {key: value for key, value in own.items() if key in _KEPT}
            properties[name] = self.option(type_) | kept
        return _object(properties, required, others)

    def _ref(self, name: str, write: Callable[[], dict]) -> dict[str, Any]:
        """
        Return a reference to a definition, writing it first if it is
        not written (a definition being written is referred to as it is,
        e.g. by the components of a sum of PSFs).
        """
        if name not in self._defs:
            self._defs[name] = {}
            self._defs[name] = write()
        return {'$ref': f'#/$defs/{name}'}


def _titled_choices(
        schema: dict[str, Any], choices: Choices
) -> dict[str, Any]:
    """
    Return the schema of the choices of an option (an enum) as one of
    constants, each with its title.

    Raises
    ------
    TypeError
        If the schema is not of choices, or a choice has no title.
    """
    if 'enum' not in schema:
        raise TypeError("titles of choices are those of a Literal or an Enum")
    if untitled := [x for x in schema['enum'] if choices.of(x) is None]:
        raise TypeError(f"the choices {untitled} have no titles")
    rest = {key: value for key, value in schema.items() if key != 'enum'}
    return rest | {'oneOf': [
        {'const': x, 'title': choices.of(x)} for x in schema['enum']]}


def _with_properties(
        schema: dict[str, Any],
        extra: dict[str, Any]
) -> dict[str, Any]:
    """
    Return a copy of a schema of objects whose every form (of oneOf) has
    the extra properties.
    """
    if 'oneOf' in schema:
        return schema | {
            'oneOf': [_with_properties(x, extra) for x in schema['oneOf']]}
    return schema | {'properties': schema['properties'] | extra}


def _data_file() -> dict[str, Any]:
    """
    Return the schema of a file of data (see DataFile and
    parse_data_file): a filename, or a dict of a file and its array, by
    the option of its format (see DATA_FORMATS): the HDU of a FITS
    file, or the path of the array in the tree of an ASDF file; and the
    image of an array of several (plane).
    """
    file = {'type': 'string', 'format': 'path', 'title': 'File'}
    first, *others = DATA_FORMATS
    # The first format is that of the files of none of the others
    of_others = {'pattern': _endings_pattern(
        [ending for format_ in others for ending in format_.endings])}
    files = [(first, file | {'not': of_others})] + [
        (format_, file | {'pattern': _endings_pattern(format_.endings)})
        for format_ in others]
    return {'anyOf': [{'type': 'string', 'format': 'path'}] + [
        _object({
            'file': named, format_.option: _DATA_OPTIONS[format_.option],
            'plane': _DATA_PLANE}, ['file'])
        for format_, named in files]}


def _endings_pattern(endings: list[str] | tuple[str, ...]) -> str:
    """
    Return the pattern of the names of files of some endings, in any
    case: a regular expression of ECMA-262, as JSON Schema takes, which
    has no flag of case (e.g. '(?:\\.[aA][sS][dD][fF])$').
    """
    def any_case(ending: str) -> str:
        return ''.join(
            f'[{c.lower()}{c.upper()}]' if c.isalpha() else re.escape(c)
            for c in ending)
    return f"(?:{'|'.join(map(any_case, endings))})$"


def _object(
        properties: dict[str, Any],
        required: list[str],
        others: Any = False
) -> dict[str, Any]:
    """Return the schema of an object of the given properties."""
    return {'type': 'object', 'properties': properties,
            'required': required, 'additionalProperties': others}


def _json(value: Any) -> Any:
    """Return a value as JSON (tuples as lists), or _NO_JSON."""
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float | np.floating):
        return float(value) if np.isfinite(value) else _NO_JSON
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, list | tuple):
        items = [_json(x) for x in value]
        return _NO_JSON if _NO_JSON in items else items
    return _NO_JSON


def _summary(obj: Any) -> str:
    """
    Return the first paragraph of the docstring of a class or a
    function, in a line.
    """
    doc = inspect.cleandoc(obj.__doc__ or '')
    return ' '.join(doc.split('\n\n')[0].split())


def _param_docs(cls: type, func: Callable | None) -> dict[str, str]:
    """
    Return the descriptions of the parameters of a constructor, by name,
    from its numpydoc docstring: of the class for __init__ (func None),
    and of its bases for the parameters that it does not describe
    (e.g. the options of every observation on the sky, which
    ObservationSky describes for its kinds); of a named constructor
    (func), its own, and those of the class for the parameters that it
    does not describe.
    """
    docs: dict[str, str] = {}
    # From the most basic class, so that each class describes its own
    for owner in reversed(cls.__mro__):
        docs |= _docstring_params(owner)
    if func is not None:
        docs |= _docstring_params(func)
    return docs


def _docstring_params(obj: Any) -> dict[str, str]:
    """
    Return the descriptions of the parameters in the numpydoc docstring
    of a class or a function, by name.
    """
    lines = inspect.cleandoc(obj.__doc__ or '').split('\n')
    try:
        start = next(
            i for i in range(len(lines) - 1)
            if lines[i].strip() == 'Parameters'
            and set(lines[i + 1].strip()) == {'-'})
    except StopIteration:
        return {}
    docs: dict[str, str] = {}
    names: list[str] = []
    for i in range(start + 2, len(lines)):
        line = lines[i]
        if (line.strip() and not line.startswith(' ') and i + 1 < len(lines)
                and set(lines[i + 1].strip()) == {'-'}):
            break
        if line and not line.startswith(' '):
            head = line.split(' : ')[0]
            names = [n.strip().lstrip('*') for n in head.split(',')
                     if n.strip() not in ('...', '')]
            for name in names:
                docs[name] = ''
        elif line.strip():
            for name in names:
                docs[name] = f'{docs[name]} {line.strip()}'.strip()
    return {
        name: re.sub(r'\s+', ' ', text) for name, text in docs.items() if text}
